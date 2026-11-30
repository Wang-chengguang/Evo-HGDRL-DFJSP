"""Inner Loop B: Trajectory-Reflection LLM Reward Code Evolution (Reward-Evo).

Automatically discovers a dense, scale-invariant, Reward-Hacking-free Python reward function
for HGAT-PPO by:
  1. Synthesizing candidate reward code matching the exact DFJSP-CD reward contract
  2. Stress-testing safety & numeric finiteness in the AST sandbox
  3. Evaluating each candidate via short-horizon HGAT-PPO proxy training
  4. Feeding full trajectory diagnostics (val TWT trend, setup drift, entropy, per-phase
     rule collapse) back to the LLM Reflector to diagnose reward hacking and refine code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from drl.ppo_agent import HGATPPOAgent, PPOConfig
from drl.reward_baseline import RewardFn, handcrafted_dense_reward
from env.baseline_rules import RuleFn
from env.des_simulator import DFJSPCDSimulator, ScheduleMetrics
from env.instance_gen import DFJSPCDInstance
from .llm_client import LLMClient, extract_python_code
from .sandbox_verifier import verify_reward_code


REWARD_API_CONTRACT = """\
You must write ONE self-contained Python function with exact signature:
    `def evolved_reward(prev_metrics, curr_metrics, step_info, done, final_objs=None):`
returning a finite Python `float` (keep typical per-step magnitude within [-5.0, +5.0], terminal within [-50.0, +50.0]).

Available fields on `prev_metrics` and `curr_metrics` (both `ScheduleMetrics`):
- `.now`: float (current clock)
- `.progress_visible`: float in [0, 1] (ratio of completed ops among arrived jobs)
- `.avg_utilization`: float in [0, 1]
- `.util_std`: float (machine utilization imbalance)
- `.total_setup_time`: float (cumulative SDST so far)
- `.actual_twt_visible`: float (current actual weighted tardiness of arrived jobs)
- `.estimated_twt_visible`: float (estimated weighted tardiness of arrived jobs)
- `.actual_tard_rate`: float in [0, 1]
- `.estimated_tard_rate`: float in [0, 1]
- `.num_broken_machines`: int
- `.num_idle_machines`: int
- `.num_ready_ops`: int
- `.num_affected_ready_ops`: int
- `.breakdown_interruptions`: int

Available keys in `step_info` (dict):
- `"setup_time"`: float (SDST of the just-dispatched op)
- `"proc_time"`: float (processing time of the just-dispatched op)
- `"was_breakdown_affected"`: bool
- `"job_weight"`: float (1.0 / 2.0 / 3.0)

When `done` is True, `final_objs` is a dict containing exact episode totals:
- `final_objs["twt"]`: float (PRIMARY OBJECTIVE to MINIMIZE: Total Weighted Tardiness!)
- `final_objs["makespan"]`: float
- `final_objs["total_setup_time"]`: float
- `final_objs["avg_utilization"]`: float

Allowed imports/modules: `math`, `np` (numpy) ONLY.
CRITICAL DESIGN INSIGHT:
- TWT (`final_objs["twt"]`) is the SOLE primary evaluation metric in an episodic scheduling MDP (gamma=0.999)!
- Use EXACT SYMMETRIC Potential-Based Reward Shaping (PBRS):
    `phi(m) = -m.estimated_twt_visible / C` (e.g., C = 50.0 or 100.0)
    `r_pbrs = 0.999 * phi(curr) - phi(prev)` (telescopes cleanly to `-final_twt / C`!).
- NEVER use asymmetric clipping (e.g. `max(-8, min(10, delta))`) — asymmetric bounds create an
  oscillatory reward-hacking loophole where worsening then recovering TWT yields free positive reward!
  If you damp exogenous spikes, use a strictly ODD symmetric function (e.g. `math.tanh(delta / scale)` or symmetric clip `max(-B, min(B, delta))`).
- Beware of REWARD HACKING: keep any setup/utilization auxiliary terms at ZERO or strictly < 5% of
  terminal TWT magnitude, and make terminal TWT clean and linear (`-final_objs["twt"] / 40.0`, clamped to [-50, 50])!
"""


@dataclass
class RewardEvolverConfig:
    generations: int = 3
    candidates_per_gen: int = 3
    proxy_episodes: int = 24
    proxy_eval_interval: int = 12
    code_temperature: float = 0.35
    reflect_temperature: float = 0.0
    max_repair_attempts: int = 1
    breakdown_policy: str = "requeue_repeat"
    seed: int = 42


@dataclass
class RewardCandidateEval:
    name: str
    generation: int
    code: str
    passed: bool
    error_msg: str = ""
    best_val_twt: float = float("inf")
    final_val_twt: float = float("inf")
    val_std_twt: float = 0.0
    val_mean_setup: float = 0.0
    val_mean_cmax: float = 0.0
    val_hcer: float = 0.0
    final_entropy: float = 0.0
    top_rule_share: float = 1.0
    rule_distribution: Dict[str, float] = None
    val_twt_curve: List[float] = None


def collect_sample_transitions(
    inst: DFJSPCDInstance,
    rule_portfolio: Sequence[Tuple[str, RuleFn]],
    breakdown_policy: str = "requeue_repeat",
) -> List[Tuple[ScheduleMetrics, ScheduleMetrics, dict, bool, Optional[Dict[str, float]]]]:
    """Collect a small real trajectory of transitions for reward sandbox stress testing."""
    sim = DFJSPCDSimulator(inst, breakdown_policy=breakdown_policy)
    snap = sim.reset()
    transitions = []
    _, rfn = rule_portfolio[0]
    while not sim.done:
        prev_m = snap.metrics
        next_snap, done, step_info = sim.step_rule(rfn)
        final_objs = sim.get_final_objectives() if done else None
        transitions.append((prev_m, next_snap.metrics, step_info, done, final_objs))
        snap = next_snap
    return transitions


class RewardEvolver:
    """Offline LLM trajectory-reflection reward function evolver (Inner Loop B)."""

    def __init__(self, llm: LLMClient, cfg: Optional[RewardEvolverConfig] = None) -> None:
        self.llm = llm
        self.cfg = cfg or RewardEvolverConfig()
        self.all_evals: List[RewardCandidateEval] = []
        self.history: List[dict] = []

    def _evaluate_candidate_via_proxy_ppo(
        self,
        name: str,
        gen: int,
        code: str,
        reward_fn: RewardFn,
        train_instances: Sequence[DFJSPCDInstance],
        val_instances: Sequence[DFJSPCDInstance],
        rule_portfolio: Sequence[Tuple[str, RuleFn]],
    ) -> RewardCandidateEval:
        """Run short-horizon HGAT-PPO proxy training to evaluate true TWT & diagnose reward hacking."""
        ppo_cfg = PPOConfig(
            encoder_type="HGAT",
            hidden_dim=64,
            num_heads=4,
            num_layers=2,
            lr=5e-4,
            gamma=0.999,
            gae_lambda=0.97,
            episodes_per_update=4,
            ppo_epochs=4,
            minibatch_size=64,
            seed=self.cfg.seed + gen,
            device="auto",
        )
        agent = HGATPPOAgent(num_actions=len(rule_portfolio), cfg=ppo_cfg)
        train_out = agent.train(
            train_instances=train_instances,
            val_instances=val_instances,
            rule_portfolio=rule_portfolio,
            reward_fn=reward_fn,
            num_episodes=self.cfg.proxy_episodes,
            eval_interval=self.cfg.proxy_eval_interval,
            breakdown_policy=self.cfg.breakdown_policy,
            verbose=False,
        )
        val_res = agent.evaluate(
            val_instances,
            rule_portfolio=rule_portfolio,
            reward_fn=reward_fn,
            breakdown_policy=self.cfg.breakdown_policy,
            deterministic=True,
        )
        val_curve = list(train_out["history"]["val_mean_twt"])
        ent_curve = list(train_out["history"]["entropy"])
        rule_dist = dict(val_res["rule_distribution"])
        top_share = max(rule_dist.values()) if rule_dist else 1.0

        return RewardCandidateEval(
            name=name,
            generation=gen,
            code=code,
            passed=True,
            best_val_twt=float(val_res["mean_twt"]),
            final_val_twt=float(val_curve[-1]) if val_curve else float(val_res["mean_twt"]),
            val_std_twt=float(val_res["std_twt"]),
            val_mean_setup=float(val_res["mean_setup"]),
            val_mean_cmax=float(val_res["mean_cmax"]),
            val_hcer=float(val_res["mean_hcer"]),
            final_entropy=float(ent_curve[-1]) if ent_curve else 0.0,
            top_rule_share=float(top_share),
            rule_distribution=rule_dist,
            val_twt_curve=val_curve,
        )

    def _reflect_on_trajectories(self, gen: int, baseline_eval: RewardCandidateEval) -> str:
        """Ask LLM Reflector to diagnose reward hacking, drift, or rule collapse."""
        valid = sorted([e for e in self.all_evals if e.passed], key=lambda e: e.best_val_twt)
        best = valid[0] if valid else baseline_eval
        worst = valid[-1] if len(valid) > 1 else baseline_eval

        def fmt_eval(e: RewardCandidateEval) -> str:
            top_rules = sorted((e.rule_distribution or {}).items(), key=lambda kv: -kv[1])[:4]
            rd_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in top_rules)
            return (
                f"Name: {e.name} | Best Val TWT: {e.best_val_twt:.2f} | Final Val TWT: {e.final_val_twt:.2f} | "
                f"Val TWT Curve: {[round(x, 1) for x in (e.val_twt_curve or [])]} | "
                f"Setup: {e.val_mean_setup:.1f} | Entropy: {e.final_entropy:.3f} | Top Rule Usage: [{rd_str}]\n"
                f"Code:\n```python\n{e.code}\n```"
            )

        prompt = f"""\
We are optimizing a dense reward function for HGAT-PPO solving DFJSP-CD (objective: MINIMIZE Total Weighted Tardiness TWT).
Baseline handcrafted reward achieved Val TWT = {baseline_eval.best_val_twt:.2f} (curve: {[round(x, 1) for x in (baseline_eval.val_twt_curve or [])]}).

=== BEST CANDIDATE SO FAR ===
{fmt_eval(best)}

=== WORST CANDIDATE SO FAR ===
{fmt_eval(worst)}

Diagnose in <= 120 words:
1. Did any candidate suffer from Reward Hacking (e.g., val TWT worsening later while setup drops, or collapsing 95%+ onto 1 suboptimal rule)?
2. Why did the best candidate outperform the worst?
3. Give 3 concrete mathematical improvements for Generation {gen} reward functions (e.g., exact potential-based shaping aligned with TWT, adaptive terminal weight, shock-resistant tardiness delta, mild non-dominant setup/breakdown shaping).
"""
        return self.llm.chat(
            user_prompt=prompt,
            temperature=self.cfg.reflect_temperature,
            max_tokens=800,
            tag=f"reward_reflect_g{gen}",
        )

    def _generate_reward_code(self, gen: int, idx: int, reflection: str, best_eval: RewardCandidateEval) -> str:
        prompt = f"""\
Design candidate #{idx} of Generation {gen} reward function for HGAT-PPO solving DFJSP-CD (minimize TWT).

Trajectory Reflection & Improvement Guidance:
{reflection}

Current Best Reward (Val TWT={best_eval.best_val_twt:.2f}):
```python
{best_eval.code}
```

{REWARD_API_CONTRACT}

Make candidate #{idx} mathematically distinct from other candidates in this generation while strictly aligning
step shaping with minimizing final exact `final_objs["twt"]`.
Output ONLY a single Python code block containing `def evolved_reward(prev_metrics, curr_metrics, step_info, done, final_objs=None): ...`.
"""
        resp = self.llm.chat(
            user_prompt=prompt,
            temperature=self.cfg.code_temperature,
            max_tokens=1500,
            tag=f"reward_gen_g{gen}_c{idx}",
        )
        return extract_python_code(resp)

    def _repair_reward_code(self, gen: int, idx: int, bad_code: str, error_msg: str) -> str:
        prompt = f"""\
Your previous reward function failed sandbox verification:
{error_msg}

Faulty code:
```python
{bad_code}
```

{REWARD_API_CONTRACT}
Fix the bug and output ONLY the corrected Python code block containing `def evolved_reward(prev_metrics, curr_metrics, step_info, done, final_objs=None): ...`.
"""
        resp = self.llm.chat(
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=1500,
            tag=f"reward_repair_g{gen}_c{idx}",
        )
        return extract_python_code(resp)

    def evolve(
        self,
        train_instances: Sequence[DFJSPCDInstance],
        val_instances: Sequence[DFJSPCDInstance],
        rule_portfolio: Sequence[Tuple[str, RuleFn]],
        out_dir: str | Path,
        verbose: bool = True,
    ) -> Tuple[RewardCandidateEval, Path]:
        """Run full offline Reward-Evo loop, export `evolved_reward.py` and history JSON."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        sample_transitions = collect_sample_transitions(
            val_instances[0], rule_portfolio, breakdown_policy=self.cfg.breakdown_policy
        )

        # Gen 0: Evaluate handcrafted baseline reward on the exact same proxy protocol
        base_code = (
            "def evolved_reward(prev_metrics, curr_metrics, step_info, done, final_objs=None):\n"
            "    delta = prev_metrics.estimated_twt_visible - curr_metrics.estimated_twt_visible\n"
            "    r = max(-2.0, min(2.0, delta / 50.0)) - 0.02 * float(step_info.get('setup_time', 0.0))\n"
            "    r += 0.3 * (curr_metrics.avg_utilization - prev_metrics.avg_utilization)\n"
            "    if done and final_objs is not None:\n"
            "        r += -float(final_objs.get('twt', 0.0)) / 100.0\n"
            "    return float(r)\n"
        )
        base_eval = self._evaluate_candidate_via_proxy_ppo(
            name="baseline_handcrafted",
            gen=0,
            code=base_code,
            reward_fn=handcrafted_dense_reward,
            train_instances=train_instances,
            val_instances=val_instances,
            rule_portfolio=rule_portfolio,
        )
        self.all_evals.append(base_eval)
        self.history.append(
            {
                "generation": 0,
                "best_name": base_eval.name,
                "best_val_twt": base_eval.best_val_twt,
                "final_val_twt": base_eval.final_val_twt,
            }
        )
        if verbose:
            print(
                f"[Reward-Evo Gen 0] baseline_handcrafted: best_val_TWT={base_eval.best_val_twt:.2f} | "
                f"curve={[round(x, 1) for x in base_eval.val_twt_curve]} | top_rule={base_eval.top_rule_share*100:.1f}%",
                flush=True,
            )

        best_so_far = base_eval

        for gen in range(1, self.cfg.generations + 1):
            reflection = self._reflect_on_trajectories(gen, base_eval)
            gen_passed = 0

            for idx in range(1, self.cfg.candidates_per_gen + 1):
                cand_name = f"reward_g{gen}_c{idx}"
                code = self._generate_reward_code(gen, idx, reflection, best_so_far)
                vres = verify_reward_code(code, cand_name, sample_transitions)

                repairs = 0
                while not vres.passed and repairs < self.cfg.max_repair_attempts:
                    repairs += 1
                    if verbose:
                        print(f"  [Gen {gen} #{idx}] Reward sandbox failed ({vres.error_msg}), repairing...", flush=True)
                    code = self._repair_reward_code(gen, idx, code, vres.error_msg)
                    vres = verify_reward_code(code, cand_name, sample_transitions)

                if not vres.passed or vres.fn is None:
                    self.all_evals.append(
                        RewardCandidateEval(
                            name=cand_name, generation=gen, code=code, passed=False, error_msg=vres.error_msg
                        )
                    )
                    if verbose:
                        print(f"  [Gen {gen} #{idx}] REJECT {cand_name}: {vres.error_msg}", flush=True)
                    continue

                gen_passed += 1
                ev = self._evaluate_candidate_via_proxy_ppo(
                    name=cand_name,
                    gen=gen,
                    code=code,
                    reward_fn=vres.fn,
                    train_instances=train_instances,
                    val_instances=val_instances,
                    rule_portfolio=rule_portfolio,
                )
                self.all_evals.append(ev)
                if ev.best_val_twt < best_so_far.best_val_twt:
                    best_so_far = ev

                if verbose:
                    print(
                        f"  [Gen {gen} #{idx}] {cand_name}: best_val_TWT={ev.best_val_twt:.2f} | "
                        f"final_TWT={ev.final_val_twt:.2f} | Setup={ev.val_mean_setup:.1f} | "
                        f"top_rule={ev.top_rule_share*100:.1f}%",
                        flush=True,
                    )

            self.history.append(
                {
                    "generation": gen,
                    "pass_rate": float(gen_passed / max(1, self.cfg.candidates_per_gen)),
                    "best_name": best_so_far.name,
                    "best_val_twt": best_so_far.best_val_twt,
                    "final_val_twt": best_so_far.final_val_twt,
                }
            )
            if verbose:
                print(
                    f"[Reward-Evo Gen {gen}] best={best_so_far.name} | best_val_TWT={best_so_far.best_val_twt:.2f}",
                    flush=True,
                )

        reward_file = out_path / "evolved_reward.py"
        self.export_reward_module(best_so_far, reward_file)
        (out_path / "reward_evo_history.json").write_text(
            json.dumps(
                {
                    "config": asdict(self.cfg),
                    "history": self.history,
                    "best_reward": asdict(best_so_far),
                    "all_candidates": [asdict(e) for e in self.all_evals],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return best_so_far, reward_file

    @staticmethod
    def export_reward_module(best_eval: RewardCandidateEval, filepath: Path) -> None:
        lines = [
            f'"""Auto-generated DFJSP-CD reward function from LLM Reward-Evo ({best_eval.name}).',
            f"Proxy Best Val TWT: {best_eval.best_val_twt:.2f}, Setup: {best_eval.val_mean_setup:.1f}",
            '"""',
            "",
            "import math",
            "import numpy as np",
            "",
            best_eval.code,
            "",
        ]
        filepath.write_text("\n".join(lines), encoding="utf-8")


def load_reward_module(filepath: str | Path) -> RewardFn:
    """Dynamically load exported `evolved_reward.py` and return `evolved_reward` callable."""
    path = Path(filepath)
    spec = importlib.util.spec_from_file_location("evolved_reward_loaded", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.evolved_reward
