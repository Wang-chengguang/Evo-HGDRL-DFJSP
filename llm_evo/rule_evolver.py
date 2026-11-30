"""Inner Loop A: LLM-Driven Portfolio-Complementary Dispatching Rule Evolution (Rule-Evo).

Unlike single-rule AHD (e.g., EoH) that selects only the best average rule,
Rule-Evo evolves a K-rule portfolio A* = {r_1, ..., r_K} explicitly optimizing:
    J(S) = OracleEnvelopeTWT(S) + lambda_mean * MeanTWT(S) - lambda_div * PairwiseDiversity(S)
so that HGAT-PPO receives a compact, high-performing, functionally orthogonal action library
with deterministic HCER = 0.00%.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import inspect
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.baseline_rules import BASELINE_RULES, RuleFn
from env.des_simulator import DFJSPCDSimulator, EnvSnapshot
from env.instance_gen import DFJSPCDInstance
from .llm_client import LLMClient, extract_json_block, extract_python_code
from .sandbox_verifier import RuleVerificationResult, verify_rule_code


RULE_API_CONTRACT = """\
You must write ONE self-contained Python function named `def evolved_rule(snapshot):`
that returns a feasible `(job_id, machine_id)` tuple chosen STRICTLY from `snapshot.feasible_pairs`.

Available read-only attributes & methods on `snapshot`:
- `snapshot.now`: float (current simulation clock)
- `snapshot.m_num`: int (total machines)
- `snapshot.num_families`: int (number of SDST job families)
- `snapshot.last_event_type`: str ("OP_COMPLETE", "JOB_ARRIVAL", "MACHINE_BREAKDOWN", "MACHINE_REPAIR", "INIT")
- `snapshot.feasible_pairs`: tuple of `(job_id: int, machine_id: int)` currently ready & idle (ALWAYS non-empty)
- `snapshot.get_proc_time(job_id, machine_id) -> float`: processing time of job's ready op on machine
- `snapshot.get_setup_time(machine_id, job_id) -> float`: exact SDST setup time on machine (0 if same family or first op)
- `snapshot.get_total_exec_time(job_id, machine_id) -> float`: setup_time + proc_time
- `snapshot.visible_jobs[job_id]`: object with fields:
    `.arrival_time` (float), `.due_date` (float), `.weight` (float: 1.0/2.0/3.0 priority),
    `.family` (int), `.num_ops` (int), `.completed_ops` (int), `.next_op_idx` (int),
    `.remaining_mean_proc_time` (float), `.remaining_work_ratio` (float),
    `.affected_by_breakdown` (bool), `.ops` (tuple of dicts {m_id: proc_time})
- `snapshot.machines[machine_id]`: object with fields:
    `.status` ("IDLE"|"BUSY"|"BROKEN"), `.utilization` (float in [0,1]),
    `.last_family` (Optional[int]), `.completed_ops_count` (int),
    `.total_proc_time` (float), `.total_setup_time` (float), `.repair_until` (float)
- `snapshot.metrics`: object with fields:
    `.avg_utilization`, `.util_std`, `.actual_tard_rate`, `.estimated_tard_rate`,
    `.num_broken_machines`, `.num_idle_machines`, `.num_ready_ops`, `.num_affected_ready_ops`

Allowed imports/modules: `math`, `np` (numpy) ONLY. Do NOT import os/sys/random or anything else.
Always iterate over `snapshot.feasible_pairs` and return one `(jid, mid)` from it.
Be fast (O(|feasible_pairs|)) and scale-invariant across different machine counts (m=6..30).
"""


@dataclass
class RuleEvolverConfig:
    portfolio_size: int = 6
    generations: int = 3
    candidates_per_gen: int = 4
    code_temperature: float = 0.3
    critic_temperature: float = 0.0
    lambda_mean: float = 0.35
    lambda_div: float = 12.0
    max_twt_ratio: float = 1.18  # Quality gate: reject weak rules >18% worse than best rule in archive
    ablation_no_diversity: bool = False  # Set True for Step 4 `w/o Diversity` ablation
    seed_with_baselines: bool = True
    max_repair_attempts: int = 1
    breakdown_policy: str = "requeue_repeat"


def collect_probe_snapshots(
    instances: Sequence[DFJSPCDInstance],
    max_probes: int = 45,
    breakdown_policy: str = "requeue_repeat",
) -> List[EnvSnapshot]:
    """Collect a diverse fixed set of multi-phase shop snapshots for diversity measurement."""
    probes_by_phase: Dict[str, List[EnvSnapshot]] = {
        "normal": [],
        "high_tardiness": [],
        "breakdown_active": [],
    }
    quota = max(5, max_probes // 3)
    rule_fn = BASELINE_RULES["WEDD_ECT"]

    for inst in instances:
        sim = DFJSPCDSimulator(inst, breakdown_policy=breakdown_policy)
        snap = sim.reset()
        step = 0
        while not sim.done:
            if len(snap.feasible_pairs) >= 3 and step % 4 == 0:
                m = snap.metrics
                if m.num_broken_machines > 0 or m.num_affected_ready_ops > 0:
                    ph = "breakdown_active"
                elif m.actual_tard_rate > 0.15 or m.estimated_tard_rate > 0.35:
                    ph = "high_tardiness"
                else:
                    ph = "normal"
                if len(probes_by_phase[ph]) < quota:
                    probes_by_phase[ph].append(snap)
            snap, _, _ = sim.step_rule(rule_fn)
            step += 1

    all_probes = (
        probes_by_phase["normal"]
        + probes_by_phase["high_tardiness"]
        + probes_by_phase["breakdown_active"]
    )
    return all_probes[:max_probes]


def pairwise_disagreement(sig_a: Sequence[Tuple[int, int]], sig_b: Sequence[Tuple[int, int]]) -> float:
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    diffs = sum(1 for a, b in zip(sig_a, sig_b) if a != b)
    return float(diffs / len(sig_a))


def evaluate_portfolio_objective(
    selected: Sequence[RuleVerificationResult],
    lambda_mean: float = 0.25,
    lambda_div: float = 25.0,
) -> Dict[str, float]:
    """Compute Oracle Envelope TWT, Mean TWT, Pairwise Diversity, and combined objective J(S)."""
    if not selected:
        return {"oracle_twt": float("inf"), "mean_twt": float("inf"), "diversity": 0.0, "score": float("inf")}

    twt_mat = np.array([r.per_instance_twts for r in selected], dtype=np.float64)  # (K, N_val)
    oracle_twt = float(np.mean(np.min(twt_mat, axis=0)))
    mean_twt = float(np.mean([r.mean_twt for r in selected]))

    if len(selected) >= 2:
        divs = []
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                divs.append(pairwise_disagreement(selected[i].decision_signature, selected[j].decision_signature))
        diversity = float(np.mean(divs))
    else:
        diversity = 0.0

    score = oracle_twt + lambda_mean * mean_twt - lambda_div * diversity
    return {
        "oracle_twt": oracle_twt,
        "mean_twt": mean_twt,
        "diversity": diversity,
        "score": float(score),
    }


def select_complementary_portfolio(
    archive: Sequence[RuleVerificationResult],
    k: int,
    lambda_mean: float = 0.35,
    lambda_div: float = 12.0,
    no_diversity: bool = False,
    max_twt_ratio: float = 1.18,
) -> Tuple[List[RuleVerificationResult], Dict[str, float]]:
    """Quality-gated greedy marginal-gain subset selection for K strong complementary rules."""
    valid = [r for r in archive if r.passed]
    if len(valid) <= k:
        metrics = evaluate_portfolio_objective(valid, lambda_mean, 0.0 if no_diversity else lambda_div)
        return list(valid), metrics

    # Apply quality gate: prioritize rules within `max_twt_ratio` of best single rule so weak rules
    # cannot dilute the PPO action space purely for diversity points.
    best_single = min(r.mean_twt for r in valid)
    gated = [r for r in valid if r.mean_twt <= best_single * max_twt_ratio]
    pool = gated if len(gated) >= k else sorted(valid, key=lambda r: r.mean_twt)[: max(k, len(gated) + 2)]

    if no_diversity:
        top_k = sorted(pool, key=lambda r: r.mean_twt)[:k]
        metrics = evaluate_portfolio_objective(top_k, lambda_mean, 0.0)
        return top_k, metrics

    remaining = list(pool)
    best_first = min(remaining, key=lambda r: r.mean_twt)
    selected = [best_first]
    remaining.remove(best_first)

    while len(selected) < k and remaining:
        best_cand = None
        best_score = float("inf")
        for cand in remaining:
            # Skip near-identical clones (zero disagreement with an already selected rule)
            min_div = min(pairwise_disagreement(cand.decision_signature, s.decision_signature) for s in selected)
            penalty = 1e6 if min_div < 1e-6 else 0.0
            m = evaluate_portfolio_objective(selected + [cand], lambda_mean, lambda_div)
            sc = m["score"] + penalty
            if sc < best_score:
                best_score = sc
                best_cand = cand
        assert best_cand is not None
        selected.append(best_cand)
        remaining.remove(best_cand)

    final_metrics = evaluate_portfolio_objective(selected, lambda_mean, lambda_div)
    return selected, final_metrics


class RuleEvolver:
    """Offline LLM-driven portfolio-complementary rule evolver (Inner Loop A)."""

    def __init__(self, llm: LLMClient, cfg: Optional[RuleEvolverConfig] = None) -> None:
        self.llm = llm
        self.cfg = cfg or RuleEvolverConfig()
        self.archive: List[RuleVerificationResult] = []
        self.history: List[dict] = []

    def _seed_archive(
        self,
        val_instances: Sequence[DFJSPCDInstance],
        probe_snapshots: Sequence[EnvSnapshot],
    ) -> None:
        if not self.cfg.seed_with_baselines:
            return
        # Seed with 3 diverse handcrafted references (not all 8, leaving room for LLM discovery)
        seed_names = ["SPT_TOTAL", "WEDD_ECT", "ATCS"]
        for name in seed_names:
            fn = BASELINE_RULES[name]
            src = inspect.getsource(fn)
            # Wrap into standard `evolved_rule` signature for clean exportability
            wrapped = src.replace(f"def {fn.__name__}(", "def evolved_rule(")
            wrapped = wrapped.replace("Tuple[int, int]", "").replace("-> :", ":")
            # Remove type annotations referencing EnvSnapshot so standalone export has zero extra imports
            wrapped = wrapped.replace(": EnvSnapshot", "").replace("-> Tuple[int, int]", "")
            res = verify_rule_code(
                code=wrapped,
                name=f"seed_{name.lower()}",
                val_instances=val_instances,
                probe_snapshots=probe_snapshots,
                breakdown_policy=self.cfg.breakdown_policy,
            )
            if res.passed:
                self.archive.append(res)

    def _critic_diagnose(
        self,
        gen: int,
        portfolio: Sequence[RuleVerificationResult],
        val_instances: Sequence[DFJSPCDInstance],
    ) -> List[dict]:
        """Ask LLM Critic to analyze current portfolio gaps and propose M distinct new rule archetypes."""
        summary_lines = []
        for r in portfolio:
            summary_lines.append(
                f"- {r.name}: Mean_TWT={r.mean_twt:.2f} (std={r.std_twt:.2f}), "
                f"Mean_Setup={r.mean_setup:.1f}, Mean_Cmax={r.mean_cmax:.1f}"
            )
        # Identify hardest instances where current portfolio Oracle TWT is still high
        if portfolio:
            twt_mat = np.array([r.per_instance_twts for r in portfolio])
            oracle_per_inst = np.min(twt_mat, axis=0)
            worst_idx = np.argsort(-oracle_per_inst)[:3]
            hard_desc = ", ".join(
                f"{val_instances[i].instance_id}(m={val_instances[i].m_num}, oracle_TWT={oracle_per_inst[i]:.1f})"
                for i in worst_idx
            )
        else:
            hard_desc = "None yet"

        prompt = f"""\
We are solving Dynamic Flexible Job Shop Scheduling with Compound Disturbances (DFJSP-CD):
- Dynamic Poisson job arrivals with priority weights w_i in {{1, 2, 3}}
- Machine random breakdowns (requeue_repeat)
- Sequence-Dependent Setup Times (SDST) across job families
- Primary objective: minimize Total Weighted Tardiness (TWT = sum w_i * max(C_i - D_i, 0)).

An HGAT-PPO agent will dynamically switch among a portfolio of K={self.cfg.portfolio_size} complementary rules.
Therefore, we do NOT want {self.cfg.candidates_per_gen} copies of the same heuristic; we want diverse,
high-performing, scale-invariant rules that specialize in complementary shop regimes
(e.g., weighted tardiness + setup joint index, slack-to-remaining-work lookahead, bottleneck machine load & speed ratio,
breakdown-affected rush recovery, scale-normalized composite urgency).

Generation {gen} Current Portfolio Performance:
{chr(10).join(summary_lines) if summary_lines else "(empty)"}
Hardest validation instances (highest Oracle TWT): {hard_desc}

Propose EXACTLY {self.cfg.candidates_per_gen} distinct, mathematically principled new rule archetypes to generate next.
Return strictly valid JSON:
{{
  "diagnosis": "Concise diagnosis of current portfolio gaps (<= 60 words)",
  "archetypes": [
    {{"name": "short_snake_case_name", "focus": "Clear mathematical idea and target shop regime"}}
  ]
}}
"""
        resp = self.llm.chat(
            user_prompt=prompt,
            temperature=self.cfg.critic_temperature,
            max_tokens=1024,
            tag=f"rule_critic_g{gen}",
        )
        parsed = extract_json_block(resp)
        archetypes = []
        if parsed and isinstance(parsed.get("archetypes"), list):
            archetypes = parsed["archetypes"][: self.cfg.candidates_per_gen]
        while len(archetypes) < self.cfg.candidates_per_gen:
            k = len(archetypes) + 1
            archetypes.append(
                {
                    "name": f"adaptive_rule_g{gen}_{k}",
                    "focus": "Scale-invariant joint weighted tardiness, SDST setup awareness, and machine speed/load balancing.",
                }
            )
        return archetypes

    def _generate_rule_code(
        self,
        gen: int,
        idx: int,
        archetype: dict,
        best_examples: Sequence[RuleVerificationResult],
    ) -> str:
        ex_text = ""
        if best_examples:
            top = best_examples[0]
            ex_text = f"\nCurrent best rule ({top.name}, Mean_TWT={top.mean_twt:.2f}, Setup={top.mean_setup:.1f}):\n```python\n{top.code}\n```\n"

        prompt = f"""\
Design a new dispatching rule for DFJSP-CD minimizing Total Weighted Tardiness (TWT).
Target Archetype:
- Name idea: {archetype.get('name', f'rule_g{gen}_{idx}')}
- Mathematical Focus: {archetype.get('focus', '')}
{ex_text}
{RULE_API_CONTRACT}

Design tips for superior DFJSP-CD TWT performance:
- Normalize processing time, setup time, and slack relative to the current feasible candidates so the rule generalizes zero-shot across m=6, m=10, and m=20 machines!
- Consider job priority `weight`, remaining work `remaining_mean_proc_time`, current machine `utilization`, `get_setup_time(mid, jid)`, `get_proc_time(jid, mid)`, and `affected_by_breakdown`.
- Avoid division by zero (clamp denominators with `max(1e-6, ...)`).

Output ONLY a single Python code block containing `def evolved_rule(snapshot): ...`.
"""
        resp = self.llm.chat(
            user_prompt=prompt,
            temperature=self.cfg.code_temperature,
            max_tokens=1500,
            tag=f"rule_gen_g{gen}_c{idx}",
        )
        return extract_python_code(resp)

    def _repair_rule_code(self, gen: int, idx: int, bad_code: str, error_msg: str) -> str:
        prompt = f"""\
Your previous dispatching rule failed sandbox verification with error:
{error_msg}

Faulty code:
```python
{bad_code}
```

{RULE_API_CONTRACT}

Fix the bug and output ONLY the corrected Python code block containing `def evolved_rule(snapshot): ...`.
"""
        resp = self.llm.chat(
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=1500,
            tag=f"rule_repair_g{gen}_c{idx}",
        )
        return extract_python_code(resp)

    def evolve(
        self,
        val_instances: Sequence[DFJSPCDInstance],
        out_dir: str | Path,
        verbose: bool = True,
    ) -> Tuple[List[RuleVerificationResult], Path]:
        """Run full offline Rule-Evo loop, export `evolved_rules.py` and history JSON."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        probe_snapshots = collect_probe_snapshots(
            val_instances, max_probes=45, breakdown_policy=self.cfg.breakdown_policy
        )
        self._seed_archive(val_instances, probe_snapshots)

        portfolio, p_metrics = select_complementary_portfolio(
            self.archive,
            k=self.cfg.portfolio_size,
            lambda_mean=self.cfg.lambda_mean,
            lambda_div=self.cfg.lambda_div,
            no_diversity=self.cfg.ablation_no_diversity,
            max_twt_ratio=self.cfg.max_twt_ratio,
        )
        self.history.append(
            {
                "generation": 0,
                "archive_size": len(self.archive),
                "pass_rate": 1.0,
                "best_single_twt": min((r.mean_twt for r in self.archive), default=float("inf")),
                **p_metrics,
                "selected_names": [r.name for r in portfolio],
            }
        )
        if verbose:
            print(
                f"[Rule-Evo Gen 0] archive={len(self.archive)} | "
                f"best_single_TWT={self.history[-1]['best_single_twt']:.2f} | "
                f"oracle_TWT={p_metrics['oracle_twt']:.2f} | div={p_metrics['diversity']:.3f}",
                flush=True,
            )

        for gen in range(1, self.cfg.generations + 1):
            archetypes = self._critic_diagnose(gen, portfolio, val_instances)
            gen_passed = 0
            gen_total = len(archetypes)

            for idx, arch in enumerate(archetypes, start=1):
                raw_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(arch.get("name", f"r{idx}")))
                cand_name = f"evo_g{gen}_{idx}_{raw_name[:20].strip('_')}"
                best_ex = sorted(self.archive, key=lambda r: r.mean_twt)[:1]
                code = self._generate_rule_code(gen, idx, arch, best_ex)

                res = verify_rule_code(
                    code=code,
                    name=cand_name,
                    val_instances=val_instances,
                    probe_snapshots=probe_snapshots,
                    breakdown_policy=self.cfg.breakdown_policy,
                )
                repairs = 0
                while not res.passed and repairs < self.cfg.max_repair_attempts:
                    repairs += 1
                    if verbose:
                        print(f"  [Gen {gen} #{idx}] Sandbox failed ({res.error_msg}), attempting repair...", flush=True)
                    code = self._repair_rule_code(gen, idx, code, res.error_msg)
                    res = verify_rule_code(
                        code=code,
                        name=cand_name,
                        val_instances=val_instances,
                        probe_snapshots=probe_snapshots,
                        breakdown_policy=self.cfg.breakdown_policy,
                    )

                if res.passed:
                    gen_passed += 1
                    self.archive.append(res)
                    if verbose:
                        print(
                            f"  [Gen {gen} #{idx}] PASS {cand_name}: "
                            f"TWT={res.mean_twt:.2f} | Setup={res.mean_setup:.1f} | HCER={res.mean_hcer*100:.2f}%",
                            flush=True,
                        )
                else:
                    if verbose:
                        print(f"  [Gen {gen} #{idx}] REJECT {cand_name}: {res.error_msg}", flush=True)

            portfolio, p_metrics = select_complementary_portfolio(
                self.archive,
                k=self.cfg.portfolio_size,
                lambda_mean=self.cfg.lambda_mean,
                lambda_div=self.cfg.lambda_div,
                no_diversity=self.cfg.ablation_no_diversity,
                max_twt_ratio=self.cfg.max_twt_ratio,
            )
            gen_record = {
                "generation": gen,
                "archive_size": len(self.archive),
                "pass_rate": float(gen_passed / max(1, gen_total)),
                "best_single_twt": min((r.mean_twt for r in self.archive), default=float("inf")),
                **p_metrics,
                "selected_names": [r.name for r in portfolio],
            }
            self.history.append(gen_record)
            if verbose:
                print(
                    f"[Rule-Evo Gen {gen}] pass={gen_passed}/{gen_total} | "
                    f"best_single_TWT={gen_record['best_single_twt']:.2f} | "
                    f"oracle_TWT={p_metrics['oracle_twt']:.2f} | div={p_metrics['diversity']:.3f}",
                    flush=True,
                )

        rules_file = out_path / "evolved_rules.py"
        self.export_rules_module(portfolio, rules_file)
        (out_path / "rule_evo_history.json").write_text(
            json.dumps(
                {
                    "config": asdict(self.cfg),
                    "history": self.history,
                    "selected_rules": [
                        {
                            "name": r.name,
                            "mean_twt": r.mean_twt,
                            "std_twt": r.std_twt,
                            "mean_setup": r.mean_setup,
                            "mean_cmax": r.mean_cmax,
                            "mean_hcer": r.mean_hcer,
                        }
                        for r in portfolio
                    ],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return portfolio, rules_file

    @staticmethod
    def export_rules_module(portfolio: Sequence[RuleVerificationResult], filepath: Path) -> None:
        """Write a clean, standalone, human-readable `evolved_rules.py` module."""
        lines = [
            '"""Auto-generated complementary DFJSP-CD dispatching rules from LLM Rule-Evo (HCER=0.00%)."""',
            "",
            "import math",
            "import numpy as np",
            "",
        ]
        entries = []
        for idx, r in enumerate(portfolio):
            safe_fn_name = f"rule_{idx}_{''.join(c if c.isalnum() or c == '_' else '_' for c in r.name)}"
            body = r.code.replace("def evolved_rule(", f"def {safe_fn_name}(", 1)
            lines.append(f"# Mean TWT={r.mean_twt:.2f}, Mean Setup={r.mean_setup:.1f}, HCER={r.mean_hcer*100:.2f}%")
            lines.append(body)
            lines.append("")
            entries.append((r.name, safe_fn_name))

        lines.append("EVOLVED_RULES = {")
        for rname, fn_name in entries:
            lines.append(f'    "{rname}": {fn_name},')
        lines.append("}")
        lines.append("")
        lines.append("def get_evolved_rule_list():")
        lines.append("    return list(EVOLVED_RULES.items())")
        lines.append("")
        filepath.write_text("\n".join(lines), encoding="utf-8")


def load_rules_module(filepath: str | Path) -> List[Tuple[str, RuleFn]]:
    """Dynamically load exported `evolved_rules.py` and return [(name, fn), ...]."""
    path = Path(filepath)
    spec = importlib.util.spec_from_file_location("evolved_rules_loaded", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.get_evolved_rule_list())
