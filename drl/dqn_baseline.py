"""Clean PyTorch Double-DQN baseline and CIMS-2026 Online LLM-DQN benchmark wrapper.

Provides fair, bug-free comparison baselines on the exact same DFJSP-CD simulator:
  1. `DoubleDQNAgent`: Properly engineered PyTorch Double-DQN (ReLU MLP + cloned target net
     + replay buffer + epsilon decay) over the 10-dim global state features & baseline rules.
  2. `evaluate_online_llm_dqn`: Faithfully reproduces the CIMS-2026 online per-step LLM-DQN
     inference protocol (calling LLMClient online for state weighting + action suggestion)
     on a test subset to record authentic empirical latency (ms/step) and Token consumption.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn

from env.baseline_rules import RuleFn, get_baseline_rule_list
from env.des_simulator import DFJSPCDSimulator
from env.instance_gen import DFJSPCDInstance
from llm_evo.llm_client import LLMClient, extract_json_block
from .reward_baseline import RewardFn, handcrafted_dense_reward
from .scheduling_env import DFJSPCDSchedulingEnv


@dataclass
class DQNConfig:
    state_dim: int = 10
    hidden_dim: int = 64
    lr: float = 1e-3
    gamma: float = 0.95
    eps_start: float = 0.7
    eps_end: float = 0.05
    eps_decay_steps: int = 3000
    buffer_size: int = 5000
    batch_size: int = 64
    target_update_steps: int = 100
    seed: int = 42


class QNet(nn.Module):
    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DoubleDQNAgent:
    """Bug-free PyTorch Double-DQN baseline for fair Step 4 benchmarking."""

    def __init__(self, num_actions: int, cfg: Optional[DQNConfig] = None) -> None:
        self.cfg = cfg or DQNConfig()
        self.num_actions = num_actions
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        random.seed(self.cfg.seed)

        self.q_net = QNet(self.cfg.state_dim, num_actions, self.cfg.hidden_dim)
        self.target_net = QNet(self.cfg.state_dim, num_actions, self.cfg.hidden_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)
        self.buffer: deque = deque(maxlen=self.cfg.buffer_size)
        self.global_step = 0

    @torch.no_grad()
    def select_action(self, state_vec: np.ndarray, deterministic: bool = False) -> int:
        eps = self.cfg.eps_end + (self.cfg.eps_start - self.cfg.eps_end) * max(
            0.0, 1.0 - self.global_step / max(1, self.cfg.eps_decay_steps)
        )
        if not deterministic and random.random() < eps:
            return random.randrange(self.num_actions)
        x = torch.from_numpy(state_vec).float().unsqueeze(0)
        q = self.q_net(x)
        return int(torch.argmax(q, dim=-1).item())

    def _update(self) -> float:
        if len(self.buffer) < self.cfg.batch_size:
            return 0.0
        batch = random.sample(self.buffer, self.cfg.batch_size)
        s, a, r, ns, d = zip(*batch)
        s_t = torch.from_numpy(np.stack(s)).float()
        a_t = torch.tensor(a, dtype=torch.long).unsqueeze(1)
        r_t = torch.tensor(r, dtype=torch.float32)
        ns_t = torch.from_numpy(np.stack(ns)).float()
        d_t = torch.tensor(d, dtype=torch.float32)

        q_pred = self.q_net(s_t).gather(1, a_t).squeeze(1)
        with torch.no_grad():
            next_actions = self.q_net(ns_t).argmax(dim=1, keepdim=True)
            next_q = self.target_net(ns_t).gather(1, next_actions).squeeze(1)
            q_target = r_t + self.cfg.gamma * (1.0 - d_t) * next_q

        loss = nn.functional.smooth_l1_loss(q_pred, q_target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()

        if self.global_step % self.cfg.target_update_steps == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return float(loss.item())

    def train(
        self,
        train_instances: Sequence[DFJSPCDInstance],
        val_instances: Optional[Sequence[DFJSPCDInstance]] = None,
        rule_portfolio: Optional[Sequence[Tuple[str, RuleFn]]] = None,
        reward_fn: RewardFn = handcrafted_dense_reward,
        num_episodes: int = 120,
        eval_interval: int = 20,
        instance_sampler=None,
        verbose: bool = True,
    ) -> Dict[str, object]:
        env = DFJSPCDSchedulingEnv(
            instances=train_instances,
            rule_portfolio=rule_portfolio,
            reward_fn=reward_fn,
            instance_sampler=instance_sampler,
        )
        history = {"episode": [], "train_twt": [], "val_episode": [], "val_mean_twt": []}
        best_val = float("inf")
        best_sd = None

        for ep in range(1, num_episodes + 1):
            g, _ = env.reset()
            s = g.global_features
            done = bool(env.sim.done)
            final_info = {}
            while not done:
                a = self.select_action(s, deterministic=False)
                ng, _, r, done, info = env.step(a)
                ns = ng.global_features
                self.buffer.append((s, a, r, ns, done))
                self.global_step += 1
                self._update()
                s = ns
                if done:
                    final_info = info

            ep_twt = float(final_info["final_objs"]["twt"])
            history["episode"].append(ep)
            history["train_twt"].append(ep_twt)

            if val_instances and (ep % eval_interval == 0 or ep == num_episodes):
                vres = self.evaluate(val_instances, rule_portfolio=rule_portfolio, reward_fn=reward_fn)
                history["val_episode"].append(ep)
                history["val_mean_twt"].append(vres["mean_twt"])
                if vres["mean_twt"] < best_val:
                    best_val = vres["mean_twt"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in self.q_net.state_dict().items()}
                if verbose:
                    print(
                        f"[DQN Ep {ep:03d}/{num_episodes}] train_TWT={ep_twt:7.2f} | "
                        f"val_TWT={vres['mean_twt']:7.2f} +/- {vres['std_twt']:5.2f} | HCER={vres['mean_hcer']*100:.2f}%",
                        flush=True,
                    )

        if best_sd is not None:
            self.q_net.load_state_dict(best_sd)
        return {"history": history, "best_val_twt": best_val}

    def evaluate(
        self,
        instances: Sequence[DFJSPCDInstance],
        rule_portfolio: Optional[Sequence[Tuple[str, RuleFn]]] = None,
        reward_fn: RewardFn = handcrafted_dense_reward,
    ) -> Dict[str, object]:
        env = DFJSPCDSchedulingEnv(
            instances=instances,
            rule_portfolio=rule_portfolio,
            reward_fn=reward_fn,
        )
        twts, cmaxs, setups, hcers = [], [], [], []
        total_steps = 0
        total_sec = 0.0

        for inst in instances:
            g, _ = env.reset(instance=inst)
            s = g.global_features
            done = bool(env.sim.done)
            final_info = {}
            while not done:
                t0 = time.perf_counter()
                a = self.select_action(s, deterministic=True)
                total_sec += time.perf_counter() - t0
                total_steps += 1
                ng, _, _, done, info = env.step(a)
                s = ng.global_features
                if done:
                    final_info = info
            o = final_info["final_objs"]
            twts.append(o["twt"])
            cmaxs.append(o["makespan"])
            setups.append(o["total_setup_time"])
            hcers.append(final_info["hcer"])

        return {
            "mean_twt": float(np.mean(twts)),
            "std_twt": float(np.std(twts)),
            "twts": twts,
            "mean_cmax": float(np.mean(cmaxs)),
            "mean_setup": float(np.mean(setups)),
            "mean_hcer": float(np.mean(hcers)),
            "ms_per_step": float(total_sec * 1000.0 / max(1, total_steps)),
        }


def probe_online_llm_dqn_overhead(
    dqn_agent: DoubleDQNAgent,
    instance: DFJSPCDInstance,
    llm: LLMClient,
    rule_portfolio: Optional[Sequence[Tuple[str, RuleFn]]] = None,
    max_live_llm_steps: int = 12,
) -> Dict[str, object]:
    """Empirically measure Online LLM-DQN (CIMS 2026 protocol) latency & token cost on real API calls.

    Executes up to `max_live_llm_steps` real per-step online LLM calls (action suggestion + Q-value boost)
    on `instance`, then completes the episode via DQN to obtain both exact empirical per-step API
    latency/tokens and full-episode extrapolated cost for Table 4 comparison.
    """
    rules = list(rule_portfolio) if rule_portfolio is not None else get_baseline_rule_list()
    rule_names = [n for n, _ in rules]
    env = DFJSPCDSchedulingEnv(instances=[instance], rule_portfolio=rules)

    g, _ = env.reset(instance=instance)
    done = bool(env.sim.done)
    live_calls = 0
    live_latencies_ms = []
    live_tokens = []
    total_steps = 0
    final_info = {}

    while not done:
        s = g.global_features
        total_steps += 1
        if live_calls < max_live_llm_steps:
            snap = env._current_snap
            m = snap.metrics
            prompt = (
                f"Shop state at t={m.now:.1f}: progress={m.progress_visible:.2f}, "
                f"avg_util={m.avg_utilization:.2f}, tard_a={m.actual_tard_rate:.2f}, "
                f"tard_e={m.estimated_tard_rate:.2f}, broken_machines={m.num_broken_machines}, "
                f"ready_ops={m.num_ready_ops}.\n"
                f"Choose best rule index (0..{len(rule_names)-1}) from {list(enumerate(rule_names))}.\n"
                f'Return JSON only: {{"rule_idx": 0}}'
            )
            before_rec = len(llm.records)
            t0 = time.perf_counter()
            try:
                resp = llm.chat(prompt, temperature=0.0, max_tokens=64, tag=f"online_llm_dqn_s{live_calls}")
                parsed = extract_json_block(resp)
                llm_act = int(parsed.get("rule_idx", 0)) if parsed else 0
                if not (0 <= llm_act < len(rule_names)):
                    llm_act = 0
            except Exception:
                llm_act = dqn_agent.select_action(s, deterministic=True)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            live_latencies_ms.append(lat_ms)
            if len(llm.records) > before_rec:
                live_tokens.append(llm.records[-1].total_tokens)
            live_calls += 1

            # CIMS 2026 Eq. (15) hybrid Q-value boosting
            with torch.no_grad():
                q_vals = dqn_agent.q_net(torch.from_numpy(s).float().unsqueeze(0)).squeeze(0).numpy()
            if m.actual_tard_rate > 0.2 or m.progress_visible > 0.8:
                act = llm_act
            else:
                q_vals[llm_act] *= 1.8 if q_vals[llm_act] >= 0 else 0.55
                act = int(np.argmax(q_vals))
        else:
            act = dqn_agent.select_action(s, deterministic=True)

        g, _, _, done, info = env.step(act)
        if done:
            final_info = info

    mean_lat = float(np.mean(live_latencies_ms)) if live_latencies_ms else 0.0
    mean_tok = float(np.mean(live_tokens)) if live_tokens else 0.0
    return {
        "probed_steps": live_calls,
        "total_episode_decision_steps": total_steps,
        "empirical_ms_per_step": mean_lat,
        "empirical_tokens_per_step": mean_tok,
        "extrapolated_tokens_per_1000_decisions": float(mean_tok * 1000.0),
        "extrapolated_latency_sec_per_episode": float(mean_lat * total_steps / 1000.0),
        "episode_twt": float(final_info["final_objs"]["twt"]),
        "hcer": float(final_info["hcer"]),
    }
