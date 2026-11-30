"""RL environment wrapper around DFJSPCDSimulator + HeteroGraphBuilder + pluggable rule portfolio & reward.

Cleanly decouples:
  - Discrete-event physics (`DFJSPCDSimulator`)
  - State graph encoding (`HeteroGraphBuilder`)
  - Action portfolio (`rule_portfolio`: baseline rules in Step 2, LLM-evolved rules in Step 3)
  - Reward computation (`reward_fn`: handcrafted in Step 2, LLM-evolved in Step 3)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.baseline_rules import RuleFn, get_baseline_rule_list
from env.des_simulator import DFJSPCDSimulator, EnvSnapshot
from env.graph_builder import HeteroGraphBuilder, HeteroGraphData
from env.instance_gen import DFJSPCDInstance
from .reward_baseline import RewardFn, handcrafted_dense_reward


class DFJSPCDSchedulingEnv:
    """Gym-like scheduling environment for rule-portfolio HGAT-PPO training & evaluation."""

    def __init__(
        self,
        instances: Sequence[DFJSPCDInstance],
        rule_portfolio: Optional[Sequence[Tuple[str, RuleFn]]] = None,
        reward_fn: RewardFn = handcrafted_dense_reward,
        breakdown_policy: str = "requeue_repeat",
        graph_builder: Optional[HeteroGraphBuilder] = None,
        skip_trivial: bool = True,
        instance_sampler=None,  # Optional Callable[[int], DFJSPCDInstance] for online domain randomization
    ) -> None:
        if not instances and instance_sampler is None:
            raise ValueError("instances or instance_sampler must be provided")
        self.instances: List[DFJSPCDInstance] = list(instances)
        self.instance_sampler = instance_sampler
        self.rule_portfolio: List[Tuple[str, RuleFn]] = (
            list(rule_portfolio) if rule_portfolio is not None else get_baseline_rule_list()
        )
        self.rule_names: List[str] = [name for name, _ in self.rule_portfolio]
        self.num_actions: int = len(self.rule_portfolio)
        self.reward_fn: RewardFn = reward_fn
        self.breakdown_policy: str = breakdown_policy
        self.graph_builder: HeteroGraphBuilder = graph_builder or HeteroGraphBuilder()
        self.skip_trivial: bool = skip_trivial

        self.sim: Optional[DFJSPCDSimulator] = None
        self._current_snap: Optional[EnvSnapshot] = None
        self._inst_cursor: int = 0
        self.episode_rule_counts: np.ndarray = np.zeros(self.num_actions, dtype=np.int64)
        self.episode_rule_fallback_count: int = 0
        self.episode_phase_rule_counts: Dict[str, np.ndarray] = {}
        self.episode_trivial_skips: int = 0
        self._cached_rule_pairs: Optional[List[Tuple[int, int]]] = None

    def _attach_rule_proposals(self, graph: HeteroGraphData, snap: EnvSnapshot) -> None:
        """Evaluate every rule k on the causal snapshot to map each rule to its proposed O-M edge index."""
        self._cached_rule_pairs = None
        if not snap.feasible_pairs or graph.om_edge_index.shape[1] == 0:
            graph.rule_edge_indices = np.zeros(self.num_actions, dtype=np.int64)
            return

        # Map feasible (job_id, machine_id) -> edge index in graph.om_edge_index
        feas_edge_idx = np.where(graph.om_edge_attr[:, 2] > 0.5)[0]
        inv_op_map = {local_i: jid for (jid, _op_idx), local_i in graph.op_index_map.items()}
        pair_to_edge: Dict[Tuple[int, int], int] = {}
        for ei in feas_edge_idx:
            local_op = int(graph.om_edge_index[0, ei])
            mid = int(graph.om_edge_index[1, ei])
            pair_to_edge[(inv_op_map[local_op], mid)] = int(ei)

        fallback_pair = snap.feasible_pairs[0]
        fallback_edge = pair_to_edge.get(fallback_pair, int(feas_edge_idx[0]) if len(feas_edge_idx) > 0 else 0)
        feasible_set = set(snap.feasible_pairs)

        edge_ids = np.full(self.num_actions, fallback_edge, dtype=np.int64)
        cached_pairs: List[Tuple[int, int]] = []
        for k, (_rname, rfn) in enumerate(self.rule_portfolio):
            try:
                jid, mid = rfn(snap)
                pair = (int(jid), int(mid))
                if pair not in feasible_set:
                    pair = fallback_pair
            except Exception:
                pair = fallback_pair
            cached_pairs.append(pair)
            edge_ids[k] = pair_to_edge.get(pair, fallback_edge)

        graph.rule_edge_indices = edge_ids
        self._cached_rule_pairs = cached_pairs

    def _auto_advance_trivial(self) -> Tuple[float, bool]:
        """Auto-dispatch forced states where only 1 feasible (job, machine) pair exists."""
        assert self.sim is not None and self._current_snap is not None
        acc_reward = 0.0
        done = self.sim.done
        while self.skip_trivial and not done and len(self._current_snap.feasible_pairs) == 1:
            prev_metrics = self._current_snap.metrics
            jid, mid = self._current_snap.feasible_pairs[0]
            next_snap, done, step_info = self.sim.step_pair(jid, mid)
            final_objs = self.sim.get_final_objectives() if done else None
            acc_reward += self.reward_fn(prev_metrics, next_snap.metrics, step_info, done, final_objs)
            self._current_snap = next_snap
            self.episode_trivial_skips += 1
        return float(acc_reward), done

    def reset(self, instance: Optional[DFJSPCDInstance] = None) -> Tuple[HeteroGraphData, np.ndarray]:
        """Reset environment on a given instance, online domain-randomized sampler, or instance pool."""
        if instance is None:
            if self.instance_sampler is not None:
                instance = self.instance_sampler(self._inst_cursor)
            else:
                instance = self.instances[self._inst_cursor % len(self.instances)]
            self._inst_cursor += 1

        self.sim = DFJSPCDSimulator(instance, breakdown_policy=self.breakdown_policy)
        self._current_snap = self.sim.reset()
        self.episode_rule_counts = np.zeros(self.num_actions, dtype=np.int64)
        self.episode_rule_fallback_count = 0
        self.episode_trivial_skips = 0
        self.episode_phase_rule_counts = {
            "normal": np.zeros(self.num_actions, dtype=np.int64),
            "high_tardiness": np.zeros(self.num_actions, dtype=np.int64),
            "breakdown_active": np.zeros(self.num_actions, dtype=np.int64),
        }

        if self.skip_trivial and not self.sim.done and len(self._current_snap.feasible_pairs) == 1:
            self._auto_advance_trivial()

        graph = self.graph_builder.build(self._current_snap)
        action_mask = self._compute_action_mask(self._current_snap)
        return graph, action_mask

    def _compute_action_mask(self, snap: EnvSnapshot) -> np.ndarray:
        """All rules are valid whenever feasible_pairs is non-empty."""
        if not snap.feasible_pairs:
            return np.zeros(self.num_actions, dtype=bool)
        return np.ones(self.num_actions, dtype=bool)

    def _classify_phase(self, snap: EnvSnapshot) -> str:
        met = snap.metrics
        if met.num_broken_machines > 0 or met.num_affected_ready_ops > 0:
            return "breakdown_active"
        if met.actual_tard_rate > 0.15 or met.estimated_tard_rate > 0.35:
            return "high_tardiness"
        return "normal"

    def step(self, action_idx: int) -> Tuple[HeteroGraphData, np.ndarray, float, bool, dict]:
        """Execute rule `action_idx` on current causal snapshot, guarantee HCER=0%, return transition."""
        assert self.sim is not None and self._current_snap is not None
        prev_snap = self._current_snap
        prev_metrics = prev_snap.metrics
        phase = self._classify_phase(prev_snap)

        self.episode_rule_counts[action_idx] += 1
        self.episode_phase_rule_counts[phase][action_idx] += 1

        # Hard-constraint safety gate: reuse cached causal rule proposal or validate directly
        if self._cached_rule_pairs is not None and action_idx < len(self._cached_rule_pairs):
            jid, mid = self._cached_rule_pairs[action_idx]
            if (jid, mid) not in set(prev_snap.feasible_pairs):
                self.episode_rule_fallback_count += 1
                jid, mid = prev_snap.feasible_pairs[0]
        else:
            _, rule_fn = self.rule_portfolio[action_idx]
            feasible_set = set(prev_snap.feasible_pairs)
            try:
                jid, mid = rule_fn(prev_snap)
                jid, mid = int(jid), int(mid)
                if (jid, mid) not in feasible_set:
                    raise ValueError(f"Rule returned infeasible pair ({jid}, {mid})")
            except Exception:
                self.episode_rule_fallback_count += 1
                jid, mid = prev_snap.feasible_pairs[0]

        next_snap, done, step_info = self.sim.step_pair(jid, mid)
        self._current_snap = next_snap

        final_objs = self.sim.get_final_objectives() if done else None
        reward = self.reward_fn(prev_metrics, next_snap.metrics, step_info, done, final_objs)

        # Auto-advance subsequent forced single-choice states without losing intermediate rewards
        if not done and self.skip_trivial:
            extra_r, done = self._auto_advance_trivial()
            reward += extra_r
            next_snap = self._current_snap
            if done:
                final_objs = self.sim.get_final_objectives()

        next_graph = self.graph_builder.build(next_snap)
        next_mask = self._compute_action_mask(next_snap)

        info = dict(step_info)
        info["phase"] = phase
        info["action_rule"] = self.rule_names[action_idx]
        if done and final_objs is not None:
            rep = self.sim.verify_schedule()
            info["final_objs"] = final_objs
            info["hcer"] = rep.hcer
            info["is_valid"] = rep.is_valid
            info["rule_counts"] = self.episode_rule_counts.copy()
            info["phase_rule_counts"] = {k: v.copy() for k, v in self.episode_phase_rule_counts.items()}
            info["rule_fallbacks"] = self.episode_rule_fallback_count
            info["trivial_skips"] = self.episode_trivial_skips

        return next_graph, next_mask, float(reward), done, info
