"""Heterogeneous disjunctive graph builder for DFJSP-CD.

Converts a strictly causal `EnvSnapshot` into a size-agnostic heterogeneous graph:
  - Operation nodes V_O (7 features): only arrived & uncompleted operations
  - Machine nodes   V_M (6 features): all machines with live availability/breakdown/family state
  - O-M edges       E_om (3 features): (proc_time, sdst_time, est_finish_delta)
  - O-O edges       E_prec: intra-job precedence links between uncompleted operations
  - Global context  g (10 features): normalized shop-level dynamic state summary

Designed to work natively with pure NumPy (zero hard dependency on PyG in Step 1),
while offering `to_torch()` / `to_pyg_heterodata()` hooks for Step 2 HGAT-PPO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .des_simulator import EnvSnapshot, MachineStatus, OpStatus


@dataclass
class HeteroGraphData:
    """Size-agnostic heterogeneous graph representation of the visible shop state."""

    op_features: np.ndarray        # (N_op, 7), float32
    machine_features: np.ndarray   # (M, 6), float32
    om_edge_index: np.ndarray      # (2, E_om), int64: [op_local_idx; machine_id]
    om_edge_attr: np.ndarray       # (E_om, 3), float32: [norm_pt, norm_sdst, is_feasible_now]
    prec_edge_index: np.ndarray    # (2, E_prec), int64: [pred_op_local_idx; succ_op_local_idx]
    global_features: np.ndarray    # (10,), float32
    op_index_map: Dict[Tuple[int, int], int]  # (job_id, op_idx) -> local op node idx
    rule_edge_indices: Optional[np.ndarray] = None  # (K,), int64: om_edge idx proposed by each rule k

    def to_pyg_heterodata(self):
        """Convert to torch_geometric.data.HeteroData when PyTorch Geometric is available."""
        import torch
        from torch_geometric.data import HeteroData

        data = HeteroData()
        data["op"].x = torch.from_numpy(self.op_features)
        data["machine"].x = torch.from_numpy(self.machine_features)
        data["op", "on", "machine"].edge_index = torch.from_numpy(self.om_edge_index)
        data["op", "on", "machine"].edge_attr = torch.from_numpy(self.om_edge_attr)
        data["machine", "rev_on", "op"].edge_index = torch.from_numpy(self.om_edge_index[[1, 0]])
        data["machine", "rev_on", "op"].edge_attr = torch.from_numpy(self.om_edge_attr)
        data["op", "precedes", "op"].edge_index = torch.from_numpy(self.prec_edge_index)
        data.global_x = torch.from_numpy(self.global_features).unsqueeze(0)
        return data


class HeteroGraphBuilder:
    """Builds normalized, strictly causal heterogeneous graphs from `EnvSnapshot`."""

    OP_FEAT_DIM = 7
    MACHINE_FEAT_DIM = 6
    OM_EDGE_DIM = 3
    GLOBAL_FEAT_DIM = 10

    def __init__(self, time_scale: float = 100.0, weight_scale: float = 3.0) -> None:
        self.time_scale = float(time_scale)
        self.weight_scale = float(weight_scale)

    def build(self, snapshot: EnvSnapshot) -> HeteroGraphData:
        now = snapshot.now
        ts = self.time_scale
        feasible_set = set(snapshot.feasible_pairs)

        op_feats: List[List[float]] = []
        op_index_map: Dict[Tuple[int, int], int] = {}
        om_src: List[int] = []
        om_dst: List[int] = []
        om_attr: List[List[float]] = []
        prec_src: List[int] = []
        prec_dst: List[int] = []

        # 1. Operation nodes & edges (strictly only arrived & uncompleted operations)
        for jid in sorted(snapshot.visible_jobs.keys()):
            job = snapshot.visible_jobs[jid]
            if job.completed_ops >= job.num_ops:
                continue

            prev_local_idx = None
            rem_ops_total = job.num_ops - job.completed_ops
            # Precompute cumulative remaining mean processing time from each op j onward
            cum_rem = [0.0] * job.num_ops
            acc = 0.0
            for j in range(job.num_ops - 1, job.completed_ops - 1, -1):
                mean_pt = sum(job.ops[j].values()) / len(job.ops[j])
                if j == job.next_op_idx:
                    mean_pt *= job.remaining_work_ratio
                acc += mean_pt
                cum_rem[j] = acc

            for op_idx in range(job.completed_ops, job.num_ops):
                local_idx = len(op_feats)
                op_index_map[(jid, op_idx)] = local_idx

                is_next = op_idx == job.next_op_idx
                is_ready = 1.0 if (is_next and job.next_op_status == OpStatus.READY.value) else 0.0
                is_running = 1.0 if (is_next and job.next_op_status == OpStatus.RUNNING.value) else 0.0
                mean_pt = sum(job.ops[op_idx].values()) / len(job.ops[op_idx])
                if is_next:
                    mean_pt *= job.remaining_work_ratio

                rem_pt_here = cum_rem[op_idx]
                slack_ratio = (job.due_date - now - rem_pt_here) / max(1.0, rem_pt_here)
                slack_clipped = float(np.clip(slack_ratio, -5.0, 5.0)) / 5.0
                rem_ops_norm = (job.num_ops - op_idx) / max(1.0, float(job.num_ops))
                affected = 1.0 if (is_next and job.affected_by_breakdown) else 0.0

                op_feats.append(
                    [
                        is_ready,
                        is_running,
                        float(np.clip(mean_pt / ts, 0.0, 5.0)),
                        float(np.clip(rem_pt_here / (ts * 3.0), 0.0, 5.0)),
                        slack_clipped,
                        job.weight / self.weight_scale,
                        affected if is_next else rem_ops_norm * 0.0,
                    ]
                )

                # Precedence edge
                if prev_local_idx is not None:
                    prec_src.append(prev_local_idx)
                    prec_dst.append(local_idx)
                prev_local_idx = local_idx

                # Operation-Machine eligibility edges
                for mid, base_pt in job.ops[op_idx].items():
                    pt = base_pt * (job.remaining_work_ratio if is_next else 1.0)
                    m_view = snapshot.machines[mid]
                    if m_view.last_family is None or m_view.last_family == job.family:
                        sdst_val = 0.0
                    else:
                        sdst_val = float(snapshot.sdst[mid, m_view.last_family, job.family])
                    is_feas = 1.0 if (is_next and (jid, mid) in feasible_set) else 0.0

                    om_src.append(local_idx)
                    om_dst.append(mid)
                    om_attr.append(
                        [
                            float(np.clip(pt / ts, 0.0, 5.0)),
                            float(np.clip(sdst_val / ts, 0.0, 2.0)),
                            is_feas,
                        ]
                    )

        # Fallback dummy op node if called at terminal state
        if not op_feats:
            op_feats.append([0.0] * self.OP_FEAT_DIM)

        # 2. Machine nodes
        m_feats: List[List[float]] = []
        num_fam = max(1, snapshot.num_families)
        for m in snapshot.machines:
            is_idle = 1.0 if m.status == MachineStatus.IDLE.value else 0.0
            is_broken = 1.0 if m.status == MachineStatus.BROKEN.value else 0.0
            rem_busy = max(0.0, m.busy_until - now) if m.status == MachineStatus.BUSY.value else 0.0
            rem_repair = max(0.0, m.repair_until - now) if is_broken > 0.5 else 0.0
            fam_norm = ((m.last_family + 1) / float(num_fam)) if m.last_family is not None else 0.0
            m_feats.append(
                [
                    is_idle,
                    is_broken,
                    float(np.clip(rem_busy / ts, 0.0, 5.0)),
                    float(np.clip(rem_repair / ts, 0.0, 5.0)),
                    float(np.clip(m.utilization, 0.0, 1.0)),
                    fam_norm,
                ]
            )

        # 3. Global shop context vector (10 dims)
        met = snapshot.metrics
        global_x = np.array(
            [
                met.progress_visible,
                met.avg_utilization,
                met.util_std,
                met.actual_tard_rate,
                met.estimated_tard_rate,
                met.num_broken_machines / max(1.0, float(snapshot.m_num)),
                met.num_idle_machines / max(1.0, float(snapshot.m_num)),
                min(1.0, met.num_ready_ops / max(1.0, float(snapshot.m_num * 2))),
                min(1.0, met.num_affected_ready_ops / max(1.0, float(snapshot.m_num))),
                float(np.clip(met.total_setup_time / (ts * snapshot.m_num), 0.0, 5.0)),
            ],
            dtype=np.float32,
        )

        om_edge_index = (
            np.array([om_src, om_dst], dtype=np.int64)
            if om_src
            else np.zeros((2, 0), dtype=np.int64)
        )
        om_edge_attr = (
            np.array(om_attr, dtype=np.float32)
            if om_attr
            else np.zeros((0, self.OM_EDGE_DIM), dtype=np.float32)
        )
        prec_edge_index = (
            np.array([prec_src, prec_dst], dtype=np.int64)
            if prec_src
            else np.zeros((2, 0), dtype=np.int64)
        )

        return HeteroGraphData(
            op_features=np.array(op_feats, dtype=np.float32),
            machine_features=np.array(m_feats, dtype=np.float32),
            om_edge_index=om_edge_index,
            om_edge_attr=om_edge_attr,
            prec_edge_index=prec_edge_index,
            global_features=global_x,
            op_index_map=op_index_map,
        )
