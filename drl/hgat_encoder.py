"""Pure-PyTorch Heterogeneous Graph Attention Network (HGAT) encoder for DFJSP-CD.

Key properties:
1. Size-agnostic: handles arbitrary numbers of operations N_op and machines M without
   re-initializing weights, enabling zero-shot cross-scale generalization.
2. Edge-conditioned GATv2 message passing: explicitly injects (proc_time, sdst, is_feasible)
   into both attention logits and message values along bidirectional O <-> M edges, plus
   bidirectional intra-job precedence edges O <-> O.
3. Zero external C++ extension dependencies: runs natively on CPU or CUDA PyTorch using
   vectorized scatter_reduce / index_add with exact disjoint-union graph batching.
4. Includes `MLPEncoder` for the `w/o HGAT` ablation baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.graph_builder import HeteroGraphBuilder, HeteroGraphData


@dataclass
class BatchedHeteroGraph:
    """Disjoint-union batched heterogeneous graph tensors on target device."""

    op_x: torch.Tensor              # (total_ops, 7)
    machine_x: torch.Tensor         # (total_machines, 6)
    om_edge_index: torch.Tensor     # (2, total_om_edges) [op_idx; machine_idx]
    om_edge_attr: torch.Tensor      # (total_om_edges, 3)
    prec_edge_index: torch.Tensor   # (2, total_prec_edges) [pred_op; succ_op]
    global_x: torch.Tensor          # (B, 10)
    op_batch: torch.Tensor          # (total_ops,) graph index in [0, B-1]
    machine_batch: torch.Tensor     # (total_machines,) graph index in [0, B-1]
    batch_size: int
    rule_edge_indices: Optional[torch.Tensor] = None  # (B, K) global edge indices into om_edge_index


def collate_hetero_graphs(
    graphs: Sequence[HeteroGraphData],
    device: torch.device | str = "cpu",
) -> BatchedHeteroGraph:
    """Pack a list of variable-size HeteroGraphData into a single disjoint-union batch."""
    op_xs, m_xs, om_srcs, om_dsts, om_attrs, p_srcs, p_dsts, glob_xs = (
        [], [], [], [], [], [], [], []
    )
    op_batches, m_batches = [], []
    rule_edge_list = []
    has_rule_edges = all(g.rule_edge_indices is not None for g in graphs)
    op_offset = 0
    m_offset = 0
    e_offset = 0

    for b, g in enumerate(graphs):
        n_op = g.op_features.shape[0]
        n_m = g.machine_features.shape[0]
        n_e = g.om_edge_index.shape[1]

        op_xs.append(g.op_features)
        m_xs.append(g.machine_features)
        glob_xs.append(g.global_features)
        op_batches.append(np.full(n_op, b, dtype=np.int64))
        m_batches.append(np.full(n_m, b, dtype=np.int64))

        if has_rule_edges and g.rule_edge_indices is not None:
            rule_edge_list.append(g.rule_edge_indices + e_offset)

        if n_e > 0:
            om_srcs.append(g.om_edge_index[0] + op_offset)
            om_dsts.append(g.om_edge_index[1] + m_offset)
            om_attrs.append(g.om_edge_attr)

        if g.prec_edge_index.shape[1] > 0:
            p_srcs.append(g.prec_edge_index[0] + op_offset)
            p_dsts.append(g.prec_edge_index[1] + op_offset)

        op_offset += n_op
        m_offset += n_m
        e_offset += n_e

    dev = torch.device(device)
    op_x = torch.from_numpy(np.concatenate(op_xs, axis=0)).to(dev, non_blocking=True)
    machine_x = torch.from_numpy(np.concatenate(m_xs, axis=0)).to(dev, non_blocking=True)
    global_x = torch.from_numpy(np.stack(glob_xs, axis=0)).to(dev, non_blocking=True)
    op_batch = torch.from_numpy(np.concatenate(op_batches, axis=0)).to(dev, non_blocking=True)
    machine_batch = torch.from_numpy(np.concatenate(m_batches, axis=0)).to(dev, non_blocking=True)

    if om_srcs:
        om_edge_index = torch.from_numpy(
            np.stack([np.concatenate(om_srcs), np.concatenate(om_dsts)], axis=0)
        ).to(dev, non_blocking=True)
        om_edge_attr = torch.from_numpy(np.concatenate(om_attrs, axis=0)).to(dev, non_blocking=True)
    else:
        om_edge_index = torch.zeros((2, 0), dtype=torch.long, device=dev)
        om_edge_attr = torch.zeros((0, HeteroGraphBuilder.OM_EDGE_DIM), dtype=torch.float32, device=dev)

    if p_srcs:
        prec_edge_index = torch.from_numpy(
            np.stack([np.concatenate(p_srcs), np.concatenate(p_dsts)], axis=0)
        ).to(dev, non_blocking=True)
    else:
        prec_edge_index = torch.zeros((2, 0), dtype=torch.long, device=dev)

    rule_edge_indices = None
    if has_rule_edges and rule_edge_list and om_edge_index.shape[1] > 0:
        r_arr = np.stack(rule_edge_list, axis=0)
        r_arr = np.clip(r_arr, 0, om_edge_index.shape[1] - 1)
        rule_edge_indices = torch.from_numpy(r_arr).long().to(dev, non_blocking=True)

    return BatchedHeteroGraph(
        op_x=op_x,
        machine_x=machine_x,
        om_edge_index=om_edge_index,
        om_edge_attr=om_edge_attr,
        prec_edge_index=prec_edge_index,
        global_x=global_x,
        op_batch=op_batch,
        machine_batch=machine_batch,
        batch_size=len(graphs),
        rule_edge_indices=rule_edge_indices,
    )


def segment_softmax(scores: torch.Tensor, dst_idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable segmented softmax over incoming edges per destination node.

    Args:
        scores: (E, H) attention logits
        dst_idx: (E,) destination node indices in [0, num_nodes - 1]
        num_nodes: total number of destination nodes
    Returns:
        alpha: (E, H) normalized attention weights summing to 1 per destination node
    """
    if scores.shape[0] == 0:
        return scores

    H = scores.shape[1]
    idx_exp = dst_idx.unsqueeze(-1).expand(-1, H)
    max_vals = torch.full((num_nodes, H), -1e9, device=scores.device, dtype=scores.dtype)
    max_vals.scatter_reduce_(0, idx_exp, scores, reduce="amax", include_self=True)

    exp_scores = torch.exp((scores - max_vals[dst_idx]).clamp(min=-30.0, max=30.0))
    denom = torch.zeros((num_nodes, H), device=scores.device, dtype=scores.dtype)
    denom.index_add_(0, dst_idx, exp_scores)
    return exp_scores / denom[dst_idx].clamp_min(1e-9)


class BipartiteGATv2Conv(nn.Module):
    """Edge-conditioned multi-head GATv2 convolution from source nodes to destination nodes."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, use_edge_attr: bool = True) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_edge_attr = use_edge_attr

        self.lin_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_val = nn.Linear(hidden_dim, hidden_dim, bias=False)
        if use_edge_attr:
            self.lin_edge_att = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.lin_edge_val = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.att_vec = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.att_vec)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        h_src: torch.Tensor,
        h_dst: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_dst = h_dst.shape[0]
        if edge_index.shape[1] == 0:
            return torch.zeros_like(h_dst)

        src_idx = edge_index[0]
        dst_idx = edge_index[1]

        s_proj = self.lin_src(h_src)[src_idx].view(-1, self.num_heads, self.head_dim)
        d_proj = self.lin_dst(h_dst)[dst_idx].view(-1, self.num_heads, self.head_dim)
        v_proj = self.lin_val(h_src)[src_idx].view(-1, self.num_heads, self.head_dim)

        if self.use_edge_attr and edge_emb is not None:
            e_att = self.lin_edge_att(edge_emb).view(-1, self.num_heads, self.head_dim)
            e_val = self.lin_edge_val(edge_emb).view(-1, self.num_heads, self.head_dim)
            att_in = F.leaky_relu(s_proj + d_proj + e_att, negative_slope=0.2)
            msg = v_proj + e_val
        else:
            att_in = F.leaky_relu(s_proj + d_proj, negative_slope=0.2)
            msg = v_proj

        logits = (att_in * self.att_vec).sum(dim=-1)  # (E, H)
        alpha = segment_softmax(logits, dst_idx, num_dst)  # (E, H)

        weighted_msg = (msg * alpha.unsqueeze(-1)).reshape(-1, self.hidden_dim)
        agg = torch.zeros((num_dst, self.hidden_dim), device=h_dst.device, dtype=h_dst.dtype)
        agg.index_add_(0, dst_idx, weighted_msg)
        return self.out_proj(agg)


class HGATLayer(nn.Module):
    """Single heterogeneous message-passing block: O<->O precedence + O->M + M->O."""

    def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.prec_fwd = BipartiteGATv2Conv(hidden_dim, num_heads, use_edge_attr=False)
        self.prec_bwd = BipartiteGATv2Conv(hidden_dim, num_heads, use_edge_attr=False)
        self.o2m = BipartiteGATv2Conv(hidden_dim, num_heads, use_edge_attr=True)
        self.m2o = BipartiteGATv2Conv(hidden_dim, num_heads, use_edge_attr=True)

        self.norm_op_1 = nn.LayerNorm(hidden_dim)
        self.norm_m_1 = nn.LayerNorm(hidden_dim)
        self.ffn_op = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_m = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm_op_2 = nn.LayerNorm(hidden_dim)
        self.norm_m_2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_op: torch.Tensor,
        h_m: torch.Tensor,
        om_edge_index: torch.Tensor,
        om_edge_emb: torch.Tensor,
        prec_edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Machine update from eligible operations (O -> M)
        m_from_o = self.o2m(h_op, h_m, om_edge_index, om_edge_emb)
        h_m_mid = self.norm_m_1(h_m + F.elu(m_from_o))
        h_m_out = self.norm_m_2(h_m_mid + self.ffn_m(h_m_mid))

        # 2. Operation update from machines (M -> O) + bidirectional precedence (O <-> O)
        mo_edge_index = om_edge_index[[1, 0]]
        o_from_m = self.m2o(h_m_out, h_op, mo_edge_index, om_edge_emb)
        o_from_pred = self.prec_fwd(h_op, h_op, prec_edge_index)
        o_from_succ = self.prec_bwd(h_op, h_op, prec_edge_index[[1, 0]])

        h_op_mid = self.norm_op_1(h_op + F.elu(o_from_m + 0.5 * (o_from_pred + o_from_succ)))
        h_op_out = self.norm_op_2(h_op_mid + self.ffn_op(h_op_mid))
        return h_op_out, h_m_out


class GatedAttentionPool(nn.Module):
    """Size-agnostic gated attention readout over variable-size node sets."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h: torch.Tensor, batch_idx: torch.Tensor, batch_size: int) -> torch.Tensor:
        scores = self.gate(h)  # (N, 1)
        weights = segment_softmax(scores, batch_idx, batch_size)  # (N, 1)
        pooled = torch.zeros((batch_size, h.shape[1]), device=h.device, dtype=h.dtype)
        pooled.index_add_(0, batch_idx, h * weights)
        return pooled


class HGATEncoder(nn.Module):
    """Size-agnostic Heterogeneous Graph Attention Encoder for DFJSP-CD states."""

    def __init__(
        self,
        op_in_dim: int = HeteroGraphBuilder.OP_FEAT_DIM,
        machine_in_dim: int = HeteroGraphBuilder.MACHINE_FEAT_DIM,
        edge_in_dim: int = HeteroGraphBuilder.OM_EDGE_DIM,
        global_in_dim: int = HeteroGraphBuilder.GLOBAL_FEAT_DIM,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.op_in = nn.Sequential(
            nn.Linear(op_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )
        self.m_in = nn.Sequential(
            nn.Linear(machine_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.ELU(),
        )
        self.global_in = nn.Sequential(
            nn.Linear(global_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )

        self.layers = nn.ModuleList(
            [HGATLayer(hidden_dim, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.op_pool = GatedAttentionPool(hidden_dim)
        self.m_pool = GatedAttentionPool(hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )
        # Learnable residual gate: ensures HGAT strictly generalizes global MLP context
        # with low early-episode variance while smoothly incorporating graph topology.
        self.graph_gate = nn.Parameter(torch.tensor(0.25))

    def forward_nodes(
        self, batch: BatchedHeteroGraph
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (h_op, h_m, e_om, h_global_fused) for both rule-selection and direct (O,M) heads."""
        h_op = self.op_in(batch.op_x)
        h_m = self.m_in(batch.machine_x)
        e_om = self.edge_in(batch.om_edge_attr)

        for layer in self.layers:
            h_op, h_m = layer(h_op, h_m, batch.om_edge_index, e_om, batch.prec_edge_index)

        g_op = self.op_pool(h_op, batch.op_batch, batch.batch_size)
        g_m = self.m_pool(h_m, batch.machine_batch, batch.batch_size)
        g_ctx = self.global_in(batch.global_x)

        fused = torch.cat([g_op, g_m, g_ctx], dim=-1)
        h_state = g_ctx + self.graph_gate * self.fusion(fused)
        return h_op, h_m, e_om, h_state

    def forward(self, batch: BatchedHeteroGraph) -> torch.Tensor:
        _, _, _, h_state = self.forward_nodes(batch)
        return h_state  # (B, hidden_dim)


class MLPEncoder(nn.Module):
    """Global-feature-only MLP encoder for the `w/o HGAT` ablation baseline."""

    def __init__(
        self,
        global_in_dim: int = HeteroGraphBuilder.GLOBAL_FEAT_DIM,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(global_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )

    def forward(self, batch: BatchedHeteroGraph) -> torch.Tensor:
        return self.net(batch.global_x)
