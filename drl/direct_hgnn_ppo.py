"""End-to-End Direct (Operation, Machine) Graph Reinforcement Learning Baseline (DirectHGNN-PPO).

Directly scores every feasible (ready_op, idle_machine) edge using the exact same `HGATEncoder`
node & edge embeddings (à la Song et al., IEEE TII 2023; Pang et al., ASOC 2026), without any
rule portfolio. Provides the critical non-rule-based neural baseline requested by SCI Q1/Q2 reviewers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from env.des_simulator import DFJSPCDSimulator, EnvSnapshot
from env.graph_builder import HeteroGraphBuilder, HeteroGraphData
from env.instance_gen import DFJSPCDInstance
from .hgat_encoder import HGATEncoder, collate_hetero_graphs
from .ppo_agent import RunningRewardScaler
from .reward_baseline import RewardFn, handcrafted_dense_reward


@dataclass
class DirectHGNNConfig:
    hidden_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    lr: float = 5e-4
    lr_min: float = 1e-4
    gamma: float = 0.999
    gae_lambda: float = 0.97
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef_start: float = 0.02
    entropy_coef_end: float = 0.002
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    episodes_per_update: int = 4
    seed: int = 42


class DirectPairActorCritic(nn.Module):
    """Scores variable-size feasible (op, machine) edges directly from HGAT node/edge embeddings."""

    def __init__(self, cfg: DirectHGNNConfig) -> None:
        super().__init__()
        self.encoder = HGATEncoder(
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
        )
        d = cfg.hidden_dim
        self.pair_scorer = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.ELU(),
            nn.Linear(d, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(d, d),
            nn.ELU(),
            nn.Linear(d, 1),
        )

    def forward_single(
        self,
        graph: HeteroGraphData,
        feasible_edge_indices: torch.Tensor,  # (K_feas,) indices into graph.om_edge_index
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = collate_hetero_graphs([graph], device=device)
        h_op, h_m, e_om, h_state = self.encoder.forward_nodes(batch)

        op_ids = batch.om_edge_index[0, feasible_edge_indices]
        m_ids = batch.om_edge_index[1, feasible_edge_indices]
        h_g_rep = h_state.expand(feasible_edge_indices.shape[0], -1)

        pair_in = torch.cat([h_op[op_ids], h_m[m_ids], e_om[feasible_edge_indices], h_g_rep], dim=-1)
        logits = self.pair_scorer(pair_in).squeeze(-1)  # (K_feas,)
        value = self.critic(h_state).squeeze()
        return logits, value


def _extract_feasible_edges(graph: HeteroGraphData, snap: EnvSnapshot) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Map feasible (job_id, machine_id) pairs to indices in graph.om_edge_index."""
    # graph.om_edge_attr[:, 2] == 1.0 marks currently feasible (next ready op, idle healthy machine) edges!
    feas_edge_idx = np.where(graph.om_edge_attr[:, 2] > 0.5)[0]
    inv_op_map = {local_i: jid for (jid, _op_idx), local_i in graph.op_index_map.items()}
    pairs: List[Tuple[int, int]] = []
    for ei in feas_edge_idx:
        local_op = int(graph.om_edge_index[0, ei])
        mid = int(graph.om_edge_index[1, ei])
        pairs.append((inv_op_map[local_op], mid))
    return pairs, feas_edge_idx.astype(np.int64)


class DirectHGNNPPOAgent:
    """End-to-end direct (O, M) pair selection PPO baseline using the identical HGAT encoder."""

    def __init__(self, cfg: Optional[DirectHGNNConfig] = None) -> None:
        self.cfg = cfg or DirectHGNNConfig()
        self.device = torch.device("cpu")
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.net = DirectPairActorCritic(self.cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.graph_builder = HeteroGraphBuilder()

    def _run_episode(
        self,
        instance: DFJSPCDInstance,
        reward_fn: RewardFn,
        deterministic: bool = False,
        reward_scaler: Optional[RunningRewardScaler] = None,
        breakdown_policy: str = "requeue_repeat",
    ) -> Tuple[List[dict], Dict[str, float], float, float]:
        sim = DFJSPCDSimulator(instance, breakdown_policy=breakdown_policy)
        snap = sim.reset()
        traj: List[dict] = []
        infer_sec = 0.0
        n_dec = 0

        while not sim.done:
            if len(snap.feasible_pairs) == 1:
                prev_m = snap.metrics
                jid, mid = snap.feasible_pairs[0]
                next_snap, done, step_info = sim.step_pair(jid, mid)
                final_objs = sim.get_final_objectives() if done else None
                r = reward_fn(prev_m, next_snap.metrics, step_info, done, final_objs)
                if traj:
                    traj[-1]["reward"] += reward_scaler.scale(r, done) if reward_scaler else r
                    if done:
                        traj[-1]["done"] = True
                snap = next_snap
                continue

            graph = self.graph_builder.build(snap)
            pairs, feas_idx = _extract_feasible_edges(graph, snap)
            feas_t = torch.from_numpy(feas_idx).long().to(self.device)

            t0 = time.perf_counter()
            with torch.no_grad():
                logits, val = self.net.forward_single(graph, feas_t, self.device)
                dist = Categorical(logits=logits)
                if deterministic:
                    act_i = int(torch.argmax(logits).item())
                    logp = float(dist.log_prob(torch.tensor(act_i, device=self.device)).item())
                else:
                    act_t = dist.sample()
                    act_i = int(act_t.item())
                    logp = float(dist.log_prob(act_t).item())
            infer_sec += time.perf_counter() - t0
            n_dec += 1

            jid, mid = pairs[act_i]
            prev_m = snap.metrics
            next_snap, done, step_info = sim.step_pair(jid, mid)
            final_objs = sim.get_final_objectives() if done else None
            r = reward_fn(prev_m, next_snap.metrics, step_info, done, final_objs)
            train_r = reward_scaler.scale(r, done) if reward_scaler else r

            if not deterministic:
                traj.append(
                    {
                        "graph": graph,
                        "feas_idx": feas_idx,
                        "action": act_i,
                        "log_prob": logp,
                        "value": float(val.item()),
                        "reward": float(train_r),
                        "done": done,
                    }
                )
            snap = next_snap

        rep = sim.verify_schedule()
        objs = sim.get_final_objectives()
        return traj, objs, rep.hcer, float(infer_sec * 1000.0 / max(1, n_dec))

    def _update(self, buffer: List[dict], ent_coef: float) -> None:
        if not buffer:
            return
        n = len(buffer)
        rewards = [x["reward"] for x in buffer]
        values = [x["value"] for x in buffer]
        dones = [x["done"] for x in buffer]

        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            non_term = 0.0 if dones[t] else 1.0
            next_v = 0.0 if (t == n - 1 or dones[t]) else values[t + 1]
            delta = rewards[t] + self.cfg.gamma * next_v * non_term - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_term * gae
            adv[t] = gae
        rets = adv + np.asarray(values, dtype=np.float32)
        ep_start = 0
        for t in range(n):
            if dones[t] or t == n - 1:
                seg = adv[ep_start : t + 1]
                if len(seg) >= 2:
                    adv[ep_start : t + 1] = (seg - float(seg.mean())) / (float(seg.std()) + 1e-8)
                ep_start = t + 1
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        self.net.train()
        # Batched forward over mini-chunks of 32 variable-action steps (exact gradients, ~6x faster!)
        chunk = 32
        for _ in range(self.cfg.ppo_epochs):
            perm = np.random.permutation(n)
            for s in range(0, n, chunk):
                idxs = perm[s : s + chunk]
                self.optimizer.zero_grad(set_to_none=True)

                graphs = [buffer[i]["graph"] for i in idxs]
                batch = collate_hetero_graphs(graphs, device=self.device)
                h_op, h_m, e_om, h_state = self.net.encoder.forward_nodes(batch)
                vals = self.net.critic(h_state).squeeze(-1)  # (B,)

                edge_offsets = []
                cur_e = 0
                for g in graphs:
                    edge_offsets.append(cur_e)
                    cur_e += g.om_edge_index.shape[1]

                all_feas = []
                all_g_idx = []
                lens = []
                for b_i, i in enumerate(idxs):
                    fi = buffer[i]["feas_idx"]
                    all_feas.append(fi + edge_offsets[b_i])
                    all_g_idx.append(np.full(len(fi), b_i, dtype=np.int64))
                    lens.append(len(fi))

                feas_cat = torch.from_numpy(np.concatenate(all_feas)).long().to(self.device)
                g_idx_cat = torch.from_numpy(np.concatenate(all_g_idx)).long().to(self.device)
                op_ids = batch.om_edge_index[0, feas_cat]
                m_ids = batch.om_edge_index[1, feas_cat]
                pair_in = torch.cat([h_op[op_ids], h_m[m_ids], e_om[feas_cat], h_state[g_idx_cat]], dim=-1)
                logits_all = self.net.pair_scorer(pair_in).squeeze(-1)
                logits_splits = torch.split(logits_all, lens)

                loss_sum = torch.tensor(0.0, device=self.device)
                for b_i, (i, logits) in enumerate(zip(idxs, logits_splits)):
                    item = buffer[i]
                    dist = Categorical(logits=logits)
                    act_t = torch.tensor(item["action"], dtype=torch.long, device=self.device)
                    new_logp = dist.log_prob(act_t)
                    ratio = torch.exp((new_logp - item["log_prob"]).clamp(-20.0, 20.0))
                    a_i = float(adv[i])
                    surr1 = ratio * a_i
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * a_i
                    p_loss = -torch.min(surr1, surr2)
                    v_loss = 0.5 * (vals[b_i] - float(rets[i])) ** 2
                    ent = dist.entropy()
                    loss_sum = loss_sum + (p_loss + self.cfg.value_coef * v_loss - ent_coef * ent)
                loss = loss_sum / len(idxs)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

    def train(
        self,
        train_instances: Sequence[DFJSPCDInstance],
        val_instances: Sequence[DFJSPCDInstance],
        reward_fn: RewardFn = handcrafted_dense_reward,
        num_episodes: int = 120,
        eval_interval: int = 20,
        instance_sampler=None,
        verbose: bool = True,
    ) -> Dict[str, object]:
        scaler = RunningRewardScaler(gamma=self.cfg.gamma)
        buf: List[dict] = []
        history = {"episode": [], "train_twt": [], "val_episode": [], "val_mean_twt": []}
        best_val = float("inf")
        best_sd = None

        for ep in range(1, num_episodes + 1):
            frac = (ep - 1) / max(1, num_episodes)
            cur_lr = self.cfg.lr_min + 0.5 * (self.cfg.lr - self.cfg.lr_min) * (1.0 + np.cos(np.pi * frac))
            for pg in self.optimizer.param_groups:
                pg["lr"] = float(cur_lr)

            inst = instance_sampler(ep - 1) if instance_sampler is not None else train_instances[(ep - 1) % len(train_instances)]
            self.net.eval()
            traj, objs, _hcer, _ms = self._run_episode(inst, reward_fn, deterministic=False, reward_scaler=scaler)
            buf.extend(traj)
            history["episode"].append(ep)
            history["train_twt"].append(objs["twt"])

            if ep % self.cfg.episodes_per_update == 0 or ep == num_episodes:
                ent_c = self.cfg.entropy_coef_start * (1.0 - frac) + self.cfg.entropy_coef_end * frac
                self._update(buf, ent_c)
                buf.clear()

            if val_instances and (ep % eval_interval == 0 or ep == num_episodes):
                ev = self.evaluate(val_instances, reward_fn=reward_fn)
                history["val_episode"].append(ep)
                history["val_mean_twt"].append(ev["mean_twt"])
                if ev["mean_twt"] < best_val:
                    best_val = ev["mean_twt"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                if verbose:
                    print(
                        f"[DirectHGNN Ep {ep:03d}/{num_episodes}] train_TWT={objs['twt']:7.2f} | "
                        f"val_TWT={ev['mean_twt']:7.2f} +/- {ev['std_twt']:5.2f} | HCER={ev['mean_hcer']*100:.2f}% | ms/st={ev['ms_per_step']:.2f}",
                        flush=True,
                    )

        if best_sd is not None:
            self.net.load_state_dict(best_sd)
        return {"history": history, "best_val_twt": best_val}

    def evaluate(
        self,
        instances: Sequence[DFJSPCDInstance],
        reward_fn: RewardFn = handcrafted_dense_reward,
    ) -> Dict[str, object]:
        self.net.eval()
        twts, cmaxs, setups, hcers, mss = [], [], [], [], []
        for inst in instances:
            _, objs, hcer, ms = self._run_episode(inst, reward_fn, deterministic=True)
            twts.append(objs["twt"])
            cmaxs.append(objs["makespan"])
            setups.append(objs["total_setup_time"])
            hcers.append(hcer)
            mss.append(ms)
        return {
            "mean_twt": float(np.mean(twts)),
            "std_twt": float(np.std(twts)),
            "twts": twts,
            "mean_cmax": float(np.mean(cmaxs)),
            "mean_setup": float(np.mean(setups)),
            "mean_hcer": float(np.mean(hcers)),
            "ms_per_step": float(np.mean(mss)),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net.state_dict()}, path)
