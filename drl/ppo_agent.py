"""Action-Masked Proximal Policy Optimization (HGAT-PPO / MLP-PPO) for DFJSP-CD.

Features:
  - Shared HGATEncoder (or MLPEncoder for `w/o HGAT` ablation) with Actor-Critic heads
  - Action masking for zero hard-constraint violations
  - GAE-lambda advantage estimation with normalization
  - Clipped PPO policy + value objectives, entropy annealing, gradient clipping
  - Mini-batch disjoint-union heterogeneous graph collation for fast GPU/CPU updates
  - Checkpoint save/load and comprehensive deterministic evaluation (including ms/step latency)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from env.baseline_rules import RuleFn
from env.graph_builder import HeteroGraphData
from env.instance_gen import DFJSPCDInstance
from .hgat_encoder import BatchedHeteroGraph, HGATEncoder, MLPEncoder, collate_hetero_graphs
from .reward_baseline import RewardFn, handcrafted_dense_reward
from .scheduling_env import DFJSPCDSchedulingEnv


@dataclass
class PPOConfig:
    encoder_type: str = "HGAT"  # "HGAT" or "MLP"
    hidden_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    lr: float = 5e-4
    lr_min: float = 1e-4
    gamma: float = 0.999
    gae_lambda: float = 0.97
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef_start: float = 0.025
    entropy_coef_end: float = 0.002
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 64
    episodes_per_update: int = 4
    normalize_rewards: bool = True
    seed: int = 42
    device: str = "auto"


class RunningRewardScaler:
    """Standard PPO running std reward scaler (zero bias, stabilizes arbitrary LLM reward scales)."""

    def __init__(self, gamma: float = 0.99, eps: float = 1e-8) -> None:
        self.gamma = gamma
        self.eps = eps
        self.ret = 0.0
        self.count = 1e-4
        self.mean = 0.0
        self.var = 1.0

    def scale(self, reward: float, done: bool) -> float:
        self.ret = self.ret * self.gamma + reward
        self.count += 1.0
        delta = self.ret - self.mean
        self.mean += delta / self.count
        self.var += delta * (self.ret - self.mean)
        std = float(np.sqrt(max(self.var / self.count, self.eps)))
        scaled = float(np.clip(reward / max(std, 1.0), -10.0, 10.0))
        if done:
            self.ret = 0.0
        return scaled


class ActorCriticNet(nn.Module):
    """Shared encoder (Residual-HGAT or MLP) + masked categorical Actor + scalar Critic."""

    def __init__(self, num_actions: int, cfg: PPOConfig) -> None:
        super().__init__()
        self.use_hgat = cfg.encoder_type.upper() == "HGAT"
        self.num_actions = num_actions
        if self.use_hgat:
            self.encoder = HGATEncoder(
                hidden_dim=cfg.hidden_dim,
                num_heads=cfg.num_heads,
                num_layers=cfg.num_layers,
            )
        elif cfg.encoder_type.upper() == "MLP":
            self.encoder = MLPEncoder(hidden_dim=cfg.hidden_dim)
        else:
            raise ValueError(f"Unsupported encoder_type: {cfg.encoder_type}")

        d = cfg.hidden_dim
        self.actor = nn.Sequential(
            nn.Linear(d, d),
            nn.ELU(),
            nn.Linear(d, num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(d, d),
            nn.ELU(),
            nn.Linear(d, 1),
        )
        # Orthogonal initialization for stable PPO training
        for head in (self.actor, self.critic):
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(
        self, batch: BatchedHeteroGraph, action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.encoder(batch)  # (B, d)
        logits = self.actor(emb)   # (B, K)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        value = self.critic(emb).squeeze(-1)  # (B,)
        return logits, value


class RolloutBuffer:
    """Stores episode transitions with variable-size HeteroGraphData states."""

    def __init__(self) -> None:
        self.graphs: List[HeteroGraphData] = []
        self.masks: List[np.ndarray] = []
        self.actions: List[int] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.values: List[float] = []

    def add(
        self,
        graph: HeteroGraphData,
        mask: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        self.graphs.append(graph)
        self.masks.append(mask)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def __len__(self) -> int:
        return len(self.actions)

    def clear(self) -> None:
        self.graphs.clear()
        self.masks.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()

    def compute_gae(self, gamma: float, gae_lambda: float) -> Tuple[np.ndarray, np.ndarray]:
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_non_terminal = 0.0 if self.dones[t] else 1.0
            next_value = 0.0 if (t == n - 1 or self.dones[t]) else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        returns = advantages + np.asarray(self.values, dtype=np.float32)
        return advantages, returns


class HGATPPOAgent:
    """End-to-end trainer & zero-LLM online evaluator for HGAT-PPO (and MLP-PPO)."""

    def __init__(self, num_actions: int, cfg: Optional[PPOConfig] = None) -> None:
        self.cfg = cfg or PPOConfig()
        self.num_actions = num_actions

        if self.cfg.device == "auto":
            # Single-graph (B=1) rollout inference is ~3x faster on CPU (avoids PCIe/micro-kernel overhead)
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(self.cfg.device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.net = ActorCriticNet(num_actions=num_actions, cfg=self.cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.buffer = RolloutBuffer()
        self.total_updates = 0

    @torch.no_grad()
    def select_action(
        self,
        graph: HeteroGraphData,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """Run a single forward pass on the causal heterogeneous graph."""
        batch = collate_hetero_graphs([graph], device=self.device)
        mask_t = torch.from_numpy(action_mask).unsqueeze(0).to(self.device)
        logits, value = self.net(batch, mask_t)
        dist = Categorical(logits=logits)
        if deterministic:
            action = int(torch.argmax(logits, dim=-1).item())
            log_prob = float(dist.log_prob(torch.tensor([action], device=self.device)).item())
        else:
            act_t = dist.sample()
            action = int(act_t.item())
            log_prob = float(dist.log_prob(act_t).item())
        return action, log_prob, float(value.item())

    def update(self, entropy_coef: Optional[float] = None) -> Dict[str, float]:
        """Perform clipped PPO update over collected rollout buffer."""
        if len(self.buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        ent_coef = self.cfg.entropy_coef_start if entropy_coef is None else entropy_coef
        advantages, returns = self.buffer.compute_gae(self.cfg.gamma, self.cfg.gae_lambda)
        # Per-episode advantage normalization: prevents large-TWT multi-scale episodes from drowning small ones
        ep_start = 0
        for t in range(len(self.buffer.dones)):
            if self.buffer.dones[t] or t == len(self.buffer.dones) - 1:
                seg = advantages[ep_start : t + 1]
                if len(seg) >= 2:
                    advantages[ep_start : t + 1] = (seg - float(seg.mean())) / (float(seg.std()) + 1e-8)
                ep_start = t + 1
        # Final light standardization across batch
        advantages = (advantages - float(advantages.mean())) / (float(advantages.std()) + 1e-8)

        n = len(self.buffer)
        actions_all = torch.tensor(self.buffer.actions, dtype=torch.long, device=self.device)
        old_logp_all = torch.tensor(self.buffer.log_probs, dtype=torch.float32, device=self.device)
        adv_all = torch.from_numpy(advantages).to(self.device)
        ret_all = torch.from_numpy(returns).to(self.device)
        masks_all = torch.from_numpy(np.stack(self.buffer.masks, axis=0)).to(self.device)

        pol_losses, val_losses, entropies = [], [], []
        self.net.train()

        for _ in range(self.cfg.ppo_epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, self.cfg.minibatch_size):
                idx = perm[start : start + self.cfg.minibatch_size]
                mb_graphs = [self.buffer.graphs[i] for i in idx]
                batch = collate_hetero_graphs(mb_graphs, device=self.device)
                idx_t = torch.from_numpy(idx).long().to(self.device)

                logits, values = self.net(batch, masks_all[idx_t])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(actions_all[idx_t])
                entropy = dist.entropy().mean()

                ratio = torch.exp((new_logp - old_logp_all[idx_t]).clamp(-20.0, 20.0))
                surr1 = ratio * adv_all[idx_t]
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_all[idx_t]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((values - ret_all[idx_t]) ** 2).mean()

                loss = policy_loss + self.cfg.value_coef * value_loss - ent_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                pol_losses.append(float(policy_loss.item()))
                val_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))

        self.buffer.clear()
        self.total_updates += 1
        return {
            "policy_loss": float(np.mean(pol_losses)),
            "value_loss": float(np.mean(val_losses)),
            "entropy": float(np.mean(entropies)),
        }

    def train(
        self,
        train_instances: Sequence[DFJSPCDInstance],
        val_instances: Optional[Sequence[DFJSPCDInstance]] = None,
        rule_portfolio: Optional[Sequence[Tuple[str, RuleFn]]] = None,
        reward_fn: RewardFn = handcrafted_dense_reward,
        num_episodes: int = 80,
        eval_interval: int = 20,
        breakdown_policy: str = "requeue_repeat",
        instance_sampler=None,
        verbose: bool = True,
    ) -> Dict[str, object]:
        """Train PPO over training instances (or online domain-randomized sampler) with deterministic validation."""
        env = DFJSPCDSchedulingEnv(
            instances=train_instances,
            rule_portfolio=rule_portfolio,
            reward_fn=reward_fn,
            breakdown_policy=breakdown_policy,
            instance_sampler=instance_sampler,
        )
        history: Dict[str, list] = {
            "episode": [],
            "train_twt": [],
            "train_reward": [],
            "val_episode": [],
            "val_mean_twt": [],
            "val_mean_setup": [],
            "entropy": [],
        }

        best_val_twt = float("inf")
        best_state_dict = None
        last_update_stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        reward_scaler = RunningRewardScaler(gamma=self.cfg.gamma) if self.cfg.normalize_rewards else None

        for ep in range(1, num_episodes + 1):
            # Cosine LR decay from cfg.lr -> cfg.lr_min
            frac = (ep - 1) / max(1, num_episodes)
            cur_lr = self.cfg.lr_min + 0.5 * (self.cfg.lr - self.cfg.lr_min) * (1.0 + np.cos(np.pi * frac))
            for pg in self.optimizer.param_groups:
                pg["lr"] = float(cur_lr)

            self.net.eval()
            graph, mask = env.reset()
            done = bool(env.sim.done) if env.sim is not None else False
            ep_reward = 0.0
            final_info = {}

            while not done:
                action, log_prob, val = self.select_action(graph, mask, deterministic=False)
                next_graph, next_mask, reward, done, info = env.step(action)
                train_r = reward_scaler.scale(reward, done) if reward_scaler is not None else reward
                self.buffer.add(graph, mask, action, log_prob, train_r, done, val)
                graph, mask = next_graph, next_mask
                ep_reward += reward
                if done:
                    final_info = info

            ep_twt = float(final_info["final_objs"]["twt"])
            history["episode"].append(ep)
            history["train_twt"].append(ep_twt)
            history["train_reward"].append(float(ep_reward))

            if ep % self.cfg.episodes_per_update == 0 or ep == num_episodes:
                frac = ep / max(1, num_episodes)
                ent_coef = self.cfg.entropy_coef_start * (1.0 - frac) + self.cfg.entropy_coef_end * frac
                last_update_stats = self.update(entropy_coef=ent_coef)
                history["entropy"].append(last_update_stats["entropy"])

            if val_instances and (ep % eval_interval == 0 or ep == num_episodes):
                val_res = self.evaluate(
                    val_instances,
                    rule_portfolio=rule_portfolio,
                    reward_fn=reward_fn,
                    breakdown_policy=breakdown_policy,
                    deterministic=True,
                )
                val_twt = float(val_res["mean_twt"])
                history["val_episode"].append(ep)
                history["val_mean_twt"].append(val_twt)
                history["val_mean_setup"].append(float(val_res["mean_setup"]))

                if val_twt < best_val_twt:
                    best_val_twt = val_twt
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

                if verbose:
                    print(
                        f"[Ep {ep:03d}/{num_episodes}] train_TWT={ep_twt:7.2f} | "
                        f"val_TWT={val_twt:7.2f} +/- {val_res['std_twt']:5.2f} | "
                        f"val_Setup={val_res['mean_setup']:6.1f} | "
                        f"HCER={val_res['mean_hcer']*100:.2f}% | "
                        f"ent={last_update_stats['entropy']:.3f} | "
                        f"ms/step={val_res['ms_per_step']:.2f}",
                        flush=True,
                    )

        # Restore best validation weights if available
        if best_state_dict is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state_dict.items()})

        return {
            "history": history,
            "best_val_twt": best_val_twt,
        }

    def evaluate(
        self,
        instances: Sequence[DFJSPCDInstance],
        rule_portfolio: Optional[Sequence[Tuple[str, RuleFn]]] = None,
        reward_fn: RewardFn = handcrafted_dense_reward,
        breakdown_policy: str = "requeue_repeat",
        deterministic: bool = True,
    ) -> Dict[str, object]:
        """Deterministic evaluation across instances with latency, HCER, and rule-usage diagnostics."""
        env = DFJSPCDSchedulingEnv(
            instances=instances,
            rule_portfolio=rule_portfolio,
            reward_fn=reward_fn,
            breakdown_policy=breakdown_policy,
        )
        self.net.eval()

        twts, cmaxs, setups, hcers, ep_rewards = [], [], [], [], []
        total_steps = 0
        total_infer_sec = 0.0
        total_rule_counts = np.zeros(env.num_actions, dtype=np.int64)
        phase_rule_counts = {
            "normal": np.zeros(env.num_actions, dtype=np.int64),
            "high_tardiness": np.zeros(env.num_actions, dtype=np.int64),
            "breakdown_active": np.zeros(env.num_actions, dtype=np.int64),
        }

        for inst in instances:
            graph, mask = env.reset(instance=inst)
            done = False
            ep_r = 0.0
            final_info = {}
            while not done:
                t0 = time.perf_counter()
                action, _, _ = self.select_action(graph, mask, deterministic=deterministic)
                total_infer_sec += time.perf_counter() - t0
                total_steps += 1

                graph, mask, r, done, info = env.step(action)
                ep_r += r
                if done:
                    final_info = info

            objs = final_info["final_objs"]
            twts.append(objs["twt"])
            cmaxs.append(objs["makespan"])
            setups.append(objs["total_setup_time"])
            hcers.append(final_info["hcer"])
            ep_rewards.append(ep_r)
            total_rule_counts += final_info["rule_counts"]
            for ph, arr in final_info["phase_rule_counts"].items():
                phase_rule_counts[ph] += arr

        rule_dist = {
            name: float(cnt / max(1, total_rule_counts.sum()))
            for name, cnt in zip(env.rule_names, total_rule_counts)
        }
        phase_dist = {
            ph: {
                name: float(cnt / max(1, arr.sum()))
                for name, cnt in zip(env.rule_names, arr)
            }
            for ph, arr in phase_rule_counts.items()
        }

        return {
            "mean_twt": float(np.mean(twts)),
            "std_twt": float(np.std(twts)),
            "twts": twts,
            "mean_cmax": float(np.mean(cmaxs)),
            "mean_setup": float(np.mean(setups)),
            "mean_hcer": float(np.mean(hcers)),
            "mean_reward": float(np.mean(ep_rewards)),
            "ms_per_step": float(total_infer_sec * 1000.0 / max(1, total_steps)),
            "rule_distribution": rule_dist,
            "phase_rule_distribution": phase_dist,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "num_actions": self.num_actions,
                "cfg": asdict(self.cfg),
                "state_dict": self.net.state_dict(),
                "total_updates": self.total_updates,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "HGATPPOAgent":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = PPOConfig(**ckpt["cfg"])
        cfg.device = device
        agent = cls(num_actions=int(ckpt["num_actions"]), cfg=cfg)
        agent.net.load_state_dict(ckpt["state_dict"])
        agent.total_updates = int(ckpt.get("total_updates", 0))
        return agent
