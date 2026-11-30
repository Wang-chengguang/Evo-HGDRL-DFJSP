"""Unit tests for Step 2: HGATEncoder, Batched Collation, Scheduling Env, and Action-Masked PPO."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drl import (
    DFJSPCDSchedulingEnv,
    HGATEncoder,
    HGATPPOAgent,
    PPOConfig,
    collate_hetero_graphs,
)
from env import BASELINE_RULES, DFJSPCDSimulator, HeteroGraphBuilder, generate_synthetic_instance


class TestStep2DRL(unittest.TestCase):
    def test_hgat_size_agnostic_and_batch_equivalence(self):
        """Batched disjoint-union forward must match individual single-graph forwards exactly."""
        torch.manual_seed(0)
        gb = HeteroGraphBuilder()
        graphs = []
        for m_num, ni, na in [(5, 3, 5), (10, 5, 10), (18, 8, 12)]:
            inst = generate_synthetic_instance(m_num=m_num, initial_jobs=ni, new_insert=na, seed=m_num)
            sim = DFJSPCDSimulator(inst)
            snap = sim.reset()
            graphs.append(gb.build(snap))

        enc = HGATEncoder(hidden_dim=32, num_heads=4, num_layers=2)
        enc.eval()

        with torch.no_grad():
            batched_out = enc(collate_hetero_graphs(graphs, device="cpu"))
            single_outs = torch.cat(
                [enc(collate_hetero_graphs([g], device="cpu")) for g in graphs], dim=0
            )

        self.assertEqual(batched_out.shape, (3, 32))
        self.assertTrue(torch.isfinite(batched_out).all())
        torch.testing.assert_close(batched_out, single_outs, atol=1e-5, rtol=1e-5)

    def test_hgat_backward_gradient_flow(self):
        """All encoder parameters should receive finite gradients."""
        inst = generate_synthetic_instance(m_num=6, initial_jobs=4, new_insert=6, seed=11)
        sim = DFJSPCDSimulator(inst)
        g = HeteroGraphBuilder().build(sim.reset())

        enc = HGATEncoder(hidden_dim=32, num_heads=4, num_layers=2)
        out = enc(collate_hetero_graphs([g]))
        loss = out.pow(2).mean()
        loss.backward()

        grad_norms = [p.grad.norm().item() for p in enc.parameters() if p.grad is not None]
        self.assertGreater(len(grad_norms), 0)
        self.assertTrue(all(np.isfinite(gn) for gn in grad_norms))
        self.assertGreater(sum(grad_norms), 0.0)

    def test_ppo_rollout_update_save_load_and_zero_hcer(self):
        """End-to-end smoke test of HGAT-PPO train, update, save/load, and zero-shot cross-scale eval."""
        train_insts = [
            generate_synthetic_instance(m_num=6, initial_jobs=4, new_insert=6, seed=100 + i)
            for i in range(3)
        ]
        large_insts = [
            generate_synthetic_instance(m_num=14, initial_jobs=6, new_insert=10, seed=200 + i)
            for i in range(2)
        ]

        cfg = PPOConfig(
            encoder_type="HGAT",
            hidden_dim=32,
            num_heads=4,
            num_layers=2,
            episodes_per_update=2,
            ppo_epochs=2,
            minibatch_size=32,
            seed=7,
            device="auto",
        )
        agent = HGATPPOAgent(num_actions=len(BASELINE_RULES), cfg=cfg)
        res = agent.train(
            train_instances=train_insts,
            val_instances=train_insts[:2],
            num_episodes=4,
            eval_interval=2,
            verbose=False,
        )
        self.assertGreaterEqual(agent.total_updates, 2)
        self.assertEqual(len(res["history"]["episode"]), 4)

        # Save & reload checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "test_hgat.pt"
            agent.save(ckpt)
            reloaded = HGATPPOAgent.load(ckpt, device=str(agent.device))

        # Zero-shot cross-scale evaluation on m=14 (trained on m=6!)
        eval_out = reloaded.evaluate(large_insts, deterministic=True)
        self.assertEqual(eval_out["mean_hcer"], 0.0)
        self.assertGreater(eval_out["mean_cmax"], 0.0)
        self.assertLess(eval_out["ms_per_step"], 50.0)  # fast online inference

    def test_mlp_ablation_agent(self):
        """MLP-PPO (`w/o HGAT`) ablation runs cleanly through the exact same interface."""
        insts = [generate_synthetic_instance(m_num=6, initial_jobs=4, new_insert=6, seed=300 + i) for i in range(2)]
        cfg = PPOConfig(encoder_type="MLP", hidden_dim=32, episodes_per_update=2, ppo_epochs=2, minibatch_size=32)
        agent = HGATPPOAgent(num_actions=len(BASELINE_RULES), cfg=cfg)
        agent.train(train_instances=insts, num_episodes=2, eval_interval=2, verbose=False)
        eval_out = agent.evaluate(insts, deterministic=True)
        self.assertEqual(eval_out["mean_hcer"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
