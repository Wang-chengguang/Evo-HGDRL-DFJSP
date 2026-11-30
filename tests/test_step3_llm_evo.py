"""Offline zero-cost unit tests for Step 3: AST Sandbox, RuleEvolver, RewardEvolver, and Export/Reload."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import generate_synthetic_instance
from llm_evo import (
    MockLLMClient,
    RewardEvolver,
    RewardEvolverConfig,
    RuleEvolver,
    RuleEvolverConfig,
    check_code_safety,
    load_reward_module,
    load_rules_module,
    verify_rule_code,
)


class TestStep3LLMEvo(unittest.TestCase):
    def test_ast_sandbox_blocks_unsafe_code(self):
        unsafe_snippets = [
            "import os\ndef evolved_rule(snapshot): return (0, 0)",
            "def evolved_rule(snapshot): eval('1+1'); return snapshot.feasible_pairs[0]",
            "def evolved_rule(snapshot):\n    while True: pass\n    return snapshot.feasible_pairs[0]",
            "def evolved_rule(snapshot): return snapshot.__class__.__bases__",
        ]
        for code in unsafe_snippets:
            ok, _msg = check_code_safety(code, required_fn_name="evolved_rule")
            self.assertFalse(ok, f"Unsafe code should have been rejected: {code}")

        safe_code = "import math\nimport numpy as np\ndef evolved_rule(snapshot):\n    _ = math.exp(-1.0) + float(np.clip(0.5, 0, 1))\n    return snapshot.feasible_pairs[0]\n"
        ok, msg = check_code_safety(safe_code, required_fn_name="evolved_rule")
        self.assertTrue(ok, f"Safe code failed: {msg}")
        inst = generate_synthetic_instance(m_num=5, initial_jobs=3, new_insert=4, seed=78)
        res = verify_rule_code(safe_code, "safe_with_import", [inst])
        self.assertTrue(res.passed, f"Safe code with math/numpy import failed runtime: {res.error_msg}")

    def test_rule_verifier_rejects_infeasible_pair(self):
        inst = generate_synthetic_instance(m_num=5, initial_jobs=3, new_insert=4, seed=77)
        bad_rule = "def evolved_rule(snapshot):\n    return (999, 999)\n"
        res = verify_rule_code(bad_rule, "bad", [inst])
        self.assertFalse(res.passed)

    def test_mock_dual_loop_evolution_and_export_reload(self):
        val_insts = [generate_synthetic_instance(m_num=6, initial_jobs=4, new_insert=6, seed=10 + i) for i in range(2)]
        train_insts = [generate_synthetic_instance(m_num=6, initial_jobs=4, new_insert=6, seed=20 + i) for i in range(2)]
        mock_llm = MockLLMClient()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # 1. Rule-Evo
            r_ev = RuleEvolver(
                llm=mock_llm,
                cfg=RuleEvolverConfig(portfolio_size=5, generations=1, candidates_per_gen=3),
            )
            portfolio, rules_file = r_ev.evolve(val_insts, out_dir=out_dir, verbose=False)
            self.assertEqual(len(portfolio), 5)
            self.assertTrue(all(r.mean_hcer == 0.0 for r in portfolio))
            reloaded_rules = load_rules_module(rules_file)
            self.assertEqual(len(reloaded_rules), 5)

            # 2. Reward-Evo
            rew_ev = RewardEvolver(
                llm=mock_llm,
                cfg=RewardEvolverConfig(generations=1, candidates_per_gen=2, proxy_episodes=4, proxy_eval_interval=2),
            )
            best_rew, rew_file = rew_ev.evolve(
                train_instances=train_insts,
                val_instances=val_insts,
                rule_portfolio=reloaded_rules,
                out_dir=out_dir,
                verbose=False,
            )
            self.assertTrue(best_rew.passed)
            self.assertEqual(best_rew.val_hcer, 0.0)
            reloaded_rew = load_reward_module(rew_file)
            self.assertTrue(callable(reloaded_rew))

            # 3. Usage ledger
            log_file = out_dir / "usage.json"
            mock_llm.save_usage_log(log_file)
            self.assertTrue(log_file.is_file())
            self.assertGreater(mock_llm.usage_summary()["successful_calls"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
