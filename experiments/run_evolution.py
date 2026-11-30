"""Offline Sequential Dual-Loop LLM Evolution (Rule-Evo -> Reward-Evo)
followed by Zero-LLM Online Residual-HGAT-PPO Training & Cross-Scale Evaluation.

Usage:
    # Live evolution using credentials in `.env` (see `.env.example`):
    python -u experiments/run_evolution.py

    # Override model or endpoint via CLI:
    python -u experiments/run_evolution.py --model <your-model-id> --out-dir outputs/evolution

    # Zero-cost dry run with MockLLMClient:
    python -u experiments/run_evolution.py --mock --rule-gens 1 --reward-gens 1 --proxy-episodes 8 --train-episodes 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drl import HGATPPOAgent, PPOConfig
from env import BASELINE_RULES, DFJSPCDSimulator, generate_benchmark_suite
from llm_evo import (
    LLMClient,
    MockLLMClient,
    RewardEvolver,
    RewardEvolverConfig,
    RuleEvolver,
    RuleEvolverConfig,
    load_reward_module,
    load_rules_module,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Offline Dual-Loop LLM Co-Evolution + HGAT-PPO")
    parser.add_argument("--mock", action="store_true", help="Use MockLLMClient for zero-cost dry run")
    parser.add_argument("--model", type=str, default=None, help="Override LLM_MODEL_ID")
    parser.add_argument("--base-url", type=str, default=None, help="Override LLM_BASE_URL")
    parser.add_argument("--api-key", type=str, default=None, help="Override LLM_API_KEY")
    parser.add_argument("--portfolio-size", type=int, default=6)
    parser.add_argument("--rule-gens", type=int, default=3)
    parser.add_argument("--rule-cands", type=int, default=4)
    parser.add_argument("--reward-gens", type=int, default=2)
    parser.add_argument("--reward-cands", type=int, default=3)
    parser.add_argument("--proxy-episodes", type=int, default=20)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--no-diversity", action="store_true", help="Ablation: disable portfolio diversity")
    parser.add_argument("--resume-rules", type=str, default=None, help="Reuse an existing evolved_rules.py")
    parser.add_argument("--skip-final-train", action="store_true", help="Stop after exporting evolved_rules.py and evolved_reward.py")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "evolution"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = (
        MockLLMClient()
        if args.mock
        else LLMClient(api_key=args.api_key, base_url=args.base_url, model_id=args.model)
    )
    print(f"=== Evo-HGDRL Offline Co-Evolution | Model: {llm.model_id} ===", flush=True)

    # Disjoint multi-scale evolution validation suite (Small-Heavy + Medium + Large-Lite)
    # Ensures LLM-evolved rules and rewards generalize cleanly across scales and disturbances!
    evo_val_suite = (
        generate_benchmark_suite("small", num_instances=2, base_seed=1400, disturbance_level="heavy")
        + generate_benchmark_suite("medium", num_instances=3, base_seed=1500, disturbance_level="medium")
        + generate_benchmark_suite("medium", num_instances=2, base_seed=1600, disturbance_level="heavy")
        + generate_benchmark_suite("large", num_instances=1, base_seed=1700, disturbance_level="medium")
    )
    train_suite = generate_benchmark_suite("medium", num_instances=12, base_seed=1000, disturbance_level="medium")
    val_suite = generate_benchmark_suite("medium", num_instances=8, base_seed=2000, disturbance_level="medium")
    test_med_suite = generate_benchmark_suite("medium", num_instances=10, base_seed=3000, disturbance_level="medium")
    test_large_suite = generate_benchmark_suite("large", num_instances=6, base_seed=4000, disturbance_level="medium")

    # ------------------------------------------------------------------
    # Inner Loop A: Portfolio-Complementary Rule Evolution
    # ------------------------------------------------------------------
    if args.resume_rules:
        rules_file = Path(args.resume_rules)
        evolved_rule_list = load_rules_module(rules_file)
        print(f"\n=== Phase 1: Reusing {len(evolved_rule_list)} evolved rules from {rules_file} ===", flush=True)
        # Re-evaluate portfolio on evo_val_suite to identify best single rule name cleanly
        best_single_name, best_single_twt = evolved_rule_list[0][0], float("inf")
        for rname, rfn in evolved_rule_list:
            twts = []
            for inst in evo_val_suite:
                sim = DFJSPCDSimulator(inst)
                sim.reset()
                while not sim.done:
                    sim.step_rule(rfn)
                twts.append(sim.get_final_objectives()["twt"])
            mt = float(np.mean(twts))
            if mt < best_single_twt:
                best_single_twt, best_single_name = mt, rname
        portfolio = None
    else:
        print("\n=== Phase 1 (Inner Loop A): LLM Portfolio-Complementary Rule Evolution ===", flush=True)
        rule_cfg = RuleEvolverConfig(
            portfolio_size=args.portfolio_size,
            generations=args.rule_gens,
            candidates_per_gen=args.rule_cands,
            ablation_no_diversity=args.no_diversity,
        )
        rule_evolver = RuleEvolver(llm=llm, cfg=rule_cfg)
        portfolio, rules_file = rule_evolver.evolve(evo_val_suite, out_dir=out_dir, verbose=True)
        evolved_rule_list = load_rules_module(rules_file)
        best_single_name = min(portfolio, key=lambda r: r.mean_twt).name
        print(f"Exported {len(evolved_rule_list)} verified rules (HCER=0%) to: {rules_file}", flush=True)

    # ------------------------------------------------------------------
    # Inner Loop B: Trajectory-Reflection Reward Code Evolution
    # ------------------------------------------------------------------
    print("\n=== Phase 2 (Inner Loop B): LLM Trajectory-Reflection Reward Evolution ===", flush=True)
    rew_cfg = RewardEvolverConfig(
        generations=args.reward_gens,
        candidates_per_gen=args.reward_cands,
        proxy_episodes=args.proxy_episodes,
        proxy_eval_interval=max(4, args.proxy_episodes // 2),
        seed=args.seed,
    )
    reward_evolver = RewardEvolver(llm=llm, cfg=rew_cfg)
    best_rew_eval, reward_file = reward_evolver.evolve(
        train_instances=train_suite[:8],
        val_instances=evo_val_suite[:6],
        rule_portfolio=evolved_rule_list,
        out_dir=out_dir,
        verbose=True,
    )
    evolved_reward_fn = load_reward_module(reward_file)
    print(f"Exported best evolved reward ({best_rew_eval.name}) to: {reward_file}", flush=True)

    # Save complete offline LLM usage ledger before online training
    usage_file = out_dir / "llm_usage_log.json"
    llm.save_usage_log(usage_file)
    usage = llm.usage_summary()
    print(
        f"\n[Offline LLM Usage] calls={usage['successful_calls']}/{usage['total_calls']} | "
        f"total_tokens={usage['total_tokens']} | total_api_time={usage['total_latency_sec']}s",
        flush=True,
    )
    if args.skip_final_train:
        print("Skipping Phase 3 final training (--skip-final-train set).", flush=True)
        return

    # ------------------------------------------------------------------
    # Phase 3: Full Zero-LLM Online HGAT-PPO Training & Cross-Scale Test
    # ------------------------------------------------------------------
    print(f"\n=== Phase 3: Training Evo-HGDRL (HGAT-PPO + Evolved Rules + Evolved Reward, {args.train_episodes} eps) ===", flush=True)
    ppo_cfg = PPOConfig(
        encoder_type="HGAT",
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        lr=3e-4,
        episodes_per_update=4,
        ppo_epochs=4,
        minibatch_size=64,
        seed=args.seed,
        device="auto",
    )
    agent = HGATPPOAgent(num_actions=len(evolved_rule_list), cfg=ppo_cfg)
    train_out = agent.train(
        train_instances=train_suite,
        val_instances=val_suite,
        rule_portfolio=evolved_rule_list,
        reward_fn=evolved_reward_fn,
        num_episodes=args.train_episodes,
        eval_interval=args.eval_interval,
        verbose=True,
    )
    agent.save(out_dir / "evo_hgdrl_agent.pt")

    print("\n=== Phase 4: Held-Out Medium (m=10) & Zero-Shot Large (m=20) Evaluation (ZERO online LLM calls) ===", flush=True)
    med_res = agent.evaluate(
        test_med_suite, rule_portfolio=evolved_rule_list, reward_fn=evolved_reward_fn, deterministic=True
    )
    large_res = agent.evaluate(
        test_large_suite, rule_portfolio=evolved_rule_list, reward_fn=evolved_reward_fn, deterministic=True
    )

    # Also evaluate single best evolved rule (EoH-Best equivalent) on both test suites
    single_fn = dict(evolved_rule_list)[best_single_name]
    def eval_single(insts):
        twts, setups, hcers = [], [], []
        for inst in insts:
            sim = DFJSPCDSimulator(inst)
            sim.reset()
            while not sim.done:
                sim.step_rule(single_fn)
            rep = sim.verify_schedule()
            o = sim.get_final_objectives()
            twts.append(o["twt"]); setups.append(o["total_setup_time"]); hcers.append(rep.hcer)
        return {"mean_twt": float(np.mean(twts)), "std_twt": float(np.std(twts)), "mean_setup": float(np.mean(setups)), "mean_hcer": float(np.mean(hcers))}

    best_single_med = eval_single(test_med_suite)
    best_single_large = eval_single(test_large_suite)

    print(
        f"Medium Test (m=10): Best-Evolved-Rule ({best_single_name}) TWT={best_single_med['mean_twt']:.2f} | "
        f"Evo-HGDRL TWT={med_res['mean_twt']:.2f} +/- {med_res['std_twt']:.2f} | "
        f"Setup={med_res['mean_setup']:.1f} | HCER={med_res['mean_hcer']*100:.2f}% | ms/step={med_res['ms_per_step']:.2f}",
        flush=True,
    )
    print(
        f"Zero-Shot Large (m=20): Best-Evolved-Rule ({best_single_name}) TWT={best_single_large['mean_twt']:.2f} | "
        f"Evo-HGDRL TWT={large_res['mean_twt']:.2f} +/- {large_res['std_twt']:.2f} | "
        f"Setup={large_res['mean_setup']:.1f} | HCER={large_res['mean_hcer']*100:.2f}% | ms/step={large_res['ms_per_step']:.2f}",
        flush=True,
    )
    print("\n--- Evo-HGDRL Rule Selection by Shop Phase (Medium Test) ---", flush=True)
    for ph, dist in med_res["phase_rule_distribution"].items():
        top = sorted(dist.items(), key=lambda kv: -kv[1])[:3]
        print(f"  [{ph:<16}] " + ", ".join(f"{k}:{v*100:.1f}%" for k, v in top if v > 0), flush=True)

    summary = {
        "llm_usage": usage,
        "best_single_evolved_rule": best_single_name,
        "best_single_evolved_med": best_single_med,
        "best_single_evolved_large": best_single_large,
        "evo_hgdrl_medium_test": {k: v for k, v in med_res.items() if k != "twts"},
        "evo_hgdrl_large_zero_shot": {k: v for k, v in large_res.items() if k != "twts"},
        "train_history": train_out["history"],
    }
    (out_dir / "step3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nAll Step 3 artifacts saved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
