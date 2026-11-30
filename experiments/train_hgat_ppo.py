"""Step 2 Experiment: Train HGAT-PPO (and MLP-PPO ablation) on Medium DFJSP-CD
and test Zero-Shot Cross-Scale Generalization on Large DFJSP-CD (m=20).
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


def eval_baselines(instances) -> dict:
    results = {}
    for rname, rfn in BASELINE_RULES.items():
        twts, cmaxs, setups, hcers = [], [], [], []
        for inst in instances:
            sim = DFJSPCDSimulator(inst)
            sim.reset()
            while not sim.done:
                sim.step_rule(rfn)
            rep = sim.verify_schedule()
            objs = sim.get_final_objectives()
            twts.append(objs["twt"])
            cmaxs.append(objs["makespan"])
            setups.append(objs["total_setup_time"])
            hcers.append(rep.hcer)
        results[rname] = {
            "mean_twt": float(np.mean(twts)),
            "std_twt": float(np.std(twts)),
            "mean_cmax": float(np.mean(cmaxs)),
            "mean_setup": float(np.mean(setups)),
            "mean_hcer": float(np.mean(hcers)),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: HGAT-PPO baseline training & cross-scale test")
    parser.add_argument("--episodes", type=int, default=80, help="Training episodes")
    parser.add_argument("--eval-interval", type=int, default=20, help="Validation interval")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="cuda / cpu / auto")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "step2_baseline"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint train / validation / in-scale test / zero-shot large-scale test suites
    train_suite = generate_benchmark_suite("medium", num_instances=12, base_seed=1000, disturbance_level="medium")
    val_suite = generate_benchmark_suite("medium", num_instances=8, base_seed=2000, disturbance_level="medium")
    test_med_suite = generate_benchmark_suite("medium", num_instances=10, base_seed=3000, disturbance_level="medium")
    test_large_suite = generate_benchmark_suite("large", num_instances=6, base_seed=4000, disturbance_level="medium")

    print("=== 1. Evaluating 8 Handcrafted Baseline Rules ===")
    base_med = eval_baselines(test_med_suite)
    base_large = eval_baselines(test_large_suite)

    print("\n=== 2. Training HGAT-PPO on Medium DFJSP-CD (m=10, Ni=10, Na=20) ===")
    hgat_cfg = PPOConfig(
        encoder_type="HGAT",
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        lr=3e-4,
        episodes_per_update=4,
        ppo_epochs=4,
        minibatch_size=64,
        seed=args.seed,
        device=args.device,
    )
    hgat_agent = HGATPPOAgent(num_actions=len(BASELINE_RULES), cfg=hgat_cfg)
    print(f"Using device: {hgat_agent.device}")
    hgat_train_out = hgat_agent.train(
        train_instances=train_suite,
        val_instances=val_suite,
        num_episodes=args.episodes,
        eval_interval=args.eval_interval,
        verbose=True,
    )
    hgat_agent.save(out_dir / "hgat_ppo_baseline.pt")

    print("\n=== 3. Training MLP-PPO (`w/o HGAT` ablation) on same Medium suite ===")
    mlp_cfg = PPOConfig(
        encoder_type="MLP",
        hidden_dim=64,
        lr=3e-4,
        episodes_per_update=4,
        ppo_epochs=4,
        minibatch_size=64,
        seed=args.seed,
        device=args.device,
    )
    mlp_agent = HGATPPOAgent(num_actions=len(BASELINE_RULES), cfg=mlp_cfg)
    mlp_train_out = mlp_agent.train(
        train_instances=train_suite,
        val_instances=val_suite,
        num_episodes=args.episodes,
        eval_interval=args.eval_interval,
        verbose=True,
    )
    mlp_agent.save(out_dir / "mlp_ppo_baseline.pt")

    print("\n=== 4. Held-Out Medium Test (m=10) & Zero-Shot Large Test (m=20, Ni=15, Na=50) ===")
    hgat_med = hgat_agent.evaluate(test_med_suite, deterministic=True)
    mlp_med = mlp_agent.evaluate(test_med_suite, deterministic=True)
    hgat_large = hgat_agent.evaluate(test_large_suite, deterministic=True)
    mlp_large = mlp_agent.evaluate(test_large_suite, deterministic=True)

    def print_table(title: str, base_res: dict, hgat_res: dict, mlp_res: dict) -> None:
        print(f"\n--- {title} ---")
        hdr = f"{'Method':<16} | {'Mean TWT':>10} | {'Std TWT':>9} | {'Mean Cmax':>10} | {'Mean Setup':>10} | {'HCER':>7} | {'ms/step':>8}"
        print(hdr)
        print("-" * len(hdr))
        for k, v in base_res.items():
            print(
                f"{k:<16} | {v['mean_twt']:>10.2f} | {v['std_twt']:>9.2f} | "
                f"{v['mean_cmax']:>10.2f} | {v['mean_setup']:>10.2f} | {v['mean_hcer']*100:>6.2f}% | {'N/A':>8}"
            )
        print(
            f"{'MLP-PPO':<16} | {mlp_res['mean_twt']:>10.2f} | {mlp_res['std_twt']:>9.2f} | "
            f"{mlp_res['mean_cmax']:>10.2f} | {mlp_res['mean_setup']:>10.2f} | {mlp_res['mean_hcer']*100:>6.2f}% | {mlp_res['ms_per_step']:>7.3f}"
        )
        print(
            f"{'HGAT-PPO':<16} | {hgat_res['mean_twt']:>10.2f} | {hgat_res['std_twt']:>9.2f} | "
            f"{hgat_res['mean_cmax']:>10.2f} | {hgat_res['mean_setup']:>10.2f} | {hgat_res['mean_hcer']*100:>6.2f}% | {hgat_res['ms_per_step']:>7.3f}"
        )

    print_table("Held-Out Medium DFJSP-CD (10 instances, m=10)", base_med, hgat_med, mlp_med)
    print_table("Zero-Shot Large DFJSP-CD (6 instances, m=20, untrained scale!)", base_large, hgat_large, mlp_large)

    print("\n--- HGAT-PPO Rule Selection Distribution (Medium Test) ---")
    for rname, frac in hgat_med["rule_distribution"].items():
        print(f"  {rname:<14}: {frac*100:5.1f}%")

    summary = {
        "device": str(hgat_agent.device),
        "episodes": args.episodes,
        "medium_test": {
            "baselines": base_med,
            "mlp_ppo": {k: v for k, v in mlp_med.items() if k != "twts"},
            "hgat_ppo": {k: v for k, v in hgat_med.items() if k != "twts"},
        },
        "large_zero_shot_test": {
            "baselines": base_large,
            "mlp_ppo": {k: v for k, v in mlp_large.items() if k != "twts"},
            "hgat_ppo": {k: v for k, v in hgat_large.items() if k != "twts"},
        },
        "hgat_train_history": hgat_train_out["history"],
        "mlp_train_history": mlp_train_out["history"],
    }
    (out_dir / "step2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved checkpoints and results to: {out_dir}")


if __name__ == "__main__":
    main()
