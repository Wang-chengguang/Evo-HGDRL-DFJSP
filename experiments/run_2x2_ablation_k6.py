"""Controlled 2x2 Ablation Study with Fixed Action Cardinality (K = 6 rules).

Fixes encoder (Residual-HGAT), action cardinality (K = 6), training budget (140 episodes),
online domain-randomized sampler, seeds {42, 102, 202}, and disjoint 65-instance test suites,
crossing:
  - Rule Library: Handcrafted-6 (the exact 6 classic rules in Table 4:
      SPT_TOTAL, WEDD_ECT, WMDD_SPT, ATCS, BD_RECOVERY, MIN_SDST)
      vs. Evolved-6 (Rule-Evo output)
  - Reward Function: Handcrafted dense baseline reward vs. Evolved reward (Reward-Evo output)

Cells (Evolved-6, Handcrafted-Reward) and (Evolved-6, Evolved-Reward) reuse the exact cached
results from `--base-benchmark-dir` (same K=6, same protocol).
This script trains the two missing K=6 cells:
  - `Hand6 + BaseRew` (Handcrafted-6, Handcrafted-Reward)
  - `Hand6 + EvoRew`  (Handcrafted-6, Evolved-Reward)
across seeds {42, 102, 202} in parallel subprocesses and compiles a full 2x2 statistical summary.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
from scipy import stats
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drl import HGATPPOAgent, PPOConfig, handcrafted_dense_reward
from env import BASELINE_RULES
from experiments.run_benchmark import (
    aggregate_seed_evals,
    build_val_and_test_suites,
    make_domain_randomized_sampler,
)
from llm_evo import load_reward_module, load_rules_module


HANDCRAFTED_6_KEYS = [
    "SPT_TOTAL",
    "WEDD_ECT",
    "WMDD_SPT",
    "ATCS",
    "BD_RECOVERY",
    "MIN_SDST",
]


def get_handcrafted_6_rules():
    return [(k, BASELINE_RULES[k]) for k in HANDCRAFTED_6_KEYS]


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("+", "plus").replace("-", "_")


def run_worker(args) -> None:
    torch.set_num_threads(max(1, int(args.worker_threads)))
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cell = args.worker_cell
    s_idx = int(args.worker_seed_idx)
    sd = int(args.seeds[s_idx])
    cache_path = cache_dir / f"{_slug(cell)}_s{sd}.json"

    hand6 = get_handcrafted_6_rules()
    evo_reward = load_reward_module(args.reward_file)
    r_fn = handcrafted_dense_reward if cell == "Hand6+BaseRew" else evo_reward

    val_suite, test_suites, _ = build_val_and_test_suites("full")
    sampler = make_domain_randomized_sampler(seed_offset=s_idx)

    cfg = PPOConfig(
        encoder_type="HGAT",
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        lr=6e-4,
        lr_min=1e-4,
        gamma=0.999,
        gae_lambda=0.97,
        entropy_coef_start=0.015,
        entropy_coef_end=0.0005,
        episodes_per_update=4,
        ppo_epochs=4,
        minibatch_size=64,
        normalize_rewards=True,
        seed=sd,
        device="auto",
    )
    t0 = time.perf_counter()
    model = HGATPPOAgent(num_actions=len(hand6), cfg=cfg)
    out = model.train(
        train_instances=[],
        val_instances=val_suite,
        rule_portfolio=hand6,
        reward_fn=r_fn,
        num_episodes=args.train_episodes,
        eval_interval=20,
        instance_sampler=sampler,
        verbose=False,
    )
    model.save(out_dir / "checkpoints" / f"{_slug(cell)}_s{sd}.pt")

    suite_evals = {}
    for sk, (_slabel, insts) in test_suites.items():
        ev = model.evaluate(insts, rule_portfolio=hand6, reward_fn=r_fn, deterministic=True)
        suite_evals[sk] = {
            "mean_twt": float(ev["mean_twt"]),
            "std_twt": float(ev["std_twt"]),
            "twts": [float(x) for x in ev["twts"]],
            "mean_cmax": float(ev["mean_cmax"]),
            "mean_setup": float(ev["mean_setup"]),
            "mean_hcer": float(ev["mean_hcer"]),
            "ms_per_step": float(ev["ms_per_step"]),
        }

    elapsed = time.perf_counter() - t0
    payload = {
        "cell": cell,
        "num_actions": len(hand6),
        "rule_names": HANDCRAFTED_6_KEYS,
        "seed": sd,
        "seed_idx": s_idx,
        "best_val_twt": float(out["best_val_twt"]),
        "suite_evals": suite_evals,
        "elapsed_sec": float(elapsed),
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[2x2 DONE] {cell:<16} seed={sd:<3} | best_val={out['best_val_twt']:6.2f} | "
        f"small={suite_evals['small_heavy']['mean_twt']:6.2f} | "
        f"med={suite_evals['medium_heldout']['mean_twt']:6.2f} | "
        f"large={suite_evals['large_zeroshot']['mean_twt']:6.2f} | "
        f"pub={suite_evals['public_fjs_dyn']['mean_twt']:7.2f} | {elapsed/60.0:.1f}m",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202])
    parser.add_argument("--train-episodes", type=int, default=140)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--worker-threads", type=int, default=2)
    parser.add_argument("--worker-cell", type=str, default=None)
    parser.add_argument("--worker-seed-idx", type=int, default=0)
    parser.add_argument(
        "--reward-file",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "evolution" / "evolved_reward.py"),
    )
    parser.add_argument(
        "--base-benchmark-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "benchmark"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "ablation_2x2_k6"),
    )
    args = parser.parse_args()

    if args.worker_cell is not None:
        run_worker(args)
        return

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cells_to_train = ["Hand6+BaseRew", "Hand6+EvoRew"]
    pending: List[Tuple[str, int, int]] = []
    for cell in cells_to_train:
        for s_idx, sd in enumerate(args.seeds):
            cp = cache_dir / f"{_slug(cell)}_s{sd}.json"
            if not cp.is_file():
                pending.append((cell, s_idx, sd))

    print(f"=== Controlled 2x2 Ablation (K=6) | Pending: {len(pending)}/6 tasks ===", flush=True)
    env_vars = os.environ.copy()
    env_vars["OMP_NUM_THREADS"] = str(args.worker_threads)
    env_vars["MKL_NUM_THREADS"] = str(args.worker_threads)

    active: List[Tuple[subprocess.Popen, str, int]] = []
    queue = list(pending)
    while queue or active:
        while queue and len(active) < max(1, args.workers):
            cell, s_idx, sd = queue.pop(0)
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--seeds", *[str(x) for x in args.seeds],
                "--train-episodes", str(args.train_episodes),
                "--worker-threads", str(args.worker_threads),
                "--worker-cell", cell,
                "--worker-seed-idx", str(s_idx),
                "--reward-file", args.reward_file,
                "--out-dir", str(out_dir),
            ]
            proc = subprocess.Popen(cmd, env=env_vars)
            active.append((proc, cell, sd))
            print(f"[LAUNCH] {cell} seed={sd}", flush=True)
        time.sleep(2.0)
        still = []
        for proc, cell, sd in active:
            rc = proc.poll()
            if rc is None:
                still.append((proc, cell, sd))
            elif rc != 0:
                raise RuntimeError(f"Worker failed (exit={rc}) for {cell} seed={sd}")
        active = still

    # Aggregate all 4 cells of the 2x2 matrix (all with K=6, HGAT, 140 eps, 3 seeds)
    base_raw = json.loads((Path(args.base_benchmark_dir) / "benchmark_raw.json").read_text(encoding="utf-8"))
    suite_keys = ["small_heavy", "medium_heldout", "large_zeroshot", "public_fjs_dyn"]

    results: Dict[str, Dict[str, dict]] = {}
    for cell in cells_to_train:
        seed_payloads = [
            json.loads((cache_dir / f"{_slug(cell)}_s{sd}.json").read_text(encoding="utf-8"))
            for sd in args.seeds
        ]
        results[cell] = {
            sk: aggregate_seed_evals([p["suite_evals"][sk] for p in seed_payloads])
            for sk in suite_keys
        }

    # Pull existing K=6 cells from base benchmark results
    results["Evo6+BaseRew"] = {
        sk: base_raw["suites"][sk]["methods"]["w/o Reward-Evo"] for sk in suite_keys
    }
    results["Evo6+EvoRew"] = {
        sk: base_raw["suites"][sk]["methods"]["Evo-HGDRL"] for sk in suite_keys
    }

    # Build pooled 65-instance vectors & pairwise Wilcoxon tests vs Evo6+EvoRew and Hand6+BaseRew
    pooled: Dict[str, List[float]] = {}
    for cell, sdict in results.items():
        vec = []
        for sk in suite_keys:
            vec.extend(sdict[sk]["twts"])
        pooled[cell] = vec

    summary_rows = {}
    target = np.asarray(pooled["Evo6+EvoRew"], dtype=np.float64)
    base00 = np.asarray(pooled["Hand6+BaseRew"], dtype=np.float64)
    for cell in ["Hand6+BaseRew", "Hand6+EvoRew", "Evo6+BaseRew", "Evo6+EvoRew"]:
        arr = np.asarray(pooled[cell], dtype=np.float64)
        row = {
            "small_heavy": results[cell]["small_heavy"]["mean_twt"],
            "medium_heldout": results[cell]["medium_heldout"]["mean_twt"],
            "large_zeroshot": results[cell]["large_zeroshot"]["mean_twt"],
            "public_fjs_dyn": results[cell]["public_fjs_dyn"]["mean_twt"],
            "pooled_mean_twt": float(np.mean(arr)),
            "med_setup": results[cell]["medium_heldout"]["mean_setup"],
            "med_ms": results[cell]["medium_heldout"]["ms_per_step"],
            "max_hcer": float(max(results[cell][sk]["mean_hcer"] for sk in suite_keys)),
            "red_vs_hand6_baserew_pct": float((np.mean(base00) - np.mean(arr)) / np.mean(base00) * 100.0),
        }
        if cell != "Evo6+EvoRew":
            wres = stats.wilcoxon(target, arr, alternative="two-sided", zero_method="wilcox")
            wins = int(np.sum(target < arr - 1e-9))
            ties = int(np.sum(np.abs(arr - target) <= 1e-9))
            losses = int(np.sum(target > arr + 1e-9))
            row["evo_red_vs_cell_pct"] = float((np.mean(arr) - np.mean(target)) / np.mean(arr) * 100.0)
            row["wilcoxon_p_vs_evo"] = float(wres.pvalue)
            row["wtl_evo_vs_cell"] = f"{wins}/{ties}/{losses}"
        summary_rows[cell] = row

    # Interaction effect: (Hand6+Base - Evo6+Evo) - [(Hand6+Base - Hand6+Evo) + (Hand6+Base - Evo6+Base)]
    m00 = summary_rows["Hand6+BaseRew"]["pooled_mean_twt"]
    m01 = summary_rows["Hand6+EvoRew"]["pooled_mean_twt"]
    m10 = summary_rows["Evo6+BaseRew"]["pooled_mean_twt"]
    m11 = summary_rows["Evo6+EvoRew"]["pooled_mean_twt"]
    decomposition = {
        "gain_reward_only_twt": float(m00 - m01),
        "gain_rule_only_twt": float(m00 - m10),
        "gain_both_twt": float(m00 - m11),
        "interaction_twt": float((m00 - m11) - ((m00 - m01) + (m00 - m10))),
        "gain_reward_only_pct": float((m00 - m01) / m00 * 100.0),
        "gain_rule_only_pct": float((m00 - m10) / m00 * 100.0),
        "gain_both_pct": float((m00 - m11) / m00 * 100.0),
    }

    final_out = {
        "handcrafted_6_rules": HANDCRAFTED_6_KEYS,
        "seeds": args.seeds,
        "train_episodes": args.train_episodes,
        "summary": summary_rows,
        "decomposition": decomposition,
        "pooled_twts": pooled,
    }
    (out_dir / "ablation_2x2_summary.json").write_text(
        json.dumps(final_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== 2x2 Controlled Ablation Summary (K = 6, 65 Instances, 3-Seed Mean) ===", flush=True)
    for cell, r in summary_rows.items():
        print(
            f"  {cell:<15} | Small={r['small_heavy']:6.2f} | Med={r['medium_heldout']:6.2f} | "
            f"Large={r['large_zeroshot']:5.2f} | Pub={r['public_fjs_dyn']:7.2f} | "
            f"Pooled={r['pooled_mean_twt']:6.2f} | p_vs_Evo={r.get('wilcoxon_p_vs_evo', float('nan')):.3e}",
            flush=True,
        )
    print("Decomposition:", json.dumps(decomposition, indent=2), flush=True)


if __name__ == "__main__":
    main()
