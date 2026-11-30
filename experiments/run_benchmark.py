"""Multi-Seed Cross-Scale Benchmark Runner (Parallel & Crash-Resumable).

Features:
  1. Residual-HGAT-PPO, gamma=0.999 episodic MDP, Per-Episode GAE normalization
  2. Matched-Workload Online Domain-Randomized Multi-Scale Training Sampler
  3. 11-instance Multi-Scale Validation Suite + 4 Disjoint Test Suites (incl. Brandimarte Mk01-Mk10.fjs)
  4. Multi-Seed Independent Training (`--seeds 42 102 202`) executed in parallel worker subprocesses
     with per-(model, seed) disk caching (`out_dir/cache/*.json`) for crash recovery.
  5. Baselines: classic rules, EoH-Best, RH-GA, Double-DQN, DirectHGNN-PPO, and ablation variants.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drl import HGATPPOAgent, PPOConfig, handcrafted_dense_reward
from drl.direct_hgnn_ppo import DirectHGNNConfig, DirectHGNNPPOAgent
from drl.dqn_baseline import DQNConfig, DoubleDQNAgent
from drl.rh_ga_baseline import RHGAConfig, RollingHorizonGAScheduler
from env import (
    BASELINE_RULES,
    DFJSPCDSimulator,
    generate_benchmark_suite,
    generate_synthetic_instance,
    get_baseline_rule_list,
)
from env.instance_gen import DFJSPCDInstance
from env.public_fjs_bench import load_or_generate_public_fjs_dynamic_suite
from llm_evo import load_reward_module, load_rules_module


ALL_DRL_MODELS = [
    "DQN (Handcrafted)",
    "DirectHGNN-PPO",
    "w/o HGAT (MLP-PPO)",
    "w/o Rule-Evo",
    "w/o Reward-Evo",
    "w/o Diversity",
    "Evo-HGDRL",
]


def _slug(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
    )


def make_domain_randomized_sampler(seed_offset: int):
    """Return a matched-workload online domain-randomized multi-scale DFJSP-CD sampler.
    Couples job count & arrival rate to machine count so every episode sits in the active
    tardiness/congestion regime (no empty TWT=0 episodes). Strictly uses seeds >= 100000.
    """

    def _sample(ep_idx: int) -> DFJSPCDInstance:
        seed = 100000 + seed_offset * 10000 + ep_idx
        rng = np.random.Generator(np.random.PCG64(seed))
        m_num = int(rng.choice([6, 8, 10, 12, 14]))
        ni = max(5, int(round(m_num * rng.uniform(0.85, 1.15))))
        na = max(10, int(round(m_num * rng.uniform(1.75, 2.35))))
        e_ave = float(np.clip(rng.uniform(280.0, 460.0) / m_num, 22.0, 52.0))
        alpha = float(rng.uniform(1.02, 1.24))
        sdst_hi = int(rng.choice([6, 8, 10]))
        mtbf = float(rng.uniform(110.0, 210.0))
        return generate_synthetic_instance(
            m_num=m_num,
            initial_jobs=ni,
            new_insert=na,
            e_ave=e_ave,
            ops_range=(5, 8) if m_num >= 8 else (4, 6),
            proc_time_range=(5, 20),
            num_families=4,
            sdst_range=(2, sdst_hi),
            tightness_alpha=alpha,
            enable_breakdowns=True,
            mtbf=mtbf,
            mttr_range=(15.0, 35.0),
            seed=seed,
            instance_id=f"dr_s{seed_offset}_e{ep_idx}",
        )

    return _sample


def build_val_and_test_suites(mode: str):
    n_small, n_med, n_large = (20, 20, 15) if mode in ("full", "paper") else (10, 12, 8)
    val_suite = (
        generate_benchmark_suite("small", num_instances=4, base_seed=2100, disturbance_level="heavy")
        + generate_benchmark_suite("medium", num_instances=5, base_seed=2200, disturbance_level="medium")
        + generate_benchmark_suite("large", num_instances=2, base_seed=2300, disturbance_level="medium")
    )
    test_suites: Dict[str, Tuple[str, List[DFJSPCDInstance]]] = {
        "small_heavy": (
            f"Small-Heavy Zero-Shot (m=6, n={n_small})",
            generate_benchmark_suite("small", num_instances=n_small, base_seed=6000, disturbance_level="heavy"),
        ),
        "medium_heldout": (
            f"Medium Held-Out (m=10, n={n_med})",
            generate_benchmark_suite("medium", num_instances=n_med, base_seed=3000, disturbance_level="medium"),
        ),
        "large_zeroshot": (
            f"Large Zero-Shot (m=20, n={n_large})",
            generate_benchmark_suite("large", num_instances=n_large, base_seed=4000, disturbance_level="medium"),
        ),
    }
    pub_suite, pub_tag = load_or_generate_public_fjs_dynamic_suite(
        fjs_dir=PROJECT_ROOT / "data" / "brandimarte", base_seed=5000
    )
    test_suites["public_fjs_dyn"] = (f"Brandimarte Dynamic Mk01-Mk10 ({pub_tag}, n={len(pub_suite)})", pub_suite)
    return val_suite, test_suites, pub_tag


def eval_single_rule(rule_fn, instances: Sequence[DFJSPCDInstance]) -> Dict[str, object]:
    twts, cmaxs, setups, hcers = [], [], [], []
    t0 = time.perf_counter()
    total_steps = 0
    for inst in instances:
        sim = DFJSPCDSimulator(inst)
        sim.reset()
        while not sim.done:
            sim.step_rule(rule_fn)
            total_steps += 1
        rep = sim.verify_schedule()
        o = sim.get_final_objectives()
        twts.append(o["twt"])
        cmaxs.append(o["makespan"])
        setups.append(o["total_setup_time"])
        hcers.append(rep.hcer)
    return {
        "mean_twt": float(np.mean(twts)),
        "std_twt": float(np.std(twts)),
        "twts": twts,
        "mean_cmax": float(np.mean(cmaxs)),
        "mean_setup": float(np.mean(setups)),
        "mean_hcer": float(np.mean(hcers)),
        "ms_per_step": float((time.perf_counter() - t0) * 1000.0 / max(1, total_steps)),
    }


def aggregate_seed_evals(seed_evals: List[Dict[str, object]]) -> Dict[str, object]:
    twt_mat = np.array([ev["twts"] for ev in seed_evals], dtype=np.float64)
    mean_per_inst = np.mean(twt_mat, axis=0).tolist()
    seed_means = [float(np.mean(ev["twts"])) for ev in seed_evals]
    return {
        "mean_twt": float(np.mean(mean_per_inst)),
        "std_twt": float(np.std(mean_per_inst)),
        "seed_std_twt": float(np.std(seed_means)),
        "twts": mean_per_inst,
        "mean_cmax": float(np.mean([ev["mean_cmax"] for ev in seed_evals])),
        "mean_setup": float(np.mean([ev["mean_setup"] for ev in seed_evals])),
        "mean_hcer": float(np.mean([ev["mean_hcer"] for ev in seed_evals])),
        "ms_per_step": float(np.mean([ev["ms_per_step"] for ev in seed_evals])),
    }


def aggregate_train_curves(seed_hists: List[dict]) -> dict:
    val_eps = seed_hists[0].get("val_episode", [])
    mat = np.array([h["val_mean_twt"] for h in seed_hists], dtype=np.float64)
    return {
        "val_episode": val_eps,
        "val_mean_twt": np.mean(mat, axis=0).tolist(),
        "val_std_twt": np.std(mat, axis=0).tolist(),
    }


def run_single_worker(args) -> None:
    """Train & evaluate one (model, seed) pair and persist to out_dir/cache/<slug>_s<seed>.json."""
    torch.set_num_threads(max(1, int(args.worker_threads)))
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_label = args.worker_model
    s_idx = int(args.worker_seed_idx)
    sd = int(args.seeds[s_idx])
    cache_path = cache_dir / f"{_slug(model_label)}_s{sd}.json"

    evolved_rules = load_rules_module(args.rules_file)
    evolved_reward = load_reward_module(args.reward_file)
    handcrafted_rules = get_baseline_rule_list()
    no_div_rules = evolved_rules[:3]

    val_suite, test_suites, _ = build_val_and_test_suites(args.mode)
    sampler = make_domain_randomized_sampler(seed_offset=s_idx)

    t0 = time.perf_counter()
    if model_label == "DQN (Handcrafted)":
        model = DoubleDQNAgent(num_actions=len(handcrafted_rules), cfg=DQNConfig(seed=sd))
        out = model.train(
            train_instances=[],
            val_instances=val_suite,
            rule_portfolio=handcrafted_rules,
            reward_fn=handcrafted_dense_reward,
            num_episodes=args.train_episodes,
            eval_interval=args.eval_interval,
            instance_sampler=sampler,
            verbose=False,
        )
        r_port, r_fn = handcrafted_rules, handcrafted_dense_reward
    elif model_label == "DirectHGNN-PPO":
        model = DirectHGNNPPOAgent(DirectHGNNConfig(seed=sd, gamma=0.999, gae_lambda=0.97))
        out = model.train(
            train_instances=[],
            val_instances=val_suite,
            reward_fn=evolved_reward,
            num_episodes=args.train_episodes,
            eval_interval=args.eval_interval,
            instance_sampler=sampler,
            verbose=False,
        )
        r_port, r_fn = [], evolved_reward
    else:
        spec_map = {
            "w/o HGAT (MLP-PPO)": ("MLP", evolved_rules, evolved_reward),
            "w/o Rule-Evo": ("HGAT", handcrafted_rules, evolved_reward),
            "w/o Reward-Evo": ("HGAT", evolved_rules, handcrafted_dense_reward),
            "w/o Diversity": ("HGAT", no_div_rules, evolved_reward),
            "Evo-HGDRL": ("HGAT", evolved_rules, evolved_reward),
        }
        enc_type, r_port, r_fn = spec_map[model_label]
        cfg = PPOConfig(
            encoder_type=enc_type,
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
        model = HGATPPOAgent(num_actions=len(r_port), cfg=cfg)
        out = model.train(
            train_instances=[],
            val_instances=val_suite,
            rule_portfolio=r_port,
            reward_fn=r_fn,
            num_episodes=args.train_episodes,
            eval_interval=args.eval_interval,
            instance_sampler=sampler,
            verbose=False,
        )
        model.save(out_dir / "checkpoints" / f"{_slug(model_label)}_s{sd}.pt")

    suite_evals = {}
    phase_dist = {}
    for sk, (_slabel, insts) in test_suites.items():
        if isinstance(model, DoubleDQNAgent):
            ev = model.evaluate(insts, rule_portfolio=r_port, reward_fn=r_fn)
        elif isinstance(model, DirectHGNNPPOAgent):
            ev = model.evaluate(insts, reward_fn=r_fn)
        else:
            ev = model.evaluate(insts, rule_portfolio=r_port, reward_fn=r_fn, deterministic=True)
            if model_label == "Evo-HGDRL" and sk == "medium_heldout":
                phase_dist = ev.get("phase_rule_distribution", {})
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
        "model": model_label,
        "seed": sd,
        "seed_idx": s_idx,
        "best_val_twt": float(out["best_val_twt"]),
        "history": {
            "val_episode": out["history"].get("val_episode", []),
            "val_mean_twt": [float(x) for x in out["history"].get("val_mean_twt", [])],
        },
        "suite_evals": suite_evals,
        "phase_rule_distribution": phase_dist,
        "elapsed_sec": float(elapsed),
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    med_twt = suite_evals["medium_heldout"]["mean_twt"]
    sm_twt = suite_evals["small_heavy"]["mean_twt"]
    print(
        f"[WORKER DONE] {model_label:<20} seed={sd:<3} | best_val={out['best_val_twt']:6.2f} | "
        f"small={sm_twt:6.2f} | med={med_twt:6.2f} | {elapsed/60.0:.1f}m",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Resumable Multi-Seed DFJSP-CD Benchmark")
    parser.add_argument("--mode", choices=["fast", "full"], default="full")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202])
    parser.add_argument("--train-episodes", type=int, default=140)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3, help="Concurrent subprocess workers")
    parser.add_argument("--worker-threads", type=int, default=3, help="PyTorch CPU threads per worker")
    parser.add_argument("--worker-model", type=str, default=None, help="Internal: single-worker model label")
    parser.add_argument("--worker-seed-idx", type=int, default=0, help="Internal: single-worker seed index")
    parser.add_argument(
        "--rules-file",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "evolution" / "evolved_rules.py"),
    )
    parser.add_argument(
        "--reward-file",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "evolution" / "evolved_reward.py"),
    )
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "benchmark"))
    args = parser.parse_args()

    if args.worker_model is not None:
        run_single_worker(args)
        return

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not Path(args.rules_file).is_file() or not Path(args.reward_file).is_file():
        raise FileNotFoundError(
            f"Missing evolved artifacts ({args.rules_file} or {args.reward_file}). "
            "Run `python experiments/run_evolution.py` first to generate them."
        )

    evolved_rules = load_rules_module(args.rules_file)
    eoh_best_name, eoh_best_fn = evolved_rules[0]
    val_suite, test_suites, pub_tag = build_val_and_test_suites(args.mode)

    print(
        f"=== Benchmark v2.1 (AC-HGAT + gamma=0.999 + Parallel Resumable) | mode={args.mode} | "
        f"seeds={args.seeds} | train_eps={args.train_episodes} | workers={args.workers} ===",
        flush=True,
    )
    print(f"Loaded {len(evolved_rules)} quality-gated evolved rules (EoH-Best: {eoh_best_name}).", flush=True)

    # Build full task queue of (model, seed_idx, seed)
    pending: List[Tuple[str, int, int]] = []
    cached_count = 0
    for m_lbl in ALL_DRL_MODELS:
        for s_idx, sd in enumerate(args.seeds):
            cp = cache_dir / f"{_slug(m_lbl)}_s{sd}.json"
            if cp.is_file():
                cached_count += 1
            else:
                pending.append((m_lbl, s_idx, sd))

    total_tasks = len(ALL_DRL_MODELS) * len(args.seeds)
    print(f"Resumable cache status: {cached_count}/{total_tasks} done, {len(pending)} to run.", flush=True)

    # Execute pending (model, seed) tasks with up to `args.workers` concurrent subprocesses
    active: List[Tuple[subprocess.Popen, str, int]] = []
    env_vars = os.environ.copy()
    env_vars["OMP_NUM_THREADS"] = str(args.worker_threads)
    env_vars["MKL_NUM_THREADS"] = str(args.worker_threads)

    queue = list(pending)
    done_now = cached_count
    while queue or active:
        while queue and len(active) < max(1, args.workers):
            m_lbl, s_idx, sd = queue.pop(0)
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--mode", args.mode,
                "--seeds", *[str(x) for x in args.seeds],
                "--train-episodes", str(args.train_episodes),
                "--eval-interval", str(args.eval_interval),
                "--worker-threads", str(args.worker_threads),
                "--worker-model", m_lbl,
                "--worker-seed-idx", str(s_idx),
                "--rules-file", args.rules_file,
                "--reward-file", args.reward_file,
                "--out-dir", str(out_dir),
            ]
            proc = subprocess.Popen(cmd, env=env_vars)
            active.append((proc, m_lbl, sd))
            print(f"[LAUNCH] {m_lbl} seed={sd} (active={len(active)}, remaining={len(queue)})", flush=True)

        time.sleep(2.0)
        still_active = []
        for proc, m_lbl, sd in active:
            rc = proc.poll()
            if rc is None:
                still_active.append((proc, m_lbl, sd))
            elif rc != 0:
                raise RuntimeError(f"Worker failed (exit={rc}) for {m_lbl} seed={sd}")
            else:
                done_now += 1
                print(f"[PROGRESS] {done_now}/{total_tasks} (model, seed) tasks complete.", flush=True)
        active = still_active

    # Load all cached (model, seed) results & aggregate across seeds
    train_curves: Dict[str, dict] = {}
    drl_suite_evals: Dict[str, Dict[str, dict]] = {sk: {} for sk in test_suites}
    evo_phase_dist = {}
    evo_med_ms, evo_large_ms = 5.0, 5.5

    for m_lbl in ALL_DRL_MODELS:
        seed_payloads = [
            json.loads((cache_dir / f"{_slug(m_lbl)}_s{sd}.json").read_text(encoding="utf-8"))
            for sd in args.seeds
        ]
        train_curves[m_lbl] = aggregate_train_curves([p["history"] for p in seed_payloads])
        for sk in test_suites:
            agg = aggregate_seed_evals([p["suite_evals"][sk] for p in seed_payloads])
            drl_suite_evals[sk][m_lbl] = agg
        if m_lbl == "Evo-HGDRL":
            evo_phase_dist = seed_payloads[0].get("phase_rule_distribution", {})
            evo_med_ms = drl_suite_evals["medium_heldout"][m_lbl]["ms_per_step"]
            evo_large_ms = drl_suite_evals["large_zeroshot"][m_lbl]["ms_per_step"]

    # Evaluate Classic Rules + EoH-Best + RH-GA across all 4 suites
    print("\n=== Evaluating Classic Rules, EoH-Best & RH-GA Across All 4 Suites ===", flush=True)
    classic_rule_keys = ["SPT_TOTAL", "WEDD_ECT", "WMDD_SPT", "ATCS", "BD_RECOVERY", "MIN_SDST"]
    rh_ga = RollingHorizonGAScheduler(RHGAConfig(time_budget_ms=40.0, seed=42))

    suites_results: Dict[str, dict] = {}
    for sk, (slabel, insts) in test_suites.items():
        print(f"\n--- Suite: {slabel} ---", flush=True)
        m_res: Dict[str, dict] = {}
        for rk in classic_rule_keys:
            m_res[rk] = eval_single_rule(BASELINE_RULES[rk], insts)
        m_res["EoH-Best"] = eval_single_rule(eoh_best_fn, insts)
        m_res["RH-GA (Metaheuristic)"] = rh_ga.evaluate(insts)
        for m_lbl in ALL_DRL_MODELS:
            m_res[m_lbl] = drl_suite_evals[sk][m_lbl]

        for mname, mv in m_res.items():
            print(
                f"  {mname:<22} | TWT={mv['mean_twt']:7.2f} +/- {mv['std_twt']:6.2f} | "
                f"Setup={mv['mean_setup']:6.1f} | HCER={mv['mean_hcer']*100:.2f}% | ms/st={mv['ms_per_step']:.2f}",
                flush=True,
            )
        suites_results[sk] = {"label": slabel, "methods": m_res}

    raw_payload = {
        "mode": args.mode,
        "train_episodes": args.train_episodes,
        "seeds": args.seeds,
        "eoh_best_rule": eoh_best_name,
        "public_suite_source": pub_tag,
        "suites": suites_results,
        "train_curves": train_curves,
        "evo_phase_distribution": evo_phase_dist,
        "online_latency_ms": {
            "evo_hgdrl_medium": evo_med_ms,
            "evo_hgdrl_large": evo_large_ms,
        },
    }
    raw_json_path = out_dir / "benchmark_raw.json"
    raw_json_path.write_text(json.dumps(raw_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBenchmark complete! Raw results saved to: {raw_json_path}", flush=True)


if __name__ == "__main__":
    main()
