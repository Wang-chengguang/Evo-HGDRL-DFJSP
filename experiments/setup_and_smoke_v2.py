"""Download official Brandimarte Mk01-Mk10.fjs and smoke-test v2 baselines & reward sanity checks."""

from __future__ import annotations

from pathlib import Path
import sys
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import generate_synthetic_instance, get_baseline_rule_list
from env.public_fjs_bench import load_or_generate_public_fjs_dynamic_suite
from drl.direct_hgnn_ppo import DirectHGNNConfig, DirectHGNNPPOAgent
from drl.rh_ga_baseline import RHGAConfig, RollingHorizonGAScheduler
from llm_evo.reward_evolver import collect_sample_transitions
from llm_evo.sandbox_verifier import verify_reward_code


def main() -> None:
    # 1. Fetch official Brandimarte Mk01..Mk10.fjs
    out = PROJECT_ROOT / "data" / "brandimarte"
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.glob("*.fjs"))
    if len(existing) < 10:
        # Direct raw.githubusercontent.com URLs (no GitHub API rate limit)
        candidates = [
            ("https://raw.githubusercontent.com/SchedulingLab/fjsp-instances/main/brandimarte", "Mk"),
            ("https://raw.githubusercontent.com/SchedulingLab/fjsp-instances/main/Brandimarte", "Mk"),
            ("https://raw.githubusercontent.com/SchedulingLab/fjsp-instances/main/Brandimarte_Data/Text", "Mk"),
            ("https://raw.githubusercontent.com/SchedulingLab/fjsp-instances/main/instances/brandimarte", "Mk"),
            ("https://raw.githubusercontent.com/guillaumebour/flexible-job-shop/master/instances/Brandimarte", "Mk"),
            ("https://raw.githubusercontent.com/guillaumebour/flexible-job-shop/master/data/Brandimarte", "Mk"),
            ("https://raw.githubusercontent.com/aslongaslihappy/NSGA-II-FJSP/main/Brandimarte_Data/Text", "Mk"),
            ("https://raw.githubusercontent.com/aslongaslihappy/NSGA-II-FJSP/main/data/Brandimarte", "Mk"),
            ("https://raw.githubusercontent.com/aslongaslihappy/MILP-FJSP-Gurobi/main/Brandimarte_Data/Text", "Mk"),
            ("https://raw.githubusercontent.com/aslongaslihappy/MILP-FJSP-Gurobi/main/data", "Mk"),
        ]
        found = None
        for base, pref in candidates:
            for p_try in (pref, pref.lower(), pref.upper()):
                try:
                    rr = requests.get(f"{base}/{p_try}01.fjs", timeout=10)
                    if rr.status_code == 200 and rr.text.strip().startswith("10"):
                        found = (base, p_try)
                        break
                except Exception:
                    pass
            if found:
                break
        if found:
            base, p_try = found
            print(f"Found official Brandimarte mirror: {base}/{p_try}01..10.fjs", flush=True)
            for i in range(1, 11):
                fname = f"{p_try}{i:02d}.fjs"
                txt = requests.get(f"{base}/{fname}", timeout=15).text.strip()
                (out / f"Mk{i:02d}.fjs").write_text(txt + "\n", encoding="utf-8")
                print(f"  Saved Mk{i:02d}.fjs -> header: {txt.splitlines()[0]}", flush=True)
        else:
            print("No direct raw mirror hit; will try downloading SchedulingLab repo zip or fallback to MK profile.", flush=True)
            try:
                import io, zipfile
                zr = requests.get("https://github.com/SchedulingLab/fjsp-instances/archive/refs/heads/main.zip", timeout=30)
                if zr.status_code == 200:
                    zf = zipfile.ZipFile(io.BytesIO(zr.content))
                    mk_members = [m for m in zf.namelist() if Path(m).name.lower().startswith("mk") and m.lower().endswith(".fjs")]
                    for m in sorted(mk_members):
                        nm = Path(m).name
                        if any(f"{i:02d}" in nm for i in range(1, 11)):
                            txt = zf.read(m).decode("utf-8", errors="ignore").strip()
                            if txt:
                                target = f"Mk{nm[2:4]}.fjs"
                                (out / target).write_text(txt + "\n", encoding="utf-8")
                                print(f"  Extracted {target} from zip -> header: {txt.splitlines()[0]}", flush=True)
            except Exception as e:
                print(f"Zip fallback skipped: {e}", flush=True)

    suite, tag = load_or_generate_public_fjs_dynamic_suite(out, base_seed=5000)
    print(f"Public FJS suite loaded: tag={tag}, count={len(suite)}, ids={[x.instance_id for x in suite]}", flush=True)

    # 2. Smoke test RH-GA & DirectHGNN-PPO
    insts = [generate_synthetic_instance(m_num=6, initial_jobs=4, new_insert=6, seed=900 + i) for i in range(2)]
    rh = RollingHorizonGAScheduler(RHGAConfig(time_budget_ms=25.0))
    rh_res = rh.evaluate(insts)
    print(
        f"RH-GA smoke OK: TWT={rh_res['mean_twt']:.2f}, HCER={rh_res['mean_hcer']*100:.2f}%, ms/st={rh_res['ms_per_step']:.2f}",
        flush=True,
    )

    dh = DirectHGNNPPOAgent(DirectHGNNConfig(hidden_dim=32, episodes_per_update=2, ppo_epochs=2))
    dh.train(insts, insts[:1], num_episodes=2, eval_interval=2, verbose=False)
    dh_res = dh.evaluate(insts)
    print(
        f"DirectHGNN-PPO smoke OK: TWT={dh_res['mean_twt']:.2f}, HCER={dh_res['mean_hcer']*100:.2f}%, ms/st={dh_res['ms_per_step']:.2f}",
        flush=True,
    )

    # 3. Verify Reward Sanity Checker catches degenerate constant terminal reward
    trans = collect_sample_transitions(insts[0], get_baseline_rule_list())
    bad_rew = (
        "def evolved_reward(prev_metrics, curr_metrics, step_info, done, final_objs=None):\n"
        "    if done and final_objs is not None:\n"
        "        return -final_objs['twt'] / max(1.0, abs(-curr_metrics.estimated_twt_visible))\n"
        "    return 0.0\n"
    )
    vr = verify_reward_code(bad_rew, "degenerate", trans)
    assert not vr.passed, "Degenerate reward should have been rejected!"
    print(f"Reward sanity check OK (caught degenerate reward): {vr.error_msg}", flush=True)


if __name__ == "__main__":
    main()
