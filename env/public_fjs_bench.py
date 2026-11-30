"""Public FJSP benchmark loader & Brandimarte MK01-MK10 dimensional profile dynamic suite.

If official `.fjs` files (e.g. Mk01.fjs .. Mk10.fjs) exist in `data/brandimarte/`,
automatically parses and converts them via `load_fjs_file_as_dynamic`.
Otherwise generates exact MK01-MK10 scale/flexibility/processing-time profile dynamic instances
(clearly tagged `mk_profile_dyn`) so cross-distribution experiments run out-of-the-box.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

from .instance_gen import (
    DFJSPCDInstance,
    JobSpec,
    _generate_breakdowns,
    _generate_sdst_matrix,
    load_fjs_file_as_dynamic,
)

# Canonical Brandimarte MK01-MK10 dimensional & flexibility profiles:
# (name, j_num, m_num, ops_range, flex_range, pt_range)
BRANDIMARTE_PROFILES: Tuple[Tuple[str, int, int, Tuple[int, int], Tuple[int, int], Tuple[int, int]], ...] = (
    ("MK01", 10, 6, (5, 7), (1, 3), (1, 6)),
    ("MK02", 10, 6, (5, 7), (2, 6), (1, 6)),
    ("MK03", 15, 8, (10, 10), (2, 5), (1, 20)),
    ("MK04", 15, 8, (3, 10), (1, 3), (1, 10)),
    ("MK05", 15, 4, (5, 10), (1, 3), (5, 10)),
    ("MK06", 10, 15, (15, 15), (2, 5), (1, 10)),
    ("MK07", 20, 5, (5, 5), (2, 5), (1, 20)),
    ("MK08", 20, 10, (10, 15), (1, 2), (5, 20)),
    ("MK09", 20, 10, (10, 15), (2, 4), (5, 20)),
    ("MK10", 20, 15, (10, 15), (2, 5), (5, 20)),
)


def load_or_generate_public_fjs_dynamic_suite(
    fjs_dir: Optional[str | Path] = None,
    base_seed: int = 5000,
    initial_ratio: float = 0.4,
    num_families: int = 4,
    tightness_alpha: float = 1.25,
) -> Tuple[List[DFJSPCDInstance], str]:
    """Load official .fjs files if present, else build MK01-MK10 profile dynamic DFJSP-CD suite."""
    if fjs_dir is not None:
        p = Path(fjs_dir)
        fjs_files = sorted(p.glob("*.fjs")) if p.is_dir() else []
        if fjs_files:
            insts = [
                load_fjs_file_as_dynamic(
                    fp,
                    initial_ratio=initial_ratio,
                    num_families=num_families,
                    tightness_alpha=tightness_alpha,
                    seed=base_seed + i,
                )
                for i, fp in enumerate(fjs_files)
            ]
            return insts, "official_fjs_dynamic"

    suite: List[DFJSPCDInstance] = []
    for idx, (name, j_num, m_num, ops_rng, flex_rng, pt_rng) in enumerate(BRANDIMARTE_PROFILES):
        rng = np.random.Generator(np.random.PCG64(base_seed + idx))
        init_j = max(2, int(round(j_num * initial_ratio)))
        new_j = j_num - init_j

        # Scale inter-arrival time and SDST proportionally to each MK instance's processing scale
        pt_mid = 0.5 * (pt_rng[0] + pt_rng[1])
        e_ave = max(8.0, pt_mid * 2.5)
        arrivals = [0.0] * init_j
        if new_j > 0:
            dyn_arr = np.cumsum(rng.exponential(scale=e_ave, size=new_j))
            arrivals.extend(round(float(x), 2) for x in dyn_arr)

        sdst_high = max(2, int(round(pt_mid * 0.5)))
        sdst = _generate_sdst_matrix(rng, m_num, num_families, (1, sdst_high))

        jobs: List[JobSpec] = []
        total_mean_work = 0.0
        for i in range(j_num):
            n_ops = int(rng.integers(ops_rng[0], ops_rng[1] + 1))
            fam = int(rng.integers(0, num_families))
            weight = float(rng.choice([1.0, 2.0, 3.0], p=[0.7, 0.2, 0.1]))
            ops_list = []
            mean_job_pt = 0.0
            for _ in range(n_ops):
                k_elig = int(rng.integers(flex_rng[0], min(m_num, flex_rng[1]) + 1))
                elig_m = rng.choice(m_num, size=k_elig, replace=False)
                op_map = {int(m): float(rng.integers(pt_rng[0], pt_rng[1] + 1)) for m in sorted(elig_m)}
                ops_list.append(op_map)
                mean_job_pt += sum(op_map.values()) / len(op_map)
            total_mean_work += mean_job_pt
            due = round(arrivals[i] + tightness_alpha * mean_job_pt, 2)
            jobs.append(
                JobSpec(
                    job_id=i,
                    arrival_time=arrivals[i],
                    due_date=due,
                    weight=weight,
                    family=fam,
                    ops=tuple(ops_list),
                )
            )

        est_horizon = max(
            (max(arrivals) if arrivals else 0.0) + (total_mean_work / max(1, m_num)) * 0.6,
            (total_mean_work / max(1, m_num)) * 1.8,
        )
        mtbf = max(40.0, est_horizon * 0.45)
        mttr_rng = (max(4.0, pt_mid * 0.8), max(8.0, pt_mid * 2.0))
        bds = _generate_breakdowns(rng, m_num, est_horizon, mtbf=mtbf, mttr_range=mttr_rng)

        suite.append(
            DFJSPCDInstance(
                instance_id=f"{name}_dyn",
                m_num=m_num,
                num_families=num_families,
                jobs=jobs,
                sdst=sdst,
                breakdowns=bds,
                metadata={"source": "mk_profile_dyn", "profile": name, "seed": base_seed + idx},
            )
        )

    return suite, "mk_profile_dyn"
