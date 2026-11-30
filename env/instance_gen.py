"""Instance generator and public FJS benchmark converter for DFJSP-CD.

Supports:
1. Reproducible synthetic DFJSP-CD instances with:
   - Initial jobs (A_i = 0) + Poisson dynamic job arrivals (cumulative exponential inter-arrival times)
   - Job priority weights w_i (regular / important / rush orders)
   - Process families & Sequence-Dependent Setup Times (SDST) matrices
   - Non-overlapping stochastic Machine Breakdown (MB) events with MTBF/MTTR
2. Standard .fjs (Brandimarte MK01-MK10 / Hurink) parser extended with dynamic arrivals, SDST, and MB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class JobSpec:
    """Immutable specification of a single job."""

    job_id: int
    arrival_time: float
    due_date: float
    weight: float
    family: int
    ops: Tuple[Dict[int, float], ...]  # tuple of {machine_id: proc_time}

    @property
    def num_ops(self) -> int:
        return len(self.ops)

    def mean_op_proc_time(self, op_idx: int) -> float:
        times = self.ops[op_idx].values()
        return float(sum(times) / len(times))

    def total_mean_proc_time(self) -> float:
        return float(sum(self.mean_op_proc_time(j) for j in range(self.num_ops)))


@dataclass(frozen=True)
class BreakdownEvent:
    """Immutable specification of a machine breakdown window."""

    event_id: int
    machine_id: int
    start_time: float
    duration: float

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration


@dataclass
class DFJSPCDInstance:
    """Complete problem instance for DFJSP with Compound Disturbances (DFJSP-CD)."""

    instance_id: str
    m_num: int
    num_families: int
    jobs: List[JobSpec]
    sdst: np.ndarray  # shape: (m_num, num_families, num_families), sdst[:, f, f] == 0.0
    breakdowns: List[BreakdownEvent] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def j_num(self) -> int:
        return len(self.jobs)

    @property
    def total_ops(self) -> int:
        return sum(job.num_ops for job in self.jobs)

    def get_setup_time(self, machine_id: int, prev_family: Optional[int], next_family: int) -> float:
        """Return SDST on machine_id when switching from prev_family to next_family."""
        if prev_family is None or prev_family == next_family:
            return 0.0
        return float(self.sdst[machine_id, prev_family, next_family])


def _generate_sdst_matrix(
    rng: np.random.Generator,
    m_num: int,
    num_families: int,
    sdst_range: Tuple[int, int],
) -> np.ndarray:
    """Generate machine-specific SDST matrix with zero diagonal."""
    low, high = sdst_range
    if high <= 0 or num_families <= 1:
        return np.zeros((m_num, max(1, num_families), max(1, num_families)), dtype=np.float64)

    sdst = rng.integers(low, high + 1, size=(m_num, num_families, num_families)).astype(np.float64)
    for f in range(num_families):
        sdst[:, f, f] = 0.0
    return sdst


def _generate_breakdowns(
    rng: np.random.Generator,
    m_num: int,
    horizon: float,
    mtbf: float,
    mttr_range: Tuple[float, float],
    min_gap: float = 10.0,
) -> List[BreakdownEvent]:
    """Generate non-overlapping breakdown windows per machine over [0, horizon]."""
    if mtbf <= 0 or horizon <= 0:
        return []

    events: List[BreakdownEvent] = []
    event_id = 0
    mttr_low, mttr_high = mttr_range

    for m in range(m_num):
        t = float(rng.exponential(mtbf))
        while t < horizon:
            dur = float(rng.uniform(mttr_low, mttr_high))
            dur = round(dur, 2)
            start = round(t, 2)
            if start > 0.0 and start < horizon:
                events.append(
                    BreakdownEvent(
                        event_id=event_id,
                        machine_id=m,
                        start_time=start,
                        duration=dur,
                    )
                )
                event_id += 1
            t = start + dur + min_gap + float(rng.exponential(mtbf))

    events.sort(key=lambda e: (e.start_time, e.machine_id, e.event_id))
    return events


def generate_synthetic_instance(
    m_num: int = 10,
    initial_jobs: int = 10,
    new_insert: int = 20,
    e_ave: float = 50.0,
    ops_range: Tuple[int, int] = (5, 10),
    proc_time_range: Tuple[int, int] = (5, 20),
    num_families: int = 4,
    sdst_range: Tuple[int, int] = (2, 8),
    tightness_alpha: float = 1.2,
    weight_choices: Sequence[float] = (1.0, 2.0, 3.0),
    weight_probs: Sequence[float] = (0.7, 0.2, 0.1),
    enable_breakdowns: bool = True,
    mtbf: float = 180.0,
    mttr_range: Tuple[float, float] = (15.0, 35.0),
    max_breakdown_horizon_factor: float = 2.0,
    seed: int = 42,
    instance_id: Optional[str] = None,
) -> DFJSPCDInstance:
    """Generate a reproducible synthetic DFJSP-CD instance.

    Fixes the non-cumulative arrival bug in the legacy generator by using a true
    Poisson arrival process: A_{init + k} = sum_{r=1..k} Exp(e_ave).
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    j_num = initial_jobs + new_insert

    # 1. Arrival times: initial jobs at t=0, dynamic jobs via Poisson process
    arrivals = [0.0] * initial_jobs
    if new_insert > 0:
        inter_arrivals = rng.exponential(scale=e_ave, size=new_insert)
        dyn_arrivals = np.cumsum(inter_arrivals)
        arrivals.extend(round(float(x), 2) for x in dyn_arrivals)

    # 2. SDST matrix
    sdst = _generate_sdst_matrix(rng, m_num, num_families, sdst_range)

    # 3. Job specifications
    jobs: List[JobSpec] = []
    min_ops, max_ops = ops_range
    pt_low, pt_high = proc_time_range
    probs = np.asarray(weight_probs, dtype=np.float64)
    probs = probs / probs.sum()

    total_mean_work = 0.0
    for i in range(j_num):
        n_ops = int(rng.integers(min_ops, max_ops + 1))
        family = int(rng.integers(0, max(1, num_families)))
        weight = float(rng.choice(weight_choices, p=probs))

        ops_list: List[Dict[int, float]] = []
        mean_job_pt = 0.0
        for _ in range(n_ops):
            # Each op can run on between 1 and m_num machines (at least 2 when m_num >= 2 for flexibility)
            min_flex = 2 if m_num >= 2 else 1
            k_elig = int(rng.integers(min_flex, m_num + 1))
            elig_machines = rng.choice(m_num, size=k_elig, replace=False)
            op_map: Dict[int, float] = {}
            for m_id in sorted(int(x) for x in elig_machines):
                op_map[m_id] = float(rng.integers(pt_low, pt_high + 1))
            ops_list.append(op_map)
            mean_job_pt += sum(op_map.values()) / len(op_map)

        total_mean_work += mean_job_pt
        due_date = round(arrivals[i] + tightness_alpha * mean_job_pt, 2)
        jobs.append(
            JobSpec(
                job_id=i,
                arrival_time=arrivals[i],
                due_date=due_date,
                weight=weight,
                family=family,
                ops=tuple(ops_list),
            )
        )

    # 4. Machine breakdowns over estimated makespan horizon
    est_horizon = max(
        (max(arrivals) if arrivals else 0.0) + (total_mean_work / max(1, m_num)) * 0.6,
        (total_mean_work / max(1, m_num)) * max_breakdown_horizon_factor,
    )
    breakdowns = (
        _generate_breakdowns(rng, m_num, est_horizon, mtbf, mttr_range)
        if enable_breakdowns
        else []
    )

    inst_id = instance_id or f"syn_m{m_num}_ni{initial_jobs}_na{new_insert}_e{int(e_ave)}_s{seed}"
    return DFJSPCDInstance(
        instance_id=inst_id,
        m_num=m_num,
        num_families=num_families,
        jobs=jobs,
        sdst=sdst,
        breakdowns=breakdowns,
        metadata={
            "source": "synthetic",
            "seed": seed,
            "initial_jobs": initial_jobs,
            "new_insert": new_insert,
            "e_ave": e_ave,
            "tightness_alpha": tightness_alpha,
            "enable_breakdowns": enable_breakdowns,
            "mtbf": mtbf,
            "mttr_range": mttr_range,
            "sdst_range": sdst_range,
        },
    )


def parse_fjs_text_as_dynamic(
    fjs_text: str,
    instance_id: str = "fjs_dynamic",
    initial_ratio: float = 0.4,
    e_ave: float = 30.0,
    num_families: int = 4,
    sdst_range: Tuple[int, int] = (2, 6),
    tightness_alpha: float = 1.3,
    weight_choices: Sequence[float] = (1.0, 2.0, 3.0),
    weight_probs: Sequence[float] = (0.7, 0.2, 0.1),
    enable_breakdowns: bool = True,
    mtbf: float = 150.0,
    mttr_range: Tuple[float, float] = (10.0, 25.0),
    seed: int = 42,
) -> DFJSPCDInstance:
    """Parse standard Brandimarte/Hurink .fjs format and convert into DFJSP-CD.

    Standard .fjs format:
      Line 0: <num_jobs> <num_machines> [avg_machines_per_op]
      Next <num_jobs> lines:
        <num_ops>  <k1> <m11> <t11> ... <m1k1> <t1k1>  <k2> ...
      Note: Machine IDs in standard .fjs files are 1-indexed; converted to 0-indexed here.
    """
    lines = [ln.strip() for ln in fjs_text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty .fjs content")

    header_tokens = lines[0].split()
    j_num = int(header_tokens[0])
    m_num = int(header_tokens[1])

    raw_jobs: List[Tuple[Dict[int, float], ...]] = []
    for line in lines[1 : 1 + j_num]:
        tokens = [int(float(tok)) for tok in line.split()]
        idx = 0
        n_ops = tokens[idx]
        idx += 1
        ops_list: List[Dict[int, float]] = []
        for _ in range(n_ops):
            k_elig = tokens[idx]
            idx += 1
            op_map: Dict[int, float] = {}
            for _ in range(k_elig):
                m_id = tokens[idx] - 1  # convert 1-based -> 0-based
                pt = float(tokens[idx + 1])
                idx += 2
                if not (0 <= m_id < m_num):
                    raise ValueError(f"Machine index {m_id + 1} out of bounds for m_num={m_num}")
                op_map[m_id] = pt
            ops_list.append(op_map)
        raw_jobs.append(tuple(ops_list))

    rng = np.random.Generator(np.random.PCG64(seed))
    initial_jobs = max(1, int(round(j_num * initial_ratio)))
    new_insert = j_num - initial_jobs

    arrivals = [0.0] * initial_jobs
    if new_insert > 0:
        dyn_arrivals = np.cumsum(rng.exponential(scale=e_ave, size=new_insert))
        arrivals.extend(round(float(x), 2) for x in dyn_arrivals)

    sdst = _generate_sdst_matrix(rng, m_num, num_families, sdst_range)
    probs = np.asarray(weight_probs, dtype=np.float64)
    probs = probs / probs.sum()

    jobs: List[JobSpec] = []
    total_mean_work = 0.0
    for i, ops_tuple in enumerate(raw_jobs):
        family = int(rng.integers(0, max(1, num_families)))
        weight = float(rng.choice(weight_choices, p=probs))
        mean_job_pt = sum(sum(op.values()) / len(op) for op in ops_tuple)
        total_mean_work += mean_job_pt
        due_date = round(arrivals[i] + tightness_alpha * mean_job_pt, 2)
        jobs.append(
            JobSpec(
                job_id=i,
                arrival_time=arrivals[i],
                due_date=due_date,
                weight=weight,
                family=family,
                ops=ops_tuple,
            )
        )

    est_horizon = max(
        (max(arrivals) if arrivals else 0.0) + (total_mean_work / max(1, m_num)) * 0.6,
        (total_mean_work / max(1, m_num)) * 1.8,
    )
    breakdowns = (
        _generate_breakdowns(rng, m_num, est_horizon, mtbf, mttr_range)
        if enable_breakdowns
        else []
    )

    return DFJSPCDInstance(
        instance_id=instance_id,
        m_num=m_num,
        num_families=num_families,
        jobs=jobs,
        sdst=sdst,
        breakdowns=breakdowns,
        metadata={
            "source": "fjs_dynamic",
            "seed": seed,
            "initial_jobs": initial_jobs,
            "new_insert": new_insert,
            "e_ave": e_ave,
            "tightness_alpha": tightness_alpha,
        },
    )


def load_fjs_file_as_dynamic(filepath: str | Path, **kwargs) -> DFJSPCDInstance:
    """Load a .fjs benchmark file from disk and convert it to DFJSP-CD."""
    path = Path(filepath)
    text = path.read_text(encoding="utf-8")
    kwargs.setdefault("instance_id", f"{path.stem}_dyn")
    return parse_fjs_text_as_dynamic(text, **kwargs)


def generate_benchmark_suite(
    scale: str = "medium",
    num_instances: int = 10,
    base_seed: int = 1000,
    disturbance_level: str = "medium",
) -> List[DFJSPCDInstance]:
    """Generate a standardized benchmark suite across scales and disturbance intensities."""
    scale_presets = {
        "small": dict(m_num=6, initial_jobs=5, new_insert=10, ops_range=(4, 6), e_ave=40.0),
        "medium": dict(m_num=10, initial_jobs=10, new_insert=20, ops_range=(5, 8), e_ave=50.0),
        "large": dict(m_num=20, initial_jobs=15, new_insert=50, ops_range=(5, 10), e_ave=35.0),
        "xlarge": dict(m_num=30, initial_jobs=20, new_insert=100, ops_range=(5, 10), e_ave=25.0),
    }
    disturbance_presets = {
        "light": dict(sdst_range=(1, 4), mtbf=300.0, mttr_range=(10.0, 20.0), tightness_alpha=1.4),
        "medium": dict(sdst_range=(2, 8), mtbf=180.0, mttr_range=(15.0, 35.0), tightness_alpha=1.2),
        "heavy": dict(sdst_range=(4, 12), mtbf=110.0, mttr_range=(20.0, 45.0), tightness_alpha=1.05),
    }

    if scale not in scale_presets:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(scale_presets)}")
    if disturbance_level not in disturbance_presets:
        raise ValueError(
            f"Unknown disturbance_level '{disturbance_level}'. Choose from {list(disturbance_presets)}"
        )

    params = {**scale_presets[scale], **disturbance_presets[disturbance_level]}
    return [
        generate_synthetic_instance(
            **params,
            seed=base_seed + idx,
            instance_id=f"{scale}_{disturbance_level}_{idx:02d}",
        )
        for idx in range(num_instances)
    ]
