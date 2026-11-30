"""Event-Driven Rolling-Horizon Genetic Algorithm (RH-GA) Metaheuristic Baseline for DFJSP-CD.

Strictly causal: at each dynamic rescheduling trigger (new arrival, breakdown, or periodic
window when multiple feasible dispatch pairs exist), RH-GA optimizes a priority-weight
vector over currently visible uncompleted jobs via an evolutionary rollout of the currently
visible shop state (respecting exact SDST and active breakdowns, zero future leakage),
and dispatches the top-ranked feasible (job, machine) pair.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.des_simulator import DFJSPCDSimulator, EnvSnapshot
from env.instance_gen import DFJSPCDInstance


@dataclass
class RHGAConfig:
    pop_size: int = 14
    generations: int = 10
    crossover_rate: float = 0.8
    mutation_rate: float = 0.25
    time_budget_ms: float = 60.0  # Real-time rescheduling budget per trigger
    reschedule_stride: int = 4    # Re-optimize every N non-trivial decisions or on breakdown/arrival
    seed: int = 42


def _eval_visible_chromosome(
    snap: EnvSnapshot,
    job_ids: List[int],
    priorities: np.ndarray,
    setup_weight: float,
) -> float:
    """Fast deterministic rollout of currently visible uncompleted ops under priority vector.
    Strictly uses ONLY `snap` information (zero future jobs or future breakdowns).
    """
    m_num = snap.m_num
    now = snap.now
    m_avail = np.array(
        [
            m.repair_until if m.status == "BROKEN" else (m.busy_until if m.status == "BUSY" else now)
            for m in snap.machines
        ],
        dtype=np.float64,
    )
    m_fam: List[Optional[int]] = [m.last_family for m in snap.machines]

    # Track next op & ready time for each visible uncompleted job
    j_next = {}
    j_avail = {}
    for jid in job_ids:
        jv = snap.visible_jobs[jid]
        if jv.next_op_status == "RUNNING":
            # Skip running op (already on machine), start planning from next_op_idx + 1
            j_next[jid] = jv.next_op_idx + 1
            # Approximate completion of running op using max busy_until on eligible machines
            est_done = now + sum(jv.ops[jv.next_op_idx].values()) / len(jv.ops[jv.next_op_idx]) * 0.5
            j_avail[jid] = est_done
        else:
            j_next[jid] = jv.next_op_idx
            j_avail[jid] = max(now, jv.last_completion_time)

    # Sort job order by chromosome priority (higher priority scheduled first, op-by-op)
    order = np.argsort(-priorities)
    ordered_jids = [job_ids[i] for i in order]

    # Interleaved greedy decode over all remaining visible operations
    active = [jid for jid in ordered_jids if j_next[jid] < snap.visible_jobs[jid].num_ops]
    while active:
        next_active = []
        for jid in active:
            jv = snap.visible_jobs[jid]
            op_i = j_next[jid]
            elig = jv.ops[op_i]
            rem_ratio = jv.remaining_work_ratio if op_i == jv.next_op_idx else 1.0

            best_m = -1
            best_score = float("inf")
            best_end = float("inf")
            for mid, base_pt in elig.items():
                pt = base_pt * rem_ratio
                st = 0.0 if (m_fam[mid] is None or m_fam[mid] == jv.family) else float(snap.sdst[mid, m_fam[mid], jv.family])
                start = max(j_avail[jid], m_avail[mid])
                end = start + st + pt
                sc = end + setup_weight * st
                if sc < best_score:
                    best_score = sc
                    best_m = mid
                    best_end = end

            m_avail[best_m] = best_end
            m_fam[best_m] = jv.family
            j_avail[jid] = best_end
            j_next[jid] = op_i + 1
            if j_next[jid] < jv.num_ops:
                next_active.append(jid)
        active = next_active

    twt = 0.0
    for jid in job_ids:
        jv = snap.visible_jobs[jid]
        twt += jv.weight * max(0.0, j_avail[jid] - jv.due_date)
    return float(twt)


class RollingHorizonGAScheduler:
    """Event-driven Rolling-Horizon GA metaheuristic baseline with exact HCER=0%."""

    def __init__(self, cfg: Optional[RHGAConfig] = None) -> None:
        self.cfg = cfg or RHGAConfig()
        self.rng = np.random.Generator(np.random.PCG64(self.cfg.seed))

    def _optimize_priorities(self, snap: EnvSnapshot) -> Tuple[Dict[int, float], float]:
        """Run time-budgeted GA on visible jobs to produce priority map & setup weight."""
        job_ids = [
            jid for jid, jv in snap.visible_jobs.items() if jv.completed_ops < jv.num_ops
        ]
        n = len(job_ids)
        if n <= 1:
            return {jid: 1.0 for jid in job_ids}, 0.2

        t_start = time.perf_counter()
        budget_sec = self.cfg.time_budget_ms / 1000.0

        # Initialize population: seed 3 individuals with domain urgency (EDD, WSPT, Slack), rest random
        pop = self.rng.uniform(0.0, 1.0, size=(self.cfg.pop_size, n + 1))
        for idx, jid in enumerate(job_ids):
            jv = snap.visible_jobs[jid]
            slack = jv.due_date - snap.now - jv.remaining_mean_proc_time
            pop[0, idx] = jv.weight / max(1.0, jv.remaining_mean_proc_time)
            pop[1, idx] = jv.weight * (1.0 + max(0.0, -slack) / max(1.0, jv.remaining_mean_proc_time))
            pop[2, idx] = 1.0 / max(1.0, jv.due_date - snap.now + 50.0)
        pop[0, -1], pop[1, -1], pop[2, -1] = 0.1, 0.3, 0.6

        fitness = np.array(
            [_eval_visible_chromosome(snap, job_ids, ind[:-1], float(ind[-1])) for ind in pop],
            dtype=np.float64,
        )

        for _ in range(self.cfg.generations):
            if time.perf_counter() - t_start >= budget_sec:
                break
            order = np.argsort(fitness)
            # Elitism: keep top 2
            new_pop = [pop[order[0]].copy(), pop[order[1]].copy()]
            new_fit = [fitness[order[0]], fitness[order[1]]]

            while len(new_pop) < self.cfg.pop_size:
                if time.perf_counter() - t_start >= budget_sec:
                    break
                # Tournament selection
                i1, i2 = self.rng.integers(0, self.cfg.pop_size, size=2)
                p1 = pop[i1] if fitness[i1] <= fitness[i2] else pop[i2]
                i3, i4 = self.rng.integers(0, self.cfg.pop_size, size=2)
                p2 = pop[i3] if fitness[i3] <= fitness[i4] else pop[i4]

                if self.rng.random() < self.cfg.crossover_rate:
                    mask = self.rng.random(n + 1) < 0.5
                    child = np.where(mask, p1, p2)
                else:
                    child = p1.copy()

                if self.rng.random() < self.cfg.mutation_rate:
                    m_idx = self.rng.integers(0, n + 1)
                    child[m_idx] = np.clip(child[m_idx] + self.rng.normal(0.0, 0.25), 0.0, 2.0)

                f_c = _eval_visible_chromosome(snap, job_ids, child[:-1], float(child[-1]))
                new_pop.append(child)
                new_fit.append(f_c)

            pop = np.asarray(new_pop)
            fitness = np.asarray(new_fit)

        best = pop[int(np.argmin(fitness))]
        prio_map = {jid: float(best[i]) for i, jid in enumerate(job_ids)}
        return prio_map, float(best[-1])

    def evaluate(self, instances: Sequence[DFJSPCDInstance]) -> Dict[str, object]:
        twts, cmaxs, setups, hcers = [], [], [], []
        total_sec = 0.0
        total_dec = 0

        for inst in instances:
            sim = DFJSPCDSimulator(inst)
            snap = sim.reset()
            prio_map: Dict[int, float] = {}
            setup_w = 0.2
            since_opt = self.cfg.reschedule_stride

            while not sim.done:
                if len(snap.feasible_pairs) == 1:
                    jid, mid = snap.feasible_pairs[0]
                    snap, _, _ = sim.step_pair(jid, mid)
                    continue

                t0 = time.perf_counter()
                trigger = (
                    since_opt >= self.cfg.reschedule_stride
                    or snap.last_event_type in ("JOB_ARRIVAL", "MACHINE_BREAKDOWN")
                    or not prio_map
                )
                if trigger:
                    prio_map, setup_w = self._optimize_priorities(snap)
                    since_opt = 0
                else:
                    since_opt += 1

                # Select best feasible pair under optimized priority vector + setup weight
                best_pair = snap.feasible_pairs[0]
                best_key = (-float("inf"), float("inf"))
                for jid, mid in snap.feasible_pairs:
                    pr = prio_map.get(jid, 0.0)
                    pt = snap.get_proc_time(jid, mid)
                    st = snap.get_setup_time(mid, jid)
                    # Higher priority job, lower (pt + (1+setup_w)*st)
                    key = (round(pr, 4), -(pt + (1.0 + setup_w) * st))
                    if key > best_key:
                        best_key = key
                        best_pair = (jid, mid)

                total_sec += time.perf_counter() - t0
                total_dec += 1
                snap, _, _ = sim.step_pair(best_pair[0], best_pair[1])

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
            "ms_per_step": float(total_sec * 1000.0 / max(1, total_dec)),
        }
