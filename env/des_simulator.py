"""True event-driven Discrete-Event Simulator (DES) and hard-constraint verifier for DFJSP-CD.

Key guarantees:
1. Strict Causality: Jobs with arrival_time > now and breakdowns with start_time > now
   are never visible to dispatching rules, graph builders, or DRL agents.
2. Compound Disturbances: Handles Poisson job arrivals, stochastic machine breakdowns
   (requeue_repeat / requeue_resume), and machine-specific SDST simultaneously.
3. Zero-Violation Verification: Built-in deterministic verifier computes exact HCER
   (Hard-Constraint Error Rate) across completeness, eligibility, arrival causality,
   precedence, machine non-overlap, exact SDST, and breakdown exclusivity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import heapq
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .instance_gen import BreakdownEvent, DFJSPCDInstance, JobSpec


class EventType(str, Enum):
    """Discrete simulation event types (ordered by tie-break priority)."""

    OP_COMPLETE = "OP_COMPLETE"
    MACHINE_REPAIR = "MACHINE_REPAIR"
    MACHINE_BREAKDOWN = "MACHINE_BREAKDOWN"
    JOB_ARRIVAL = "JOB_ARRIVAL"
    INIT = "INIT"


_EVENT_PRIORITY = {
    EventType.OP_COMPLETE: 0,
    EventType.MACHINE_REPAIR: 1,
    EventType.MACHINE_BREAKDOWN: 2,
    EventType.JOB_ARRIVAL: 3,
}


class MachineStatus(str, Enum):
    IDLE = "IDLE"
    BUSY = "BUSY"
    BROKEN = "BROKEN"


class OpStatus(str, Enum):
    WAITING = "WAITING"
    READY = "READY"
    RUNNING = "RUNNING"
    DONE = "DONE"


@dataclass
class MachineState:
    """Mutable runtime state of a single machine."""

    machine_id: int
    status: MachineStatus = MachineStatus.IDLE
    busy_until: float = 0.0
    repair_until: float = 0.0
    last_family: Optional[int] = None  # family of last COMPLETED op on this machine
    total_proc_time: float = 0.0
    total_setup_time: float = 0.0
    total_breakdown_time: float = 0.0
    completed_ops_count: int = 0
    current_job: Optional[int] = None
    current_op: Optional[int] = None
    current_token: int = 0
    current_setup_start: float = 0.0
    current_proc_start: float = 0.0
    current_end_time: float = 0.0
    current_setup_time: float = 0.0
    current_proc_time: float = 0.0
    repair_token: int = 0


@dataclass(frozen=True)
class OperationRecord:
    """Immutable audit record of a completed or interrupted operation execution."""

    job_id: int
    op_idx: int
    machine_id: int
    family: int
    setup_start: float
    proc_start: float
    end_time: float
    setup_time: float
    proc_time: float
    status: str  # "COMPLETED" or "INTERRUPTED"
    interrupted_at: Optional[float] = None


@dataclass(frozen=True)
class VisibleJobView:
    """Read-only view of an arrived job at time `now`."""

    job_id: int
    arrival_time: float
    due_date: float
    weight: float
    family: int
    num_ops: int
    completed_ops: int
    next_op_idx: int  # == num_ops if finished
    next_op_status: str
    last_completion_time: float
    remaining_mean_proc_time: float
    remaining_work_ratio: float  # rem_fraction of current op (1.0 unless requeue_resume)
    affected_by_breakdown: bool
    ops: Tuple[Dict[int, float], ...]


@dataclass(frozen=True)
class VisibleMachineView:
    """Read-only view of a machine at time `now`."""

    machine_id: int
    status: str
    busy_until: float
    repair_until: float
    last_family: Optional[int]
    utilization: float
    completed_ops_count: int
    total_proc_time: float
    total_setup_time: float


@dataclass(frozen=True)
class ScheduleMetrics:
    """Standardized real-time shop metrics (strictly causal: only visible jobs)."""

    now: float
    last_event_type: str
    visible_jobs_count: int
    completed_jobs_count: int
    completed_ops_count: int
    visible_total_ops: int
    progress_visible: float
    avg_utilization: float
    util_std: float
    total_setup_time: float
    actual_twt_visible: float
    estimated_twt_visible: float
    actual_tard_rate: float
    estimated_tard_rate: float
    num_broken_machines: int
    num_idle_machines: int
    num_ready_ops: int
    num_affected_ready_ops: int
    breakdown_interruptions: int


@dataclass(frozen=True)
class EnvSnapshot:
    """Immutable, strictly causal snapshot exposed to rules, graph builder, and reward functions."""

    now: float
    m_num: int
    num_families: int
    last_event_type: str
    visible_jobs: Dict[int, VisibleJobView]
    machines: Tuple[VisibleMachineView, ...]
    feasible_pairs: Tuple[Tuple[int, int], ...]  # ((job_id, machine_id), ...)
    sdst: np.ndarray  # read-only view
    metrics: ScheduleMetrics

    def get_setup_time(self, machine_id: int, job_id: int) -> float:
        m = self.machines[machine_id]
        j = self.visible_jobs[job_id]
        if m.last_family is None or m.last_family == j.family:
            return 0.0
        return float(self.sdst[machine_id, m.last_family, j.family])

    def get_proc_time(self, job_id: int, machine_id: int) -> float:
        j = self.visible_jobs[job_id]
        base_pt = j.ops[j.next_op_idx][machine_id]
        return float(base_pt * j.remaining_work_ratio)

    def get_total_exec_time(self, job_id: int, machine_id: int) -> float:
        return self.get_setup_time(machine_id, job_id) + self.get_proc_time(job_id, machine_id)


@dataclass(frozen=True)
class VerificationReport:
    """Output of deterministic hard-constraint verification."""

    is_valid: bool
    total_executed_decisions: int
    num_violations: int
    hcer: float  # Hard-Constraint Error Rate = num_violations / max(1, total_executed_decisions)
    violations: Tuple[str, ...]


class DFJSPCDSimulator:
    """True event-driven DES for DFJSP with New Arrivals, Machine Breakdowns, and SDST."""

    def __init__(
        self,
        instance: DFJSPCDInstance,
        breakdown_policy: str = "requeue_repeat",
    ) -> None:
        if breakdown_policy not in ("requeue_repeat", "requeue_resume"):
            raise ValueError(f"Unsupported breakdown_policy: {breakdown_policy}")
        self.instance = instance
        self.breakdown_policy = breakdown_policy
        self._sdst_ro = instance.sdst.copy()
        self._sdst_ro.setflags(write=False)
        self.reset()

    def reset(self) -> EnvSnapshot:
        """Reset simulation to t=0 and advance to the first decision point."""
        inst = self.instance
        self.now: float = 0.0
        self.last_event_type: EventType = EventType.INIT
        self._event_heap: List[Tuple[float, int, int, EventType, dict]] = []
        self._event_seq: int = 0
        self._op_token_counter: int = 0

        # Machines
        self.machines: List[MachineState] = [MachineState(m) for m in range(inst.m_num)]

        # Jobs & operations
        self.job_arrived: List[bool] = [False] * inst.j_num
        self.job_completed_ops: List[int] = [0] * inst.j_num
        self.job_last_end: List[float] = [0.0] * inst.j_num
        self.op_status: List[List[OpStatus]] = [
            [OpStatus.WAITING for _ in range(job.num_ops)] for job in inst.jobs
        ]
        self.op_rem_ratio: List[List[float]] = [
            [1.0 for _ in range(job.num_ops)] for job in inst.jobs
        ]
        self.op_affected: List[List[bool]] = [
            [False for _ in range(job.num_ops)] for job in inst.jobs
        ]

        # Logs & counters
        self.completed_records: List[OperationRecord] = []
        self.interrupted_records: List[OperationRecord] = []
        self.active_breakdowns_log: List[BreakdownEvent] = []
        self.total_completed_ops: int = 0
        self.total_dispatched_decisions: int = 0
        self.invalid_action_attempts: int = 0
        self.breakdown_interruptions: int = 0
        self.done: bool = False

        # Schedule initial & future job arrivals
        for job in inst.jobs:
            if job.arrival_time <= 0.0:
                self.job_arrived[job.job_id] = True
                if job.num_ops > 0:
                    self.op_status[job.job_id][0] = OpStatus.READY
            else:
                self._push_event(job.arrival_time, EventType.JOB_ARRIVAL, {"job_id": job.job_id})

        # Schedule machine breakdowns (hidden from agent until start_time <= now)
        for bd in inst.breakdowns:
            self._push_event(bd.start_time, EventType.MACHINE_BREAKDOWN, {"breakdown": bd})

        self._advance_to_next_decision_point()
        return self.get_snapshot()

    def _push_event(self, event_time: float, event_type: EventType, payload: dict) -> None:
        self._event_seq += 1
        heapq.heappush(
            self._event_heap,
            (float(event_time), _EVENT_PRIORITY[event_type], self._event_seq, event_type, payload),
        )

    def get_feasible_pairs(self) -> List[Tuple[int, int]]:
        """Return all strictly feasible (job_id, machine_id) pairs ready to start at `self.now`."""
        idle_machines = {
            m.machine_id for m in self.machines if m.status == MachineStatus.IDLE
        }
        if not idle_machines:
            return []

        pairs: List[Tuple[int, int]] = []
        for job in self.instance.jobs:
            jid = job.job_id
            if not self.job_arrived[jid]:
                continue
            op_idx = self.job_completed_ops[jid]
            if op_idx >= job.num_ops:
                continue
            if self.op_status[jid][op_idx] != OpStatus.READY:
                continue
            elig = job.ops[op_idx]
            for mid in elig:
                if mid in idle_machines:
                    pairs.append((jid, mid))
        return pairs

    def _process_event(self, event_type: EventType, payload: dict) -> None:
        if event_type == EventType.OP_COMPLETE:
            mid = payload["machine_id"]
            token = payload["token"]
            m = self.machines[mid]
            # Ignore stale completion event if operation was interrupted by a breakdown
            if m.status != MachineStatus.BUSY or m.current_token != token:
                return

            jid = m.current_job
            op_idx = m.current_op
            assert jid is not None and op_idx is not None
            job = self.instance.jobs[jid]

            rec = OperationRecord(
                job_id=jid,
                op_idx=op_idx,
                machine_id=mid,
                family=job.family,
                setup_start=m.current_setup_start,
                proc_start=m.current_proc_start,
                end_time=self.now,
                setup_time=m.current_setup_time,
                proc_time=m.current_proc_time,
                status="COMPLETED",
            )
            self.completed_records.append(rec)

            # Update machine state
            m.status = MachineStatus.IDLE
            m.busy_until = self.now
            m.last_family = job.family
            m.total_proc_time += m.current_proc_time
            m.total_setup_time += m.current_setup_time
            m.completed_ops_count += 1
            m.current_job = None
            m.current_op = None

            # Update job & operation state
            self.op_status[jid][op_idx] = OpStatus.DONE
            self.job_completed_ops[jid] += 1
            self.job_last_end[jid] = self.now
            self.total_completed_ops += 1

            next_op = self.job_completed_ops[jid]
            if next_op < job.num_ops:
                self.op_status[jid][next_op] = OpStatus.READY

        elif event_type == EventType.MACHINE_REPAIR:
            mid = payload["machine_id"]
            rtoken = payload["repair_token"]
            m = self.machines[mid]
            if m.status == MachineStatus.BROKEN and m.repair_token == rtoken:
                m.status = MachineStatus.IDLE
                m.repair_until = 0.0

        elif event_type == EventType.MACHINE_BREAKDOWN:
            bd: BreakdownEvent = payload["breakdown"]
            mid = bd.machine_id
            m = self.machines[mid]
            self.active_breakdowns_log.append(bd)

            # Interrupt currently running operation if machine is busy
            if m.status == MachineStatus.BUSY and m.current_job is not None and m.current_op is not None:
                jid = m.current_job
                op_idx = m.current_op
                job = self.instance.jobs[jid]

                self.interrupted_records.append(
                    OperationRecord(
                        job_id=jid,
                        op_idx=op_idx,
                        machine_id=mid,
                        family=job.family,
                        setup_start=m.current_setup_start,
                        proc_start=m.current_proc_start,
                        end_time=self.now,
                        setup_time=m.current_setup_time,
                        proc_time=max(0.0, self.now - m.current_proc_start),
                        status="INTERRUPTED",
                        interrupted_at=self.now,
                    )
                )

                # Invalidate running op token & return op to READY
                m.current_token += 1
                self.breakdown_interruptions += 1
                self.op_affected[jid][op_idx] = True

                if self.breakdown_policy == "requeue_resume":
                    elapsed_proc = max(0.0, self.now - m.current_proc_start)
                    if m.current_proc_time > 1e-9 and elapsed_proc > 0.0:
                        done_frac = min(0.95, elapsed_proc / m.current_proc_time)
                        self.op_rem_ratio[jid][op_idx] *= (1.0 - done_frac)

                self.op_status[jid][op_idx] = OpStatus.READY
                m.current_job = None
                m.current_op = None

            m.status = MachineStatus.BROKEN
            m.total_breakdown_time += bd.duration
            new_repair_until = max(m.repair_until, bd.end_time)
            m.repair_until = new_repair_until
            m.repair_token += 1
            self._push_event(
                new_repair_until,
                EventType.MACHINE_REPAIR,
                {"machine_id": mid, "repair_token": m.repair_token},
            )

        elif event_type == EventType.JOB_ARRIVAL:
            jid = payload["job_id"]
            if not self.job_arrived[jid]:
                self.job_arrived[jid] = True
                if self.instance.jobs[jid].num_ops > 0:
                    self.op_status[jid][0] = OpStatus.READY

    def _advance_to_next_decision_point(self) -> None:
        """Advance discrete clock until a feasible dispatch exists or all ops finish."""
        while True:
            if self.total_completed_ops >= self.instance.total_ops:
                self.done = True
                return
            if self.get_feasible_pairs():
                return
            if not self._event_heap:
                raise RuntimeError(
                    f"Simulation deadlocked at t={self.now}: "
                    f"{self.total_completed_ops}/{self.instance.total_ops} ops done, no pending events."
                )

            next_time = self._event_heap[0][0]
            self.now = next_time
            # Process all events occurring at the exact same timestamp in deterministic priority order
            while self._event_heap and abs(self._event_heap[0][0] - next_time) <= 1e-12:
                _, _, _, ev_type, payload = heapq.heappop(self._event_heap)
                self.last_event_type = ev_type
                self._process_event(ev_type, payload)

    def step_pair(self, job_id: int, machine_id: int) -> Tuple[EnvSnapshot, bool, dict]:
        """Dispatch (job_id, machine_id) at `self.now` and advance to next decision epoch."""
        if self.done:
            raise RuntimeError("Cannot call step_pair on a completed simulation.")

        # Strict hard-constraint gate before execution
        if not (0 <= job_id < self.instance.j_num) or not (0 <= machine_id < self.instance.m_num):
            self.invalid_action_attempts += 1
            raise ValueError(f"Out-of-range dispatch ({job_id}, {machine_id})")

        job = self.instance.jobs[job_id]
        op_idx = self.job_completed_ops[job_id]
        m = self.machines[machine_id]

        if (
            not self.job_arrived[job_id]
            or op_idx >= job.num_ops
            or self.op_status[job_id][op_idx] != OpStatus.READY
            or m.status != MachineStatus.IDLE
            or machine_id not in job.ops[op_idx]
        ):
            self.invalid_action_attempts += 1
            raise ValueError(
                f"Infeasible dispatch ({job_id}, {machine_id}) at t={self.now}: "
                f"arrived={self.job_arrived[job_id]}, op_idx={op_idx}/{job.num_ops}, "
                f"op_status={self.op_status[job_id][op_idx] if op_idx < job.num_ops else 'N/A'}, "
                f"m_status={m.status.value}"
            )

        # Compute exact SDST & processing time
        setup_time = self.instance.get_setup_time(machine_id, m.last_family, job.family)
        proc_time = float(job.ops[op_idx][machine_id] * self.op_rem_ratio[job_id][op_idx])
        setup_start = self.now
        proc_start = self.now + setup_time
        end_time = proc_start + proc_time

        # Update machine & operation state
        self._op_token_counter += 1
        token = self._op_token_counter
        m.status = MachineStatus.BUSY
        m.busy_until = end_time
        m.current_job = job_id
        m.current_op = op_idx
        m.current_token = token
        m.current_setup_start = setup_start
        m.current_proc_start = proc_start
        m.current_end_time = end_time
        m.current_setup_time = setup_time
        m.current_proc_time = proc_time

        self.op_status[job_id][op_idx] = OpStatus.RUNNING
        self.total_dispatched_decisions += 1

        self._push_event(
            end_time,
            EventType.OP_COMPLETE,
            {"machine_id": machine_id, "token": token},
        )

        step_info = {
            "dispatched_job": job_id,
            "dispatched_op": op_idx,
            "dispatched_machine": machine_id,
            "setup_time": setup_time,
            "proc_time": proc_time,
            "start_time": setup_start,
            "expected_end_time": end_time,
            "was_breakdown_affected": self.op_affected[job_id][op_idx],
            "job_weight": job.weight,
        }

        self._advance_to_next_decision_point()
        return self.get_snapshot(), self.done, step_info

    def step_rule(
        self, rule_fn: Callable[[EnvSnapshot], Tuple[int, int]]
    ) -> Tuple[EnvSnapshot, bool, dict]:
        """Select a (job_id, machine_id) pair via `rule_fn` on current causal snapshot and step."""
        snap = self.get_snapshot()
        job_id, machine_id = rule_fn(snap)
        return self.step_pair(int(job_id), int(machine_id))

    def _compute_metrics(self, feasible_pairs: List[Tuple[int, int]]) -> ScheduleMetrics:
        now = self.now
        utils = []
        total_setup = 0.0
        num_broken = 0
        num_idle = 0

        for m in self.machines:
            # Include elapsed work on currently running op for accurate real-time utilization
            active_work = 0.0
            if m.status == MachineStatus.BUSY:
                active_work = max(0.0, now - m.current_setup_start)
            elif m.status == MachineStatus.BROKEN:
                num_broken += 1
            elif m.status == MachineStatus.IDLE:
                num_idle += 1

            denom = max(now, 1e-6)
            util = min(1.0, (m.total_proc_time + m.total_setup_time + active_work) / denom) if now > 0 else 0.0
            utils.append(util)
            total_setup += m.total_setup_time

        avg_util = float(np.mean(utils)) if utils else 0.0
        util_std = float(np.std(utils)) if utils else 0.0

        vis_jobs = 0
        comp_jobs = 0
        vis_total_ops = 0
        actual_twt = 0.0
        est_twt = 0.0
        tard_a_ops = 0
        tard_e_ops = 0
        uncomp_ops = 0
        num_ready_ops = 0
        num_affected_ready = 0

        for job in self.instance.jobs:
            jid = job.job_id
            if not self.job_arrived[jid]:
                continue
            vis_jobs += 1
            vis_total_ops += job.num_ops
            comp = self.job_completed_ops[jid]

            if comp >= job.num_ops:
                comp_jobs += 1
                tard = max(0.0, self.job_last_end[jid] - job.due_date)
                actual_twt += job.weight * tard
                est_twt += job.weight * tard
            else:
                rem_ops = job.num_ops - comp
                uncomp_ops += rem_ops
                if self.op_status[jid][comp] == OpStatus.READY:
                    num_ready_ops += 1
                    if self.op_affected[jid][comp]:
                        num_affected_ready += 1

                # Compute remaining average processing time for job
                rem_pt = 0.0
                for j in range(comp, job.num_ops):
                    base_mean = job.mean_op_proc_time(j)
                    rem_pt += base_mean * (self.op_rem_ratio[jid][j] if j == comp else 1.0)

                cur_ref = max(now, self.job_last_end[jid])
                if cur_ref > job.due_date:
                    actual_twt += job.weight * (cur_ref - job.due_date)
                    tard_a_ops += rem_ops

                est_finish = cur_ref + rem_pt
                if est_finish > job.due_date:
                    est_twt += job.weight * (est_finish - job.due_date)
                    tard_e_ops += rem_ops

        tard_a_rate = (tard_a_ops / uncomp_ops) if uncomp_ops > 0 else 0.0
        tard_e_rate = (tard_e_ops / uncomp_ops) if uncomp_ops > 0 else 0.0
        progress_vis = (self.total_completed_ops / vis_total_ops) if vis_total_ops > 0 else 1.0

        return ScheduleMetrics(
            now=now,
            last_event_type=self.last_event_type.value,
            visible_jobs_count=vis_jobs,
            completed_jobs_count=comp_jobs,
            completed_ops_count=self.total_completed_ops,
            visible_total_ops=vis_total_ops,
            progress_visible=float(progress_vis),
            avg_utilization=avg_util,
            util_std=util_std,
            total_setup_time=float(total_setup),
            actual_twt_visible=float(actual_twt),
            estimated_twt_visible=float(est_twt),
            actual_tard_rate=float(tard_a_rate),
            estimated_tard_rate=float(tard_e_rate),
            num_broken_machines=num_broken,
            num_idle_machines=num_idle,
            num_ready_ops=num_ready_ops,
            num_affected_ready_ops=num_affected_ready,
            breakdown_interruptions=self.breakdown_interruptions,
        )

    def get_snapshot(self) -> EnvSnapshot:
        """Build a strictly causal, read-only snapshot of the current visible shop state."""
        feasible_pairs = self.get_feasible_pairs()
        metrics = self._compute_metrics(feasible_pairs)

        vis_jobs: Dict[int, VisibleJobView] = {}
        for job in self.instance.jobs:
            jid = job.job_id
            if not self.job_arrived[jid]:
                continue
            comp = self.job_completed_ops[jid]
            rem_pt = 0.0
            for j in range(comp, job.num_ops):
                rem_pt += job.mean_op_proc_time(j) * (self.op_rem_ratio[jid][j] if j == comp else 1.0)
            next_status = self.op_status[jid][comp].value if comp < job.num_ops else OpStatus.DONE.value
            rem_ratio = self.op_rem_ratio[jid][comp] if comp < job.num_ops else 0.0
            affected = self.op_affected[jid][comp] if comp < job.num_ops else False

            vis_jobs[jid] = VisibleJobView(
                job_id=jid,
                arrival_time=job.arrival_time,
                due_date=job.due_date,
                weight=job.weight,
                family=job.family,
                num_ops=job.num_ops,
                completed_ops=comp,
                next_op_idx=comp,
                next_op_status=next_status,
                last_completion_time=self.job_last_end[jid],
                remaining_mean_proc_time=float(rem_pt),
                remaining_work_ratio=float(rem_ratio),
                affected_by_breakdown=affected,
                ops=job.ops,
            )

        denom = max(self.now, 1e-6)
        machine_views: List[VisibleMachineView] = []
        for m in self.machines:
            active_work = max(0.0, self.now - m.current_setup_start) if m.status == MachineStatus.BUSY else 0.0
            util = min(1.0, (m.total_proc_time + m.total_setup_time + active_work) / denom) if self.now > 0 else 0.0
            machine_views.append(
                VisibleMachineView(
                    machine_id=m.machine_id,
                    status=m.status.value,
                    busy_until=m.busy_until,
                    repair_until=m.repair_until,
                    last_family=m.last_family,
                    utilization=float(util),
                    completed_ops_count=m.completed_ops_count,
                    total_proc_time=m.total_proc_time,
                    total_setup_time=m.total_setup_time,
                )
            )

        return EnvSnapshot(
            now=self.now,
            m_num=self.instance.m_num,
            num_families=self.instance.num_families,
            last_event_type=self.last_event_type.value,
            visible_jobs=vis_jobs,
            machines=tuple(machine_views),
            feasible_pairs=tuple(feasible_pairs),
            sdst=self._sdst_ro,
            metrics=metrics,
        )

    def get_final_objectives(self) -> Dict[str, float]:
        """Compute exact end-of-episode objective values."""
        twt = 0.0
        total_tard = 0.0
        makespan = 0.0
        for job in self.instance.jobs:
            comp_time = self.job_last_end[job.job_id]
            makespan = max(makespan, comp_time)
            tard = max(0.0, comp_time - job.due_date)
            total_tard += tard
            twt += job.weight * tard
        total_setup = sum(m.total_setup_time for m in self.machines)
        avg_util = (
            float(np.mean([(m.total_proc_time + m.total_setup_time) / max(makespan, 1e-6) for m in self.machines]))
            if makespan > 0
            else 0.0
        )
        return {
            "twt": float(twt),
            "total_tardiness": float(total_tard),
            "makespan": float(makespan),
            "total_setup_time": float(total_setup),
            "avg_utilization": avg_util,
            "breakdown_interruptions": float(self.breakdown_interruptions),
            "total_dispatches": float(self.total_dispatched_decisions),
        }

    def verify_schedule(self, eps: float = 1e-6) -> VerificationReport:
        """Deterministic independent hard-constraint verifier (computes HCER)."""
        violations: List[str] = []
        inst = self.instance

        # Index completed records by (job_id, op_idx) and by machine_id
        by_job_op: Dict[Tuple[int, int], List[OperationRecord]] = {}
        by_machine: Dict[int, List[OperationRecord]] = {m: [] for m in range(inst.m_num)}

        for rec in self.completed_records:
            by_job_op.setdefault((rec.job_id, rec.op_idx), []).append(rec)
            by_machine[rec.machine_id].append(rec)

        # 1. Completeness, eligibility, arrival time, precedence
        for job in inst.jobs:
            prev_end: Optional[float] = None
            for op_idx in range(job.num_ops):
                recs = by_job_op.get((job.job_id, op_idx), [])
                if len(recs) != 1:
                    violations.append(
                        f"[Completeness] Job {job.job_id} Op {op_idx} completed {len(recs)} times (expected 1)."
                    )
                    continue
                rec = recs[0]
                if rec.machine_id not in job.ops[op_idx]:
                    violations.append(
                        f"[Eligibility] Job {job.job_id} Op {op_idx} ran on ineligible Machine {rec.machine_id}."
                    )
                if op_idx == 0 and rec.setup_start + eps < job.arrival_time:
                    violations.append(
                        f"[Arrival] Job {job.job_id} started at {rec.setup_start:.4f} < A_i={job.arrival_time:.4f}."
                    )
                if prev_end is not None and rec.setup_start + eps < prev_end:
                    violations.append(
                        f"[Precedence] Job {job.job_id} Op {op_idx} started at {rec.setup_start:.4f} < prev_end={prev_end:.4f}."
                    )
                if rec.end_time + eps < rec.proc_start or rec.proc_start + eps < rec.setup_start:
                    violations.append(
                        f"[TimeOrder] Job {job.job_id} Op {op_idx} has invalid timestamps."
                    )
                prev_end = rec.end_time

        # 2. Machine non-overlap, exact SDST, and breakdown exclusivity
        bds_by_machine: Dict[int, List[BreakdownEvent]] = {m: [] for m in range(inst.m_num)}
        for bd in inst.breakdowns:
            bds_by_machine[bd.machine_id].append(bd)

        for mid, recs in by_machine.items():
            recs_sorted = sorted(recs, key=lambda r: (r.setup_start, r.end_time))
            prev_rec: Optional[OperationRecord] = None
            for rec in recs_sorted:
                if prev_rec is not None:
                    if rec.setup_start + eps < prev_rec.end_time:
                        violations.append(
                            f"[Overlap] Machine {mid}: ({prev_rec.job_id},{prev_rec.op_idx}) ends {prev_rec.end_time:.4f} "
                            f"> ({rec.job_id},{rec.op_idx}) starts {rec.setup_start:.4f}."
                        )
                    expected_setup = inst.get_setup_time(mid, prev_rec.family, rec.family)
                else:
                    expected_setup = 0.0

                actual_setup = rec.proc_start - rec.setup_start
                if abs(actual_setup - expected_setup) > eps:
                    violations.append(
                        f"[SDST] Machine {mid} Job {rec.job_id} Op {rec.op_idx}: "
                        f"actual setup {actual_setup:.4f} != expected {expected_setup:.4f}."
                    )

                # Breakdown exclusivity: completed interval [setup_start, end_time] must not overlap (bd.start, bd.end)
                for bd in bds_by_machine[mid]:
                    if rec.setup_start < bd.end_time - eps and rec.end_time > bd.start_time + eps:
                        violations.append(
                            f"[Breakdown] Machine {mid} Job {rec.job_id} Op {rec.op_idx} "
                            f"[{rec.setup_start:.2f}, {rec.end_time:.2f}] overlaps breakdown "
                            f"[{bd.start_time:.2f}, {bd.end_time:.2f}]."
                        )
                prev_rec = rec

        denom = max(1, self.total_dispatched_decisions)
        hcer = len(violations) / denom
        return VerificationReport(
            is_valid=(len(violations) == 0),
            total_executed_decisions=self.total_dispatched_decisions,
            num_violations=len(violations),
            hcer=float(hcer),
            violations=tuple(violations),
        )
