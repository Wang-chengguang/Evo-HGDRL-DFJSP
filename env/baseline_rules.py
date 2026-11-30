"""Clean, bug-free baseline dispatching rules for DFJSP-CD.

Every rule follows the unified signature used by both handcrafted baselines
and future LLM-evolved rules:
    rule(snapshot: EnvSnapshot) -> tuple[int, int]  # (job_id, machine_id)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

from .des_simulator import EnvSnapshot

RuleFn = Callable[[EnvSnapshot], Tuple[int, int]]


def rule_wedd_ect(snapshot: EnvSnapshot) -> Tuple[int, int]:
    """Weighted Earliest Due Date / Slack urgency + Earliest Completion Time (setup+proc)."""
    best_pair = snapshot.feasible_pairs[0]
    best_score = -float("inf")
    now = snapshot.now

    for jid, mid in snapshot.feasible_pairs:
        job = snapshot.visible_jobs[jid]
        exec_t = snapshot.get_total_exec_time(jid, mid)
        slack = job.due_date - (now + job.remaining_mean_proc_time)
        # Higher weight, smaller slack, and shorter total execution time score higher
        urgency = job.weight / max(1.0, slack + job.remaining_mean_proc_time + 1.0)
        if slack < 0:
            urgency += job.weight * (1.0 + abs(slack) / max(1.0, job.remaining_mean_proc_time))
        score = urgency - 0.02 * exec_t
        if score > best_score:
            best_score = score
            best_pair = (jid, mid)
    return best_pair


def rule_atcs(snapshot: EnvSnapshot) -> Tuple[int, int]:
    """Apparent Tardiness Cost with Setups (ATCS) — classic strong rule for TWT + SDST."""
    pairs = snapshot.feasible_pairs
    now = snapshot.now

    proc_times = [snapshot.get_proc_time(j, m) for j, m in pairs]
    setup_times = [snapshot.get_setup_time(m, j) for j, m in pairs]
    p_bar = max(1e-3, sum(proc_times) / len(proc_times))
    s_bar = max(1e-3, sum(setup_times) / len(setup_times))

    k1, k2 = 2.0, 0.8
    best_pair = pairs[0]
    best_score = -float("inf")

    for (jid, mid), pt, st in zip(pairs, proc_times, setup_times):
        job = snapshot.visible_jobs[jid]
        rem_other = max(0.0, job.remaining_mean_proc_time - pt)
        slack = max(0.0, job.due_date - now - pt - rem_other)
        score = (
            (job.weight / max(1e-3, pt))
            * math.exp(-slack / (k1 * p_bar))
            * math.exp(-st / (k2 * s_bar))
        )
        if score > best_score:
            best_score = score
            best_pair = (jid, mid)
    return best_pair


def rule_wmdd_spt(snapshot: EnvSnapshot) -> Tuple[int, int]:
    """Weighted Modified Due Date (WMDD) + Shortest Total Execution Time."""
    now = snapshot.now
    best_pair = snapshot.feasible_pairs[0]
    best_key = (float("inf"), float("inf"))

    for jid, mid in snapshot.feasible_pairs:
        job = snapshot.visible_jobs[jid]
        exec_t = snapshot.get_total_exec_time(jid, mid)
        mdd = max(job.due_date, now + job.remaining_mean_proc_time)
        key = ((mdd - now) / max(1e-3, job.weight), exec_t)
        if key < best_key:
            best_key = key
            best_pair = (jid, mid)
    return best_pair


def rule_min_sdst_urgency(snapshot: EnvSnapshot) -> Tuple[int, int]:
    """Prioritize zero/minimal SDST setup transitions, tie-broken by weighted tardiness risk."""
    now = snapshot.now
    best_pair = snapshot.feasible_pairs[0]
    best_key = (float("inf"), float("inf"), float("inf"))

    for jid, mid in snapshot.feasible_pairs:
        job = snapshot.visible_jobs[jid]
        st = snapshot.get_setup_time(mid, jid)
        pt = snapshot.get_proc_time(jid, mid)
        est_tard = (now + job.remaining_mean_proc_time) - job.due_date
        key = (st, -job.weight * max(0.0, est_tard), pt)
        if key < best_key:
            best_key = key
            best_pair = (jid, mid)
    return best_pair


def rule_breakdown_recovery(snapshot: EnvSnapshot) -> Tuple[int, int]:
    """Prioritize breakdown-affected and late high-weight ops onto fastest healthy machines."""
    now = snapshot.now
    best_pair = snapshot.feasible_pairs[0]
    best_score = -float("inf")

    for jid, mid in snapshot.feasible_pairs:
        job = snapshot.visible_jobs[jid]
        exec_t = snapshot.get_total_exec_time(jid, mid)
        m_util = snapshot.machines[mid].utilization
        est_tard = max(0.0, now + job.remaining_mean_proc_time - job.due_date)
        affected_bonus = 50.0 * job.weight if job.affected_by_breakdown else 0.0
        score = affected_bonus + job.weight * (est_tard + 5.0) / max(1.0, exec_t) - 2.0 * m_util
        if score > best_score:
            best_score = score
            best_pair = (jid, mid)
    return best_pair


def rule_load_balance(snapshot: EnvSnapshot) -> Tuple[int, int]:
    """Select job with tightest weighted critical ratio and assign to least-utilized machine."""
    now = snapshot.now
    best_pair = snapshot.feasible_pairs[0]
    best_key = (float("inf"), float("inf"), float("inf"))

    for jid, mid in snapshot.feasible_pairs:
        job = snapshot.visible_jobs[jid]
        cr = (job.due_date - now) / max(1.0, job.remaining_mean_proc_time) / max(1e-3, job.weight)
        m_util = snapshot.machines[mid].utilization
        exec_t = snapshot.get_total_exec_time(jid, mid)
        key = (round(cr, 3), m_util, exec_t)
        if key < best_key:
            best_key = key
            best_pair = (jid, mid)
    return best_pair


def rule_spt_total(snapshot: EnvSnapshot) -> Tuple[int, int]:
    """Shortest total execution time (setup + processing), tie-broken by job weight."""
    best_pair = snapshot.feasible_pairs[0]
    best_key = (float("inf"), 0.0)

    for jid, mid in snapshot.feasible_pairs:
        exec_t = snapshot.get_total_exec_time(jid, mid)
        weight = snapshot.visible_jobs[jid].weight
        key = (exec_t, -weight)
        if key < best_key:
            best_key = key
            best_pair = (jid, mid)
    return best_pair


def rule_wspt_setup(snapshot: EnvSnapshot) -> Tuple[int, int]:
    """Weighted Shortest Processing+Setup Time (WSPT) — classic weighted tardiness heuristic."""
    best_pair = snapshot.feasible_pairs[0]
    best_score = -float("inf")

    for jid, mid in snapshot.feasible_pairs:
        exec_t = snapshot.get_total_exec_time(jid, mid)
        weight = snapshot.visible_jobs[jid].weight
        score = weight / max(1e-3, exec_t)
        if score > best_score:
            best_score = score
            best_pair = (jid, mid)
    return best_pair


BASELINE_RULES: Dict[str, RuleFn] = {
    "WEDD_ECT": rule_wedd_ect,
    "ATCS": rule_atcs,
    "WMDD_SPT": rule_wmdd_spt,
    "MIN_SDST": rule_min_sdst_urgency,
    "BD_RECOVERY": rule_breakdown_recovery,
    "LOAD_BAL": rule_load_balance,
    "SPT_TOTAL": rule_spt_total,
    "WSPT_SETUP": rule_wspt_setup,
}


def get_baseline_rule_list() -> List[Tuple[str, RuleFn]]:
    """Return ordered list of (rule_name, rule_fn) pairs for DRL action indexing."""
    return list(BASELINE_RULES.items())
