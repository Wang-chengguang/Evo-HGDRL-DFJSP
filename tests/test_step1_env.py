"""Comprehensive verification suite for Step 1: DFJSP-CD Environment, Verifier, Rules & Graph Builder.

Runnable via either:
    python tests/test_step1_env.py
or:
    pytest -v tests/test_step1_env.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import (
    BASELINE_RULES,
    BreakdownEvent,
    DFJSPCDInstance,
    DFJSPCDSimulator,
    HeteroGraphBuilder,
    JobSpec,
    generate_benchmark_suite,
    generate_synthetic_instance,
    parse_fjs_text_as_dynamic,
)


SAMPLE_FJS_TEXT = """\
4 3 2
3 2 1 5 2 8 2 2 6 3 4 2 1 7 3 9
2 2 1 6 3 5 2 2 7 3 6
3 1 2 9 2 1 4 3 7 2 1 5 2 6
2 2 1 8 2 5 2 2 4 3 7
"""


class TestStep1DFJSPCD(unittest.TestCase):
    def test_reproducibility(self):
        inst1 = generate_synthetic_instance(m_num=8, initial_jobs=5, new_insert=10, seed=123)
        inst2 = generate_synthetic_instance(m_num=8, initial_jobs=5, new_insert=10, seed=123)
        self.assertEqual(inst1.jobs, inst2.jobs)
        self.assertEqual(inst1.breakdowns, inst2.breakdowns)
        np.testing.assert_array_equal(inst1.sdst, inst2.sdst)

        # Verify cumulative Poisson arrival monotonicity for dynamic jobs
        dyn_arrivals = [j.arrival_time for j in inst1.jobs[5:]]
        self.assertEqual(dyn_arrivals, sorted(dyn_arrivals))
        self.assertGreater(dyn_arrivals[-1], 0.0)

    def test_strict_causality(self):
        """Future jobs (arrival_time > now) must never appear in snapshot or graph."""
        inst = generate_synthetic_instance(
            m_num=5, initial_jobs=2, new_insert=5, e_ave=80.0, enable_breakdowns=True, seed=7
        )
        sim = DFJSPCDSimulator(inst)
        gb = HeteroGraphBuilder()
        snap = sim.reset()

        steps = 0
        while not sim.done:
            # Every visible job must have arrived by snap.now
            for jid, jv in snap.visible_jobs.items():
                self.assertLessEqual(
                    jv.arrival_time,
                    snap.now + 1e-9,
                    f"Causality violated: Job {jid} with A_i={jv.arrival_time} visible at t={snap.now}",
                )
            # Every feasible pair must involve an arrived job and an IDLE machine
            for jid, mid in snap.feasible_pairs:
                self.assertIn(jid, snap.visible_jobs)
                self.assertEqual(snap.machines[mid].status, "IDLE")
            # Graph must only contain arrived operations
            g = gb.build(snap)
            for (jid, _op_idx) in g.op_index_map:
                self.assertLessEqual(inst.jobs[jid].arrival_time, snap.now + 1e-9)

            snap, _, _ = sim.step_rule(BASELINE_RULES["ATCS"])
            steps += 1

        self.assertGreaterEqual(steps, inst.total_ops)
        rep = sim.verify_schedule()
        self.assertTrue(rep.is_valid, f"Hard-constraint violations: {rep.violations}")
        self.assertEqual(rep.hcer, 0.0)

    def test_exact_sdst_and_breakdown_interruption(self):
        """Craft a deterministic scenario where breakdown interrupts a running op and SDST applies."""
        sdst = np.zeros((2, 2, 2), dtype=np.float64)
        sdst[0, 0, 1] = 5.0
        sdst[0, 1, 0] = 7.0
        sdst[1, 0, 1] = 4.0
        sdst[1, 1, 0] = 6.0

        jobs = [
            JobSpec(job_id=0, arrival_time=0.0, due_date=30.0, weight=2.0, family=0, ops=({0: 10.0, 1: 12.0},)),
            JobSpec(job_id=1, arrival_time=0.0, due_date=25.0, weight=1.0, family=1, ops=({0: 8.0, 1: 10.0},)),
            JobSpec(job_id=2, arrival_time=12.0, due_date=40.0, weight=3.0, family=1, ops=({0: 6.0},)),
        ]
        # Machine 0 breaks down at t=4.0 for 10.0 time units (interrupting any op started at t=0 on M0!)
        breakdowns = [BreakdownEvent(event_id=0, machine_id=0, start_time=4.0, duration=10.0)]
        inst = DFJSPCDInstance(
            instance_id="det_bd_sdst", m_num=2, num_families=2, jobs=jobs, sdst=sdst, breakdowns=breakdowns
        )

        for policy in ("requeue_repeat", "requeue_resume"):
            sim = DFJSPCDSimulator(inst, breakdown_policy=policy)
            sim.reset()
            # Force Job 0 onto Machine 0 at t=0 -> will be interrupted at t=4.0
            sim.step_pair(0, 0)
            # Dispatch remaining operations via BD_RECOVERY
            while not sim.done:
                sim.step_rule(BASELINE_RULES["BD_RECOVERY"])

            self.assertGreaterEqual(sim.breakdown_interruptions, 1, f"Expected interruption under {policy}")
            rep = sim.verify_schedule()
            self.assertTrue(rep.is_valid, f"[{policy}] Violations: {rep.violations}")
            self.assertEqual(rep.hcer, 0.0)

    def test_all_baseline_rules_zero_hcer_across_scales(self):
        """All 8 baseline rules must achieve HCER = 0% across small, medium, and large DFJSP-CD suites."""
        for scale, dist in [("small", "heavy"), ("medium", "medium"), ("large", "heavy")]:
            suite = generate_benchmark_suite(scale=scale, num_instances=2, base_seed=500, disturbance_level=dist)
            for inst in suite:
                for rname, rfn in BASELINE_RULES.items():
                    sim = DFJSPCDSimulator(inst, breakdown_policy="requeue_repeat")
                    sim.reset()
                    while not sim.done:
                        sim.step_rule(rfn)
                    rep = sim.verify_schedule()
                    self.assertTrue(
                        rep.is_valid,
                        f"[{scale}/{dist}/{inst.instance_id}/{rname}] Violations: {rep.violations[:3]}",
                    )
                    self.assertEqual(rep.hcer, 0.0)
                    objs = sim.get_final_objectives()
                    self.assertGreater(objs["makespan"], 0.0)
                    self.assertGreaterEqual(objs["twt"], 0.0)

    def test_fjs_parser_and_dynamic_conversion(self):
        inst = parse_fjs_text_as_dynamic(
            SAMPLE_FJS_TEXT,
            instance_id="sample_mk",
            initial_ratio=0.5,
            e_ave=15.0,
            enable_breakdowns=True,
            mtbf=25.0,
            mttr_range=(5.0, 10.0),
            seed=99,
        )
        self.assertEqual(inst.j_num, 4)
        self.assertEqual(inst.m_num, 3)
        self.assertEqual(inst.total_ops, 10)

        sim = DFJSPCDSimulator(inst)
        sim.reset()
        while not sim.done:
            sim.step_rule(BASELINE_RULES["WEDD_ECT"])
        rep = sim.verify_schedule()
        self.assertTrue(rep.is_valid, f"FJS dynamic violations: {rep.violations}")
        self.assertEqual(rep.hcer, 0.0)

    def test_hetero_graph_builder_size_agnostic_and_finite(self):
        gb = HeteroGraphBuilder()
        for m_num, n_init, n_new in [(5, 4, 6), (10, 8, 12), (20, 10, 20)]:
            inst = generate_synthetic_instance(
                m_num=m_num, initial_jobs=n_init, new_insert=n_new, seed=m_num * 11
            )
            sim = DFJSPCDSimulator(inst)
            snap = sim.reset()
            for _ in range(10):
                if sim.done:
                    break
                g = gb.build(snap)
                self.assertEqual(g.op_features.shape[1], HeteroGraphBuilder.OP_FEAT_DIM)
                self.assertEqual(g.machine_features.shape, (m_num, HeteroGraphBuilder.MACHINE_FEAT_DIM))
                self.assertEqual(g.om_edge_attr.shape[1], HeteroGraphBuilder.OM_EDGE_DIM)
                self.assertEqual(g.global_features.shape, (HeteroGraphBuilder.GLOBAL_FEAT_DIM,))
                self.assertTrue(np.all(np.isfinite(g.op_features)))
                self.assertTrue(np.all(np.isfinite(g.machine_features)))
                self.assertTrue(np.all(np.isfinite(g.om_edge_attr)))
                self.assertTrue(np.all(np.isfinite(g.global_features)))
                snap, _, _ = sim.step_rule(BASELINE_RULES["ATCS"])

    def test_invalid_action_rejected(self):
        inst = generate_synthetic_instance(m_num=5, initial_jobs=3, new_insert=5, seed=1)
        sim = DFJSPCDSimulator(inst)
        sim.reset()
        # Try dispatching a not-yet-arrived job (job_id=7)
        with self.assertRaises(ValueError):
            sim.step_pair(7, 0)
        self.assertEqual(sim.invalid_action_attempts, 1)


def run_baseline_benchmark():
    """Quick smoke benchmark comparing all 8 baseline rules on a medium DFJSP-CD suite."""
    print("\n=== Step 1 Smoke Benchmark (Medium DFJSP-CD, 10 instances, m=10, Ni=10, Na=20) ===")
    suite = generate_benchmark_suite(scale="medium", num_instances=10, base_seed=2026, disturbance_level="medium")
    header = f"{'Rule':<14} | {'Mean TWT':>10} | {'Mean Cmax':>10} | {'Mean Setup':>10} | {'HCER':>7} | {'ms/ep':>8}"
    print(header)
    print("-" * len(header))

    for rname, rfn in BASELINE_RULES.items():
        twts, cmaxs, setups, hcers = [], [], [], []
        t0 = time.perf_counter()
        for inst in suite:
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
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(suite)
        print(
            f"{rname:<14} | {np.mean(twts):>10.2f} | {np.mean(cmaxs):>10.2f} | "
            f"{np.mean(setups):>10.2f} | {np.mean(hcers)*100:>6.2f}% | {elapsed_ms:>7.2f}"
        )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestStep1DFJSPCD)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        run_baseline_benchmark()
    else:
        sys.exit(1)
