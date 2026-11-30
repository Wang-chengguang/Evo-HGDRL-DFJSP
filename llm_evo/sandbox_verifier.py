"""AST static safety checker and deterministic HCER=0% sandbox verifier for LLM-generated code."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.des_simulator import DFJSPCDSimulator, EnvSnapshot, ScheduleMetrics
from env.instance_gen import DFJSPCDInstance

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "requests",
    "urllib", "http", "ftplib", "ctypes", "pickle", "marshal", "importlib",
    "builtins", "io", "tempfile", "glob", "signal", "multiprocessing", "threading",
}

FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "open", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Strict whitelisted importer allowing ONLY `math` and `numpy` inside sandbox."""
    if name == "math":
        return math
    if name == "numpy":
        return np
    raise ImportError(f"Import of '{name}' is forbidden in sandbox")


SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def check_code_safety(code: str, required_fn_name: Optional[str] = None) -> Tuple[bool, str]:
    """Static AST security and structure validation."""
    if not code or not code.strip():
        return False, "Empty code"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    defined_fns = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS or root not in {"math", "numpy"}:
                    return False, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS or root not in {"math", "numpy"}:
                return False, f"Forbidden import-from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden call: {node.func.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return False, f"Forbidden dunder attribute access: {node.attr}"
        elif isinstance(node, ast.While):
            # Disallow unbounded `while True` loops
            if isinstance(node.test, ast.Constant) and node.test.value is True:
                return False, "Unbounded 'while True' loop is disallowed"
        elif isinstance(node, ast.FunctionDef):
            defined_fns.append(node.name)

    if required_fn_name and required_fn_name not in defined_fns:
        return False, f"Missing required function '{required_fn_name}'. Found: {defined_fns}"
    return True, "OK"


def compile_safe_function(code: str, fn_name: str) -> Callable:
    """Compile validated Python code in a restricted sandbox namespace."""
    ok, msg = check_code_safety(code, required_fn_name=fn_name)
    if not ok:
        raise ValueError(f"Safety check failed: {msg}")
    ns = {
        "__builtins__": SAFE_BUILTINS,
        "math": math,
        "np": np,
        "numpy": np,
    }
    exec(compile(code, "<llm_sandbox>", "exec"), ns, ns)
    fn = ns.get(fn_name)
    if not callable(fn):
        raise ValueError(f"'{fn_name}' is not callable")
    return fn


@dataclass
class RuleVerificationResult:
    """Complete verification + evaluation metrics for a candidate dispatching rule."""

    passed: bool
    name: str
    code: str
    fn: Optional[Callable[[EnvSnapshot], Tuple[int, int]]] = None
    error_msg: str = ""
    mean_twt: float = float("inf")
    std_twt: float = 0.0
    mean_cmax: float = float("inf")
    mean_setup: float = float("inf")
    mean_hcer: float = 1.0
    per_instance_twts: List[float] = field(default_factory=list)
    decision_signature: Tuple[Tuple[int, int], ...] = field(default_factory=tuple)
    avg_ms_per_ep: float = 0.0


def verify_rule_code(
    code: str,
    name: str,
    val_instances: Sequence[DFJSPCDInstance],
    probe_snapshots: Sequence[EnvSnapshot] = (),
    fn_name: str = "evolved_rule",
    breakdown_policy: str = "requeue_repeat",
    max_total_sec: float = 15.0,
) -> RuleVerificationResult:
    """Verify AST safety, runtime feasibility, HCER=0%, and compute performance + diversity signature."""
    try:
        fn = compile_safe_function(code, fn_name)
    except Exception as e:
        return RuleVerificationResult(passed=False, name=name, code=code, error_msg=str(e))

    twts, cmaxs, setups, hcers = [], [], [], []
    t_start = time.perf_counter()

    try:
        for inst in val_instances:
            sim = DFJSPCDSimulator(inst, breakdown_policy=breakdown_policy)
            snap = sim.reset()
            while not sim.done:
                if time.perf_counter() - t_start > max_total_sec:
                    raise TimeoutError(f"Rule exceeded time budget ({max_total_sec:.1f}s)")
                out = fn(snap)
                if not isinstance(out, (tuple, list)) or len(out) != 2:
                    raise TypeError(f"Rule must return (job_id, machine_id), got {type(out).__name__}")
                jid, mid = int(out[0]), int(out[1])
                snap, _, _ = sim.step_pair(jid, mid)

            rep = sim.verify_schedule()
            if not rep.is_valid or rep.hcer > 0.0:
                return RuleVerificationResult(
                    passed=False,
                    name=name,
                    code=code,
                    error_msg=f"HCER={rep.hcer:.4f} > 0: {rep.violations[:2]}",
                    mean_hcer=rep.hcer,
                )
            objs = sim.get_final_objectives()
            twts.append(objs["twt"])
            cmaxs.append(objs["makespan"])
            setups.append(objs["total_setup_time"])
            hcers.append(rep.hcer)

        # Compute decision signature on fixed multi-phase probe snapshots for complementarity measurement
        sig: List[Tuple[int, int]] = []
        for psnap in probe_snapshots:
            out = fn(psnap)
            jid, mid = int(out[0]), int(out[1])
            if (jid, mid) not in psnap.feasible_pairs:
                raise ValueError(f"Returned infeasible pair ({jid}, {mid}) on probe snapshot")
            sig.append((jid, mid))
    except Exception as e:
        return RuleVerificationResult(passed=False, name=name, code=code, error_msg=f"{type(e).__name__}: {e}")

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0 / max(1, len(val_instances))
    return RuleVerificationResult(
        passed=True,
        name=name,
        code=code,
        fn=fn,
        mean_twt=float(np.mean(twts)),
        std_twt=float(np.std(twts)),
        mean_cmax=float(np.mean(cmaxs)),
        mean_setup=float(np.mean(setups)),
        mean_hcer=float(np.mean(hcers)),
        per_instance_twts=twts,
        decision_signature=tuple(sig),
        avg_ms_per_ep=float(elapsed_ms),
    )


@dataclass
class RewardVerificationResult:
    """Sanity check output for an LLM-generated reward function."""

    passed: bool
    name: str
    code: str
    fn: Optional[Callable] = None
    error_msg: str = ""
    sample_min: float = 0.0
    sample_max: float = 0.0


def verify_reward_code(
    code: str,
    name: str,
    sample_transitions: Sequence[Tuple[ScheduleMetrics, ScheduleMetrics, dict, bool, Optional[Dict[str, float]]]],
    fn_name: str = "evolved_reward",
) -> RewardVerificationResult:
    """Verify AST safety, finite numeric returns, and bounded magnitude across sample transitions."""
    try:
        fn = compile_safe_function(code, fn_name)
    except Exception as e:
        return RewardVerificationResult(passed=False, name=name, code=code, error_msg=str(e))

    vals = []
    try:
        for prev_m, curr_m, step_info, done, final_objs in sample_transitions:
            r = fn(prev_m, curr_m, step_info, done, final_objs)
            if not isinstance(r, (int, float, np.floating, np.integer)):
                raise TypeError(f"Reward must return numeric float, got {type(r).__name__}")
            rf = float(r)
            if not math.isfinite(rf):
                raise ValueError(f"Non-finite reward value: {rf}")
            if abs(rf) > 1e4:
                raise ValueError(f"Reward magnitude too large ({rf}), risks PPO instability")
            vals.append(rf)

        # Sanity Check 1 (Terminal Monotonicity): reward MUST strictly decrease as final_objs['twt'] grows!
        # Prevents degenerate self-canceling terminal formulas such as `-final_twt / abs(-final_twt) == -1.0`.
        if sample_transitions:
            prev_m, curr_m, step_info, _, _ = sample_transitions[-1]
            from dataclasses import replace

            m_low = replace(curr_m, actual_twt_visible=50.0, estimated_twt_visible=50.0)
            m_high = replace(curr_m, actual_twt_visible=400.0, estimated_twt_visible=400.0)
            r_low = float(fn(prev_m, m_low, step_info, True, {"twt": 50.0, "makespan": 800.0, "total_setup_time": 200.0, "avg_utilization": 0.7}))
            r_high = float(fn(prev_m, m_high, step_info, True, {"twt": 400.0, "makespan": 800.0, "total_setup_time": 200.0, "avg_utilization": 0.7}))
            if not (r_low > r_high + 0.1):
                raise ValueError(
                    f"Degenerate terminal reward: r(TWT=50)={r_low:.3f} is not strictly greater than "
                    f"r(TWT=400)={r_high:.3f}. Terminal penalty must scale monotonically with final_objs['twt']!"
                )

        # Sanity Check 2 (Anti-Saturation): non-terminal step rewards should not saturate at identical clipped ceiling
        step_vals = vals[:-1] if len(vals) > 1 else vals
        if len(step_vals) >= 10:
            sat_frac = sum(1 for v in step_vals if abs(abs(v) - 5.0) < 1e-6) / len(step_vals)
            if sat_frac > 0.4:
                raise ValueError(
                    f"Step reward saturates at +/-5.0 on {sat_frac*100:.1f}% of steps; scale potential/deltas by /100.0!"
                )

        # Sanity Check 3 (Zero-Oscillation): worsening TWT 100->150 then recovering 150->100 must NOT yield free positive reward!
        if sample_transitions:
            prev_m, curr_m, step_info, _, _ = sample_transitions[len(sample_transitions) // 2]
            from dataclasses import replace

            m100 = replace(curr_m, actual_twt_visible=100.0, estimated_twt_visible=100.0)
            m150 = replace(curr_m, actual_twt_visible=150.0, estimated_twt_visible=150.0)
            zero_info = dict(step_info)
            zero_info["setup_time"] = 0.0
            r_up = float(fn(m100, m150, zero_info, False, None))
            r_dn = float(fn(m150, m100, zero_info, False, None))
            if r_up + r_dn > 0.05:
                raise ValueError(
                    f"Asymmetric oscillation exploit detected: r(100->150)+r(150->100)={r_up+r_dn:+.3f} > 0.05! "
                    f"Use symmetric PBRS/tanh shaping (never asymmetric clipping)."
                )
    except Exception as e:
        return RewardVerificationResult(passed=False, name=name, code=code, error_msg=f"{type(e).__name__}: {e}")

    return RewardVerificationResult(
        passed=True,
        name=name,
        code=code,
        fn=fn,
        sample_min=float(min(vals)) if vals else 0.0,
        sample_max=float(max(vals)) if vals else 0.0,
    )
