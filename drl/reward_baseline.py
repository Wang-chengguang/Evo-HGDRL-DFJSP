"""Pluggable reward functions for DFJSP-CD.

Every reward function (both Step 2 baselines and Step 3 LLM-evolved rewards)
follows the unified contract:
    compute_reward(
        prev_metrics: ScheduleMetrics,
        curr_metrics: ScheduleMetrics,
        step_info: dict,
        done: bool,
        final_objs: Optional[Dict[str, float]],
    ) -> float
"""

from __future__ import annotations

from typing import Callable, Dict, Optional
import numpy as np

from env.des_simulator import ScheduleMetrics

RewardFn = Callable[
    [ScheduleMetrics, ScheduleMetrics, dict, bool, Optional[Dict[str, float]]],
    float,
]


def handcrafted_dense_reward(
    prev_metrics: ScheduleMetrics,
    curr_metrics: ScheduleMetrics,
    step_info: dict,
    done: bool,
    final_objs: Optional[Dict[str, float]] = None,
) -> float:
    """Clean handcrafted dense + terminal reward baseline for DFJSP-CD (TWT minimization).

    Serves as:
      - Step 2 baseline reward for HGAT-PPO
      - Step 4 ablation baseline (`w/o Reward-Evo`)
    """
    # 1. Step-wise estimated weighted tardiness change (clipped against exogenous arrival shocks)
    delta_est_twt = prev_metrics.estimated_twt_visible - curr_metrics.estimated_twt_visible
    r_tard = float(np.clip(delta_est_twt / 50.0, -2.0, 2.0))

    # 2. Setup time penalty (encourages SDST awareness)
    setup_t = float(step_info.get("setup_time", 0.0))
    r_setup = -0.02 * setup_t

    # 3. Utilization balance shaping
    delta_util = curr_metrics.avg_utilization - prev_metrics.avg_utilization
    r_util = 0.3 * delta_util - 0.1 * (curr_metrics.util_std - prev_metrics.util_std)

    # 4. Breakdown recovery bonus when immediately re-dispatching an affected op
    r_bd = 0.1 * float(step_info.get("job_weight", 1.0)) if step_info.get("was_breakdown_affected", False) else 0.0

    reward = r_tard + r_setup + r_util + r_bd

    # 5. Terminal exact TWT anchor
    if done and final_objs is not None:
        twt = float(final_objs.get("twt", 0.0))
        reward += -twt / 100.0

    return float(reward)


def sparse_terminal_reward(
    prev_metrics: ScheduleMetrics,
    curr_metrics: ScheduleMetrics,
    step_info: dict,
    done: bool,
    final_objs: Optional[Dict[str, float]] = None,
) -> float:
    """Pure sparse terminal reward: -TWT / 100 at episode end, 0 otherwise."""
    if done and final_objs is not None:
        return float(-final_objs.get("twt", 0.0) / 100.0)
    return 0.0
