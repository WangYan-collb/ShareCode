from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class MVSLAction:
    speed_limit_kmh: float
    target_gap_m: float
    control_start_m: float
    control_end_m: float
    time_headway_s: float


class CongestionDetector:
    """Persistent congestion trigger for realistic VSL activation."""

    def __init__(
        self,
        density_threshold=27.0,
        release_density=24.0,
        queue_threshold_m=5.0,
        low_speed_threshold_mps=15.0,
        persistence_steps=2,
    ):
        self.density_threshold = density_threshold
        self.release_density = release_density
        self.queue_threshold_m = queue_threshold_m
        self.low_speed_threshold_mps = low_speed_threshold_mps
        self.persistence_steps = persistence_steps
        self.risk_count = 0
        self.active = False

    def reset(self):
        self.risk_count = 0
        self.active = False

    def update(self, density, speed_mps, queue_length_m, tit=0.0, tet=0.0):
        density_risk = density >= self.density_threshold
        queue_risk = queue_length_m >= self.queue_threshold_m
        speed_risk = speed_mps <= self.low_speed_threshold_mps and density >= self.release_density
        safety_risk = tit > 0.0 or tet > 0.0
        risk = density_risk or queue_risk or speed_risk or safety_risk

        if risk:
            self.risk_count += 1
        else:
            self.risk_count = 0

        if self.risk_count >= self.persistence_steps:
            self.active = True
        elif self.active and density <= self.release_density and queue_length_m < self.queue_threshold_m:
            self.active = False

        return self.active


def _linear(raw, low, high):
    return low + float(np.clip(raw, 0.0, 1.0)) * (high - low)


def map_mvsl_action(
    raw_action: Sequence[float],
    reference_speed_mps: float,
    min_speed_kmh=60.0,
    max_speed_kmh=110.0,
    min_time_headway_s=1.2,
    max_time_headway_s=2.0,
    standstill_gap_m=2.0,
    vehicle_length_m=4.5,
    min_gap_m=20.0,
    max_gap_m=100.0,
    min_control_start_m=300.0,
    max_control_end_m=1600.0,
    min_control_length_m=1200.0,
):
    if len(raw_action) < 4:
        raise ValueError("MVSL action must have 4 dimensions: speed, gap, start, end")

    speed_limit_kmh = _linear(raw_action[0], min_speed_kmh, max_speed_kmh)
    time_headway_s = _linear(raw_action[1], min_time_headway_s, max_time_headway_s)
    target_gap_m = reference_speed_mps * time_headway_s + standstill_gap_m + vehicle_length_m
    target_gap_m = float(np.clip(target_gap_m, min_gap_m, max_gap_m))

    p1 = _linear(raw_action[2], min_control_start_m, max_control_end_m)
    p2 = _linear(raw_action[3], min_control_start_m, max_control_end_m)
    control_start_m = min(p1, p2)
    control_end_m = max(p1, p2)
    if control_end_m - control_start_m < min_control_length_m:
        control_end_m = min(max_control_end_m, control_start_m + min_control_length_m)
        control_start_m = max(min_control_start_m, control_end_m - min_control_length_m)

    return MVSLAction(
        speed_limit_kmh=speed_limit_kmh,
        target_gap_m=target_gap_m,
        control_start_m=float(control_start_m),
        control_end_m=float(control_end_m),
        time_headway_s=time_headway_s,
    )


def raw_gap_action_for_target(
    target_gap_m,
    reference_speed_mps,
    min_time_headway_s=1.2,
    max_time_headway_s=2.0,
    standstill_gap_m=2.0,
    vehicle_length_m=4.5,
):
    """Approximate normalized gap action for a target meter gap.

    This is useful for paper-style sensitivity tests where the longitudinal
    search gap is fixed to candidates such as 5, 10, 15, 20, 25, and 30 m.
    """
    if reference_speed_mps <= 0:
        return 0.0
    headway = (target_gap_m - standstill_gap_m - vehicle_length_m) / reference_speed_mps
    return float(np.clip((headway - min_time_headway_s) / (max_time_headway_s - min_time_headway_s), 0.0, 1.0))
