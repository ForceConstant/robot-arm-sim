#!/usr/bin/env python3
"""Stage 1 height-dependent camera-to-jaw offset model (pure, deterministic).

At the fixed approach pose the board-mm offset O = (jaw tip xy - PnP gaze xy)
is not constant: every /move rel leg sags ~4-5 mm, and O_x shifts ~+4-8 mm over
a 20 mm drop.  This module interpolates O from measured samples at several tip
heights and exposes a bounded correction planner using the current O(z).

No chess_sim / mujoco / cv2 / HTTP imports; regression-testable anywhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

FINAL_GATE_MM = 3.0
MAX_ITERATIONS = 6
GAIN = 1.0
MAX_STEP_MM = 25.0
DEADBAND_MM = 4.0
OVERSHOOT_MM = 6.0
Z_DRIFT_STOP_MM = 25.0
MAX_SAG_PER_LEG_MM = 12.0


@dataclass(frozen=True)
class Sample:
    z_mm: float
    offset_mm: tuple[float, float]
    rms_px: float
    ids: int


class HeightOffsetModel:
    """Piecewise-linear O(z) from gate-passing samples, clamped outside range."""

    def __init__(self, samples: Sequence[Sample]) -> None:
        if len(samples) < 2:
            raise ValueError('need at least two offset samples')
        self.samples = sorted(samples, key=lambda s: s.z_mm)

    def at(self, z_mm: float) -> tuple[float, float]:
        s = self.samples
        if z_mm <= s[0].z_mm:
            return s[0].offset_mm
        if z_mm >= s[-1].z_mm:
            return s[-1].offset_mm
        for lo, hi in zip(s, s[1:]):
            if lo.z_mm <= z_mm <= hi.z_mm:
                t = (z_mm - lo.z_mm) / (hi.z_mm - lo.z_mm)
                return (lo.offset_mm[0] + t * (hi.offset_mm[0] - lo.offset_mm[0]),
                        lo.offset_mm[1] + t * (hi.offset_mm[1] - lo.offset_mm[1]))
        return s[-1].offset_mm

    def corridor(self) -> tuple[float, float]:
        return (self.samples[0].z_mm, self.samples[-1].z_mm)


def plan_correction(gaze_mm: Sequence[float], target_mm: Sequence[float],
                    offset: Sequence[float], *, last: bool = False,
                    gain: float = GAIN, max_step_mm: float = MAX_STEP_MM,
                    deadband_mm: float = DEADBAND_MM,
                    overshoot_mm: float = OVERSHOOT_MM
                    ) -> tuple[float, float]:
    """Board-frame delta to move the gaze toward (target - O(z)).

    ``error = (target - O) - gaze``; command the bounded residual (target),
    never a measured joint pose.  Final deadband-sized errors overshoot once.
    """
    desired = (float(target_mm[0]) - offset[0],
               float(target_mm[1]) - offset[1])
    ex = desired[0] - float(gaze_mm[0])
    ey = desired[1] - float(gaze_mm[1])
    dist = math.hypot(ex, ey)
    if dist <= 1e-9:
        return (0.0, 0.0)
    scale = min(gain * dist, max_step_mm) / dist
    dx, dy = ex * scale, ey * scale
    if last and dist <= deadband_mm:
        extra = min(overshoot_mm, max_step_mm) / dist
        dx, dy = ex * scale + ex * extra, ey * scale + ey * extra
    return (dx, dy)
