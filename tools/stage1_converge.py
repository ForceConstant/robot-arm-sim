#!/usr/bin/env python3
"""Stage 1 fixed-pose convergence primitive (pure, deterministic, no arm motion).

Given a measured piece-centre error in the board plane and a fixed camera-to-jaw
offset, produce a sequence of bounded corrections.  Every step commands the
*target* residual, never the measured pose: following measured joints is what
made shoulder_lift ratchet ~19 deg in earlier work.  Final small corrections use
overshoot-then-return so servo deadband (2-4.4 deg) cannot leave a standing
error.

This module is deliberately free of chess_sim / mujoco / cv2 / HTTP imports so
its regression test can run anywhere.  The production caller supplies the
per-iteration detection through ``run(measure_fn, ...)``.

Gate (declared before any qualification run): final |error| <= 3.0 mm, within
at most 6 iterations, no settled-step error increase, no more than one
overshoot excursion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

#: Pre-declared acceptance gate for stage 1 (not tuned after measurement).
FINAL_GATE_MM = 3.0
MAX_ITERATIONS = 6
DEADBAND_MM = 4.0          # board-mm equivalent of the 2-4.4 deg servo deadband
OVERSHOOT_MM = 6.0         # deliberate excursion past target for the last step
MAX_STEP_MM = 25.0
GAIN = 0.7

Measure = Callable[[], tuple[float, float] | None]


@dataclass(frozen=True)
class Step:
    index: int
    measured_error_mm: tuple[float, float]
    distance_mm: float
    commanded_correction_mm: tuple[float, float]
    note: str = ""


def _norm(xy: tuple[float, float]) -> float:
    return math.hypot(float(xy[0]), float(xy[1]))


def plan_correction(error_mm: tuple[float, float], *, last: bool = False,
                    gain: float = GAIN, max_step_mm: float = MAX_STEP_MM,
                    deadband_mm: float = DEADBAND_MM,
                    overshoot_mm: float = OVERSHOOT_MM) -> tuple[float, float]:
    """Bounded correction toward zero; overshoot-then-return on the last step.

    Input ``error_mm`` is (target - measured tip) in board coordinates.  The
    returned vector is the board-frame delta to command.  For the final small
    error we command past zero by ``overshoot_mm``, then the caller's next
    measurement confirms the return through the deadband.
    """
    ex, ey = float(error_mm[0]), float(error_mm[1])
    dist = _norm((ex, ey))
    if dist <= 1e-9:
        return (0.0, 0.0)
    scale = min(gain * dist, max_step_mm) / dist
    dx, dy = ex * scale, ey * scale
    if last and dist <= deadband_mm:
        extra = min(overshoot_mm, max_step_mm) / dist
        dx, dy = ex * scale + ex * extra, ey * scale + ey * extra
    return (dx, dy)


def run(measure: Measure, *, gate_mm: float = FINAL_GATE_MM,
        max_iterations: int = MAX_ITERATIONS,
        gain: float = GAIN, max_step_mm: float = MAX_STEP_MM,
        deadband_mm: float = DEADBAND_MM,
        overshoot_mm: float = OVERSHOOT_MM,
        apply_fn: Callable[[tuple[float, float]], None] | None = None
        ) -> dict:
    """Detect -> command a bounded correction -> re-detect, with a hard cap.

    ``measure`` returns board-plane error (target - tip) each call, or None to
    signal lost detection.  ``apply_fn`` is the caller's motion primitive; when
    omitted the model assumes the commanded correction lands exactly (used by
    the pure regression test and by dry-run planning).

    Stop rules (first hit wins):
      1. detection returns None -> ``lost``
      2. |error| <= gate_mm -> ``converged``
      3. a settled step gets worse than the previous settled step -> ``stalled``
      4. iteration cap -> ``cap``
    One deliberate overshoot excursion is allowed and is not counted as a
    stall; the following return to the gate is required.
    """
    history: list[Step] = []
    before = None
    overshoots = 0
    last_error = None
    for index in range(max_iterations + 1):
        error = measure()
        if error is None:
            return {"status": "lost", "iterations": index, "history": history,
                    "final_error_mm": None, "overshoots": overshoots}
        error = (float(error[0]), float(error[1]))
        distance = _norm(error)
        if before is None:
            before = distance
        if distance <= gate_mm:
            return {"status": "converged", "iterations": index,
                    "history": history, "final_error_mm": distance,
                    "before_mm": before, "overshoots": overshoots}
        if index == max_iterations:
            return {"status": "cap", "iterations": index, "history": history,
                    "final_error_mm": distance, "before_mm": before,
                    "overshoots": overshoots}
        last = distance <= deadband_mm
        correction = plan_correction(error, last=last, gain=gain,
                                     max_step_mm=max_step_mm,
                                     deadband_mm=deadband_mm,
                                     overshoot_mm=overshoot_mm)
        if last:
            overshoots += 1
        history.append(Step(index, error, distance, correction,
                            "overshoot" if last else "bounded"))
        # A settled correction that makes the error worse means the servo is
        # not following commands (deadband / jam): stop instead of grinding.
        # This check uses the POST-correction residual, so one overshoot
        # excursion is expected and excluded from the stall rule.
        if apply_fn is not None:
            apply_fn(correction)
            after = measure()
            if after is None:
                return {"status": "lost", "iterations": index + 1,
                        "history": history, "final_error_mm": None,
                        "overshoots": overshoots}
            after_distance = _norm((float(after[0]), float(after[1])))
            if (not last and after_distance >= distance - 1e-6):
                return {"status": "stalled", "iterations": index + 1,
                        "history": history, "final_error_mm": after_distance,
                        "before_mm": before, "overshoots": overshoots}
        last_error = distance
    return {"status": "cap", "iterations": max_iterations, "history": history,
            "final_error_mm": last_error, "before_mm": before,
            "overshoots": overshoots}
