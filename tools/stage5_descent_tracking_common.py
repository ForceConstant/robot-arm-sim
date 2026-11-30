"""Stage 5 - descent tracking: pure logic, no simulator, no EGL.

The whole experiment harness lives in ``stage5_descent_tracking``; this module
holds the parts that must be provable without a renderer:

* :func:`geometric_ladder` - the commanded descent ladder (proportionally finer
  near the bottom, where the millimetres matter).
* :func:`pitch_trend` - the monotonic-pitch / index-slip detector.  Lattice pitch
  in pixels is ``f * 28 / camera_height``, so it must *rise* as the camera comes
  down.  A ~2x departure from that prediction is an index slip (the lattice fit
  locked onto every other line), and it is reported, never smoothed over.
* :func:`stop_rule` - the closed-loop stop / abort decision.
* :func:`next_command_z` and :func:`under_drive` - the step bound and the guard
  that keeps the tip from being commanded into the board.
* :func:`stats` / :func:`fk_stop` - gate arithmetic and the FK-contrast replay.

Nothing here knows about square names, pieces or MuJoCo, so all of it is unit
testable (``tests/test_stage5_descent_tracking.py``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Two adjacent steps whose measured pitch ratio departs from the ratio predicted
#: by 1/range by this factor are an index slip (a real slip is ~2x, i.e. sqrt of
#: the whole ladder).  1.7 is far above lattice-fit noise (a few px on 80-160 px
#: pitch is <1.1x) and far below a genuine half-pitch lock.
SLIP_FACTOR = 1.7
#: Noise allowance when calling a height estimate "rising" while the arm descends.
RISE_TOL_MM = 0.25
#: The brief's 30 % between-step jump rule, with a commanded-move allowance so a
#: legitimate 6 mm step near the bottom (6 mm of 10 mm) cannot trip it falsely.
JUMP_FRACTION = 0.30
JUMP_ALLOWANCE_MM = 1.5


# ------------------------------------------------------------------ ladder
def geometric_ladder(top_mm: float, target_mm: float, n_steps: int = 14) -> list[float]:
    """Commanded tip heights from ``top_mm`` down to ``target_mm``.

    Geometric, not linear: each step is the same *fraction* of the current
    height, so the descent is proportionally finer near the board.  The first
    element is exactly ``top_mm`` and the last is exactly ``target_mm``.
    """
    if n_steps < 2:
        raise ValueError("n_steps must be >= 2")
    if not (target_mm > 0):
        raise ValueError("target_mm must be positive")
    if not (top_mm > target_mm):
        raise ValueError(f"top_mm ({top_mm}) must exceed target_mm ({target_mm})")
    ratio = (target_mm / top_mm) ** (1.0 / (n_steps - 1))
    ladder = [top_mm * ratio ** k for k in range(n_steps)]
    ladder[-1] = float(target_mm)
    return [float(z) for z in ladder]


def step_sizes(ladder: list[float]) -> list[float]:
    return [round(a - b, 4) for a, b in zip(ladder, ladder[1:])]


# ------------------------------------------------------------------ pitch trend
def predicted_pitch_ratio(h_prev_mm: float, h_cur_mm: float) -> float:
    """pitch ~ 1/range, so the expected |pitch| ratio is the inverse height ratio."""
    if h_prev_mm <= 0 or h_cur_mm <= 0:
        return float("nan")
    return float(h_prev_mm / h_cur_mm)


def pitch_trend(rows: list[dict]) -> dict:
    """Check lattice pitch against the 1/range law along a descent.

    ``rows`` is a list of dicts with ``h_cam_mm`` (true camera height) and
    ``pitch_px``.  Rows without a pitch are skipped and counted.  The sequence is
    sorted by decreasing true camera height first, so an IK-limited top step
    cannot be mistaken for a non-monotonic descent.
    """
    use = [r for r in rows if r.get("pitch_px") and r.get("h_cam_mm")]
    use.sort(key=lambda r: -float(r["h_cam_mm"]))
    steps, slips = [], []
    monotonic = True
    for a, b in zip(use, use[1:]):
        pa, pb = float(a["pitch_px"]), float(b["pitch_px"])
        ha, hb = float(a["h_cam_mm"]), float(b["h_cam_mm"])
        expected = predicted_pitch_ratio(ha, hb)
        observed = pb / pa
        ratio = observed / expected if expected > 0 else float("nan")
        # Non-decreasing is the requirement: two adjacent steps can quantise to
        # the same pitch (a 0.5 px histogram grid), which is not a decrease.
        if pb < pa:
            monotonic = False
        entry = {"from_h_cam_mm": round(ha, 3), "to_h_cam_mm": round(hb, 3),
                 "pitch_a_px": round(pa, 3), "pitch_b_px": round(pb, 3),
                 "expected_ratio": round(expected, 4),
                 "observed_ratio": round(observed, 4),
                 "slip_ratio": round(ratio, 4)}
        steps.append(entry)
        if ratio > SLIP_FACTOR or ratio < 1.0 / SLIP_FACTOR:
            slips.append(entry)
    return {
        "n_steps": len(use),
        "n_skipped": len(rows) - len(use),
        "monotonic": bool(monotonic),
        "n_slips": len(slips),
        "slips": slips,
        "steps": steps,
        "max_slip_ratio": round(max((abs(s["slip_ratio"] - 1.0) + 1.0 for s in steps),
                                    default=1.0), 4),
    }


# ------------------------------------------------------------------ stop rule
@dataclass
class StopDecision:
    action: str            # "stop" | "continue" | "abort"
    reason: str
    retry: bool = False
    confirmed: bool = True  # False when the target command was reached without
                            # the estimate ever agreeing that we are there


def stop_rule(est_tip_mm, target_mm: float, prev_est_mm=None,
              prev_cmd_mm=None, cmd_mm=None, misses: int = 0,
              max_misses: int = 2) -> StopDecision:
    """Decide what the closed loop does after measuring one step.

    Order matters: a missing estimate is a retry, not a descent; the target is
    checked before the jump detector so a correct stop can never be turned into
    an abort by the very step that proves it.
    """
    if est_tip_mm is None:
        if misses >= max_misses:
            return StopDecision("abort", f"no_estimate_after_{max_misses}_retries",
                                retry=False, confirmed=False)
        return StopDecision("continue", f"no_estimate_retry_{misses + 1}", retry=True,
                            confirmed=False)
    est = float(est_tip_mm)
    if est <= target_mm:
        return StopDecision("stop", "estimated_at_or_below_target")
    if prev_est_mm is None:
        return StopDecision("continue", "descend")
    prev = float(prev_est_mm)
    delta = est - prev
    if delta > RISE_TOL_MM:
        return StopDecision("abort", "estimate_rose_while_commanded_down", confirmed=False)
    allowed = JUMP_FRACTION * abs(prev)
    if prev_cmd_mm is not None and cmd_mm is not None:
        allowed = max(allowed, (float(prev_cmd_mm) - float(cmd_mm)) + JUMP_ALLOWANCE_MM)
    if abs(delta) > allowed:
        return StopDecision("abort", "estimate_jumped_more_than_30pct", confirmed=False)
    return StopDecision("continue", "descend")


# ------------------------------------------------------------------ step bound
def next_command_z(cur_z_mm: float, target_mm: float, max_step_mm: float = 6.0) -> float:
    """Next commanded tip height: a bounded step that never goes below target."""
    return float(max(target_mm, float(cur_z_mm) - float(max_step_mm)))


def under_drive(cmd_mm: float, target_mm: float, allowed_mm: float = 2.0) -> bool:
    """True when the command is within ``allowed_mm`` below the pickup target."""
    return (float(target_mm) - float(cmd_mm)) <= float(allowed_mm)


# ------------------------------------------------------------------ arithmetic
def stats(values, digits: int = 3) -> dict:
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) == 0:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}
    return {"n": int(len(v)),
            "p50": round(float(np.percentile(v, 50)), digits),
            "p95": round(float(np.percentile(v, 95)), digits),
            "max": round(float(np.max(np.abs(v))), digits),
            "mean": round(float(np.mean(v)), digits)}


def fk_stop(rows: list[dict], target_mm: float, key: str) -> dict | None:
    """Replay a measured descent with FK as the stopping signal.

    ``rows`` are the closed-loop steps in order; returns the first row whose
    ``key`` height is at or below target, i.e. where an FK-only descent would
    have stopped.  No extra rendering: FK is already recorded at every step.
    """
    for row in rows:
        value = row.get(key)
        if value is not None and float(value) <= float(target_mm):
            return row
    return None
