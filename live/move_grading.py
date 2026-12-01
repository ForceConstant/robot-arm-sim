"""Grade a move leg on what it achieved, not only on what it solved.

Task 27 (2026-11-30).  The ``rel`` acceptance gate used to be the only check
on a relative leg, and it graded the IK solution:

    allowed = max(5.0, 0.6 * |delta|_mm)

For a 5 mm lift leg that budget is 5 mm - as large as the step - so a solution
that lands on the start pose, or below it, passes.  Stage 2 measured the
hardware consequence (``reports/stage2_physical_section7.md`` 7.2): commanded
``rel dz +5`` legs rose 0.7-1.8 mm and left the jaw 9.8-14.5 mm below its
pre-lift height.

This module holds the arithmetic that turns "solved" into "achieved":

* ``leg_tolerance``  - resolve the per-request tolerance, defaulting to the
  caller's legacy budget so an unmodified request behaves exactly as before.
* ``grade_leg``      - FK before/after in the commanded frame: achieved delta,
  residual, fraction of the command, ``within_goal``.
* ``min_fraction_error`` - the caller-declared refusal (``min_dz_frac``) that
  turns "went down" or "did not move" from a pass into an error.

Pure maths, no bridge and no MuJoCo, so the acceptance rule is testable without
the simulator.  Nothing here changes a motion limit: limits, the wrist window,
keep-in, take-up and 409s are decided in ``app._execute_target`` as before.
"""
from __future__ import annotations

import math

AXES = ("x", "y", "z")


def _positive(name: str, value) -> float:
    """A tolerance must be a positive number of mm/deg (ValueError -> 400)."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be > 0, got {number}")
    return number


def leg_tolerance(body: dict, *, legacy_mm: float,
                  legacy_deg: float = 3.0) -> tuple[float, float, bool]:
    """Resolve ``(tolerance_mm, tolerance_deg, explicit)`` for one move.

    With neither key in the request the caller's legacy budget is returned
    unchanged, so existing callers keep today's acceptance exactly.  A caller
    that cares about a small step passes ``tolerance_mm`` smaller than that
    step; the same number then also grades the achieved leg in the report.
    """
    tol_mm = body.get("tolerance_mm")
    tol_deg = body.get("tolerance_deg")
    explicit = tol_mm is not None or tol_deg is not None
    mm = float(legacy_mm) if tol_mm is None else _positive("tolerance_mm", tol_mm)
    deg = (float(legacy_deg) if tol_deg is None
           else _positive("tolerance_deg", tol_deg))
    return mm, deg, explicit


def min_dz_frac(body: dict) -> float | None:
    """The caller's declared minimum achieved fraction of a commanded dz."""
    value = body.get("min_dz_frac")
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"min_dz_frac must be a number, got {value!r}") from exc
    if not math.isfinite(number) or not 0.0 < number <= 1.0:
        raise ValueError(f"min_dz_frac must be in (0, 1], got {number}")
    return number


def _round3(values) -> list[float]:
    return [round(float(v), 3) for v in values]


def grade_leg(commanded_mm, before_mm, after_mm,
              tolerance_mm: float) -> dict:
    """Achieved-vs-commanded for one leg, all positions in the commanded frame.

    ``commanded_mm`` is the delta the caller asked for (dx, dy, dz), not the
    solver's landing point, so the residual includes both the IK miss and the
    servo shortfall.  ``frac_of_command`` is the projection of the achieved
    delta onto the command: 1.0 is exactly on, 0.0 is no motion along it, and a
    negative value is motion against the command.
    """
    commanded = [float(v) for v in commanded_mm]
    before = [float(v) for v in before_mm]
    after = [float(v) for v in after_mm]
    achieved = [after[i] - before[i] for i in range(3)]
    residual = [achieved[i] - commanded[i] for i in range(3)]
    error = math.sqrt(sum(v * v for v in residual))
    norm = math.sqrt(sum(v * v for v in commanded))
    frac = (None if norm <= 1e-9
            else sum(achieved[i] * commanded[i] for i in range(3)) / (norm * norm))
    return {
        "commanded_mm": _round3(commanded),
        "achieved_mm": _round3(achieved),
        "residual_mm": _round3(residual),
        "error_mm": round(error, 2),
        "tolerance_mm": round(float(tolerance_mm), 2),
        "within_goal": bool(error <= float(tolerance_mm)),
        "frac_of_command": None if frac is None else round(frac, 3),
        "before_mm": _round3(before),
        "after_mm": _round3(after),
    }


def min_fraction_error(report: dict, min_dz_frac_value: float | None) -> str | None:
    """Why this leg failed its commanded dz fraction, or None if it passed.

    Signed on purpose: a ``+5`` command achieved at ``-3`` is -0.6, and a leg
    that did not move is 0.0 - both are failures, which is the whole point.
    """
    if min_dz_frac_value is None:
        return None
    commanded_dz = float(report["commanded_mm"][2])
    if abs(commanded_dz) <= 1e-9:
        return None                      # no vertical command to grade
    achieved_dz = float(report["achieved_mm"][2])
    frac = achieved_dz / commanded_dz
    if frac >= float(min_dz_frac_value):
        return None
    return (f"leg achieved {frac * 100.0:.0f}% of the commanded dz "
            f"({achieved_dz:+.2f} of {commanded_dz:+.2f} mm), below "
            f"min_dz_frac {float(min_dz_frac_value):.2f}")


#: Overshoot limit applied to a *downward* leg when the caller declares a
#: tolerance but no explicit ``max_dz_frac``.  Measured 2026-11-30 from the #26c
#: descent: every downward rel dz leg overshot by 1.38x to 1.76x (commanded -5.1
#: to -7.8 mm, achieved -7.9 to -12.6 mm).  A descent driven on commanded dz
#: therefore drives into the board, so the limit is on by default for that
#: direction rather than opt-in.
DESCENT_OVERSHOOT_MAX = 1.25


def max_dz_frac(body: dict) -> float | None:
    """The caller's declared maximum achieved fraction of a commanded dz."""
    value = body.get("max_dz_frac")
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_dz_frac must be a number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 1.0:
        raise ValueError(f"max_dz_frac must be > 1, got {number}")
    return number


def max_fraction_error(report: dict, max_dz_frac_value: float | None,
                       *, explicit_tolerance: bool = False) -> str | None:
    """Why this leg overshot its commanded dz, or None if it did not.

    ``min_dz_frac`` guards the shortfall: a leg that did not go up enough.  It
    says nothing about a leg that went too far, and for a descent that is the
    dangerous direction - overshoot is travel into the board.

    Resolution order:

    1. ``max_dz_frac`` in the request, when given, is the limit;
    2. otherwise a caller that declared its own ``tolerance_mm``/``tolerance_deg``
       gets :data:`DESCENT_OVERSHOOT_MAX` on a *downward* leg, because it is
       grading that leg seriously;
    3. otherwise nothing changes - a legacy request behaves exactly as before.

    Two under-1 limits are accepted without complaint: a leg that stopped short
    is caught by ``min_dz_frac``, and reporting both would be double-charging.

    **A trim is not a graded step.**  When the commanded dz is smaller than the
    caller's own tolerance the leg is a fine correction, and a ratio against it
    measures deadband rather than obedience: measured 2026-12-01, an aim_point
    correction commanding -0.12 mm achieved -2.54 mm, a 2098% "overshoot" that is
    really 2.4 mm of take-up.  Refusing that stopped every aim correction in the
    loop, so a ratio check is skipped when the command is inside the tolerance.
    """
    commanded_dz = float(report["commanded_mm"][2])
    if abs(commanded_dz) <= 1e-9:
        return None                      # no vertical command to grade
    tol = float(report.get("tolerance_mm") or 0.0)
    if abs(commanded_dz) < max(tol, 1e-9):
        return None                      # a trim, not a graded step
    limit = max_dz_frac_value
    if limit is None:
        if not explicit_tolerance or commanded_dz >= 0.0:
            return None
        limit = DESCENT_OVERSHOOT_MAX
    achieved_dz = float(report["achieved_mm"][2])
    frac = achieved_dz / commanded_dz
    if frac <= float(limit):
        return None
    direction = "descent" if commanded_dz < 0.0 else "lift"
    return (f"leg overshot the commanded {direction}: achieved "
            f"{frac * 100.0:.0f}% of {commanded_dz:+.2f} mm "
            f"({achieved_dz:+.2f} mm), above max_dz_frac {float(limit):.2f}")
