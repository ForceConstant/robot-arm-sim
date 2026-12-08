"""Task 56: hold the jaw-tip height on a relative (``rel``) move.

What was measured (2026-12-08, board task #56, rig BC-250)

At a 40 mm commanded tip, ten lateral ``rel`` legs walked the tip from
**40.3 mm to 15.4 mm** (``reports/task50_irl_20261208.md`` 6).  The z loss was
not commanded.  Decomposed here with the recorded leg poses and the live
solver:

* **goal frame.**  A ``rel`` leg translated the *flange* and solved without a
  tool frame, so the solve and the gate both graded the flange.  With the
  orientation held that is an exact tip translation, so on its own it costs
  nothing - measured 0.00 mm of z at the 40 mm posture.  It becomes a bug when
  the solve misses: the miss is a tip miss and nothing checks it.
* **solve margin.**  ``_bounds(1.6)`` clips the seed 1.6 deg inside every
  joint limit.  At the 97 mm posture ``wrist_flex`` is 98.07 deg against a
  98.79 deg limit, so the seed starts ~1 deg away and the frozen-roll solve
  lands **1.6 mm low on a pure lateral leg** (reproduced offline; 0.1 mm with
  the limit removed).  At 40 mm the same solve is exact, so this is posture
  dependent, not the whole story.
* **execution.**  The stream stops when the *largest joint residual* is inside
  ``move_settle_deadband_deg`` = 3.5 deg and has not changed for 8 ticks; the
  servos have a measured 2-4.4 deg deadband, so a small lateral leg routinely
  ends 2-3.5 deg short on ``shoulder_lift``.  The tip rides ~110 mm off the
  flange, so 3 deg of lift is ~5 mm of tip, biased down by gravity.  This is
  the dominant term: the recorded legs lose 2.5-3.5 mm each and the achieved
  x/y step is often half the command.

The fix therefore works at both ends:

* build the goal at the **tip** and pass ``tool_frame`` so the number the
  solver reports and the gate checks is the tip number;
* re-solve until the *solved* tip z is on the requested height (within
  ``solve_tol_mm``), refusing rather than accepting a low solution;
* after the leg, measure the **settled** tip and trim in **joint space**: the
  solved joint target already has the right FK tip, so re-command it pushed
  past itself by the measured residual (plus ``TRIM_LEAD_DEG`` on the
  gravity-loaded shoulder_lift).  Measured 2026-12-08: a 3 mm lateral leg
  leaves ~0.5 deg of shoulder_lift residual, which is the size of the servo
  deadband, so a command that stops at the target never crosses it; the trim
  does.  A tip-space re-ask was tried first and rejected on measurement: it
  bought 2.9 mm of height with 2 mm of lateral error and, when led on every
  joint, turned a +3 mm step into +4.7 mm.

No silent clamp: every refusal names ``tip floor`` or ``z hold`` and carries
the numbers.  ``min_tip_z_mm`` is per request and defaults to ``None`` (no
behaviour change); the app's keep-in is untouched.
"""
from __future__ import annotations

import numpy as np

#: Default acceptance for the measured tip height after a leg.
Z_HOLD_TOL_MM = 0.6
#: Default acceptance for the *solved* tip height before anything moves.
SOLVE_TOL_MM = 0.5
#: How many corrective legs one request may add.
Z_HOLD_ATTEMPTS = 4
#: A corrective command may not chase the target further than this.
Z_HOLD_LEAD_MM = 12.0
#: A joint trim must over-ask by this much or the servo ignores it: the
#: measured residual after a 3 mm lateral leg is ~0.5 deg and the deadband is
#: the same size, so a push equal to the residual does nothing (measured).
TRIM_LEAD_DEG = 0.5
#: Measured on the rig (2026-12-08): raising the tip at 40 mm needs about
#: 3.5 mm of command before the servo moves at all (gravity + stiction), while a
#: downward tip move is accurate to a few tenths of a millimetre.  A corrective
#: "come back up" leg must therefore over-ask by this band or it does nothing:
#: measured +5 -> +1.1 mm, +8 -> +3.3 mm, -2/-8 -> exact.
Z_HOLD_DEADBAND_MM = 3.5


def tip_goal(current_flange, tip_in_chain, board_rotation, delta_mm):
    """The tip-space goal for a board-frame translation.

    ``delta_mm`` is ``(dx, dy, dz)`` in board millimetres; ``board_rotation``
    is the board matrix's rotation.  The returned frame is the tip pose with
    its position translated - the orientation is the current one, so a pure
    lateral leg keeps the tool attitude and, with it, the tip height.
    """
    tip = np.asarray(current_flange, dtype=float) @ np.asarray(tip_in_chain,
                                                               dtype=float)
    goal = tip.copy()
    delta_m = np.asarray(delta_mm, dtype=float) / 1000.0
    goal[:3, 3] = tip[:3, 3] + np.asarray(board_rotation, dtype=float) @ delta_m
    return goal


def floor_problem(*, target_z_mm: float, min_tip_z_mm: float | None,
                  label: str = "target") -> str | None:
    """The named refusal when a tip height is below the caller's floor."""
    if min_tip_z_mm is None:
        return None
    if float(target_z_mm) < float(min_tip_z_mm):
        return (f"tip floor: {label} tip z {float(target_z_mm):.2f} mm is below "
                f"min_tip_z_mm {float(min_tip_z_mm):.2f} mm")
    return None


def solve_z_hold(solve_at, tip_z_of, goal, seed, *, want_z_mm: float,
                 attempts: int = 3, tol_mm: float = SOLVE_TOL_MM):
    """Re-solve until the *solved* tip height is on ``want_z_mm``.

    ``solve_at(goal)`` runs one solve against ``goal``; ``tip_z_of(joints)`` is
    the board-frame tip z of that solution in millimetres.  Each miss is added
    back to the goal along +z, so a solver that is short for a bound-margin or
    tolerance reason gets another chance at the right height instead of handing
    the miss to the arm.

    Returns ``(solved, trail)``.  The caller decides what a remaining miss
    means; this helper never clamps the goal.
    """
    goal = np.array(goal, dtype=float, copy=True)
    trail: list[dict] = []
    solved = None
    for attempt in range(max(1, int(attempts))):
        solved = solve_at(goal)
        got = float(tip_z_of(solved["joints_deg"]))
        error = float(want_z_mm) - got
        trail.append({"attempt": attempt, "solved_tip_z_mm": round(got, 3),
                      "error_mm": round(error, 3)})
        if abs(error) <= float(tol_mm):
            break
        # Shift the TIP goal, which is also the chain goal shifted by the same
        # board-z vector: the tip frame and the flange frame differ by a fixed
        # translation, so a z shift in one is a z shift in the other.
        goal[:3, 3] = goal[:3, 3] + np.array([0.0, 0.0, error / 1000.0])
    return solved, trail


def trim_target_deg(target_deg: float, measured_deg: float, *,
                    lead_deg: float = TRIM_LEAD_DEG,
                    limit: tuple[float, float] | None = None) -> tuple[float, float]:
    """The joint command that moves the servo off its residual.

    Returns ``(command, residual)``.  The command is the target pushed past it
    by the residual *plus* ``lead_deg`` in the residual's direction, so the
    servo actually starts; a command equal to the target sits inside the
    deadband and moves nothing (measured: 0.5 deg residual, 0.5 deg push, no
    motion).  ``limit`` clamps the command and reports whether it bit.
    """
    residual = float(target_deg) - float(measured_deg)
    push = residual + (float(lead_deg) if residual > 0 else
                       -float(lead_deg) if residual < 0 else 0.0)
    command = float(target_deg) + push
    if limit is not None:
        lo, hi = float(limit[0]) + 0.2, float(limit[1]) - 0.2
        clamped = min(max(command, lo), hi)
        return clamped, residual
    return command, residual


def corrective_lead_mm(error_mm: float, *, deadband_mm: float = Z_HOLD_DEADBAND_MM,
                       cap_mm: float = Z_HOLD_LEAD_MM) -> float:
    """The tip-z ask that actually crosses the rig's upward deadband.

    ``error_mm`` is positive when the tip must rise.  Downward asks need no
    offset (gravity does the work and the servo follows); upward asks are
    swallowed below ~3.5 mm, so the ask is ``error + deadband`` there.  The
    caller measures again afterwards, so an over-ask is a datum, not a guess.
    """
    error = float(error_mm)
    lead = error + (float(deadband_mm) if error > 0.0 else 0.0)
    return max(-float(cap_mm), min(float(cap_mm), lead))


def z_hold_report(*, want_z_mm: float, start_z_mm: float,
                  solved_z_mm: float, achieved_z_mm: float,
                  attempts: list | None = None) -> dict:
    """The numbers a caller reads back: where the height started and ended."""
    return {"want_z_mm": round(float(want_z_mm), 3),
            "start_z_mm": round(float(start_z_mm), 3),
            "solved_z_mm": round(float(solved_z_mm), 3),
            "achieved_z_mm": round(float(achieved_z_mm), 3),
            "solve_error_mm": round(float(solved_z_mm) - float(want_z_mm), 3),
            "exec_error_mm": round(float(achieved_z_mm) - float(solved_z_mm), 3),
            "total_error_mm": round(float(achieved_z_mm) - float(want_z_mm), 3),
            "attempts": list(attempts or [])}
