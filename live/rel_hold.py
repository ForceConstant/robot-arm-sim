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
#: An overshoot that crosses the target and lands inside this band is a good
#: place to stop: pushing back across the posture's deadband flips the arm
#: between two stable heights (measured 2026-12-08: -0.8 mm -> +2.9 mm on the
#: next push).  It matches the per-leg z acceptance.
TRIM_STOP_MM = 1.0
#: A TIP-RISING shoulder trim must over-ask by this much or the servo ignores
#: it: the measured residual after a 3 mm lateral leg is ~0.5 deg and the
#: deadband is the same size, so a push equal to the residual does nothing
#: (measured).  The tip-falling direction gets no lead - gravity makes it
#: exact, and a lead there overshoots and flips the posture.
TRIM_LEAD_DEG = 0.5
#: The tip-space equivalent, for a caller reading the numbers: at 40 mm an
#: upward tip move is swallowed until the command passes ~3.5 mm (+5 asked ->
#: +1.1 achieved, +8 -> +3.3), while a downward move is exact.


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


def trim_command_deg(target_deg: float, measured_deg: float, *,
                     lead_deg: float = TRIM_LEAD_DEG) -> tuple[float, float]:
    """The UNCLAMPED over-ask for one joint: ``(command, residual)``.

    The command is the target pushed past it by the residual *plus*
    ``lead_deg`` in the residual's direction, so the servo actually starts; a
    command equal to the target sits inside the deadband and moves nothing
    (measured: 0.5 deg residual, 0.5 deg push, no motion).
    """
    residual = float(target_deg) - float(measured_deg)
    # The deadband is gravity's and one-sided.  On this shoulder, DECREASING
    # the lift angle raises the tip, and that rising tip move is the one the
    # servo swallows until the command passes the band; increasing the lift
    # lowers the tip and gravity makes that exact.  So the lead is added only
    # in the negative (tip-rising) direction.  A lead on the tip-falling side
    # overshoots by the lead and flips a bistable posture (measured
    # 2026-12-08: a +0.4 deg fall with +0.5 lead dropped the tip 3.7 mm and
    # the next trim walked straight back).
    push = residual + (-float(lead_deg) if residual < 0 else 0.0)
    return float(target_deg) + push, residual


def trim_step(target_deg: float, measured_deg: float, *,
              lead_deg: float = TRIM_LEAD_DEG,
              limit: tuple[float, float] | None = None
              ) -> tuple[float, float, bool]:
    """One joint trim: ``(command, residual, clamped)``.

    ``clamped`` says a joint limit clipped the over-ask.  It is measured by
    comparing the returned command with the UNCLAMPED command, which includes
    the lead.  Comparing with ``target + residual`` instead (task #56,
    reopened) marks every led push as clamped and stops the multi-attempt trim
    after one try.
    """
    unclamped, residual = trim_command_deg(
        target_deg, measured_deg, lead_deg=lead_deg)
    command = unclamped
    if limit is not None:
        lo, hi = float(limit[0]) + 0.2, float(limit[1]) - 0.2
        command = min(max(command, lo), hi)
    return command, residual, abs(command - unclamped) > 1e-6


def trim_target_deg(target_deg: float, measured_deg: float, *,
                    lead_deg: float = TRIM_LEAD_DEG,
                    limit: tuple[float, float] | None = None
                    ) -> tuple[float, float]:
    """Backwards-compatible ``(command, residual)`` wrapper over ``trim_step``."""
    command, residual, _clamped = trim_step(
        target_deg, measured_deg, lead_deg=lead_deg, limit=limit)
    return command, residual


def trim_loop(targets, measured_deg: dict, limits: dict, *,
              lead_joint: str = "shoulder_lift",
              lead_deg: float = TRIM_LEAD_DEG):
    """One bounded trim pass: ``(pushed_deg, blocked, moved)``.

    ``targets`` is a sequence of ``(name, target_deg)``; ``limits`` maps a
    joint name to its ``(lo, hi)``.  Only ``lead_joint`` (the gravity-loaded
    shoulder) gets the deadband lead.  ``blocked`` means a limit clipped an
    over-ask, so the caller must stop trimming; ``moved`` means at least one
    push is worth a leg (>= 0.05 deg), so a settled read is a no-op.
    """
    pairs = [(str(name), float(value)) for name, value in targets]
    pushed: list[float] = []
    blocked = False
    for name, target in pairs:
        lo, hi = limits.get(name, (-180.0, 180.0))
        lead = float(lead_deg) if name == lead_joint else 0.0
        command, _residual, clamped = trim_step(
            target, measured_deg[name], lead_deg=lead, limit=(lo, hi))
        pushed.append(command)
        blocked = blocked or clamped
    moved = any(abs(pushed[i] - pairs[i][1]) >= 0.05
                for i in range(len(pairs)))
    return pushed, blocked, moved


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
