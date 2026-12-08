"""Solver selection for ``/move``: the least_squares path or the mink QP stack.

Phase 1 of the solver unification, behind a flag that defaults to the incumbent.
Nothing about the console's behaviour changes when the flag is off; when it is
on, *only* the solve is replaced.  Every other job ``/move`` does — board-frame
bookkeeping, mode expansion, span/roll-lock, keep-in, joint-limit and window
guards, dry-run, streaming — stays in ``live/kinematics.py`` and ``live/app.py``
exactly as it is.

Why an adapter and not a rewrite
--------------------------------
``ArmKinematics`` owns the board frame, the tip convention and the guard
helpers.  Duplicating those in the mink path would create the second model of
the arm that Phase 1 exists to delete.  So this class *delegates* to the chain
for everything except the numerical solve, and the two solvers are required to
return the same result shape:

    {"joints_deg": {name: deg, ...}, "position_error_mm": float,
     "approach_error_deg": float, "cost": float, "starts": int}

When ``use_mink`` is on, the chain-frame goal the caller built is passed through
``TIP_IN_CHAIN`` first: the mink model solves for the *tip*, while
``ArmKinematics.solve`` is handed the *chain* goal and applies the transform
itself.  That single line is the whole frame translation between the two.

The escalation policy is deliberately the same one ``solve_tip`` already has —
fast path from the current posture, then pan seeds and quarter-turn spans,
replacing the incumbent only when an attempt is clearly better.  Making the mink
path's search *different* would confound "which solver" with "which search".
"""
from __future__ import annotations

import math

import numpy as np

#: When an escalated attempt must beat the incumbent by this much to replace it.
IMPROVEMENT_MM = 5.0

#: Continuity guard for the wrist-roll multi-start (task #53).  A candidate
#: whose tip error is within ``CONTINUITY_MM`` and whose approach error is
#: within ``CONTINUITY_DEG`` of the best candidate is treated as equally good;
#: among those candidates the wrist roll closest to the previous solution wins.
#: At these poses the roll is a null-space direction, so the guard normally
#: costs nothing measurable -- it exists to stop the cost-only pick from
#: flipping the wrist a half turn between 10 mm steps (measured 112.17 deg on
#: a warm c3 descent, 2026-12-08).
CONTINUITY_MM = 0.25
CONTINUITY_DEG = 0.25
#: The same bands expressed in the escalation score (mm + 15 x deg).
CONTINUITY_SCORE = CONTINUITY_MM + 15.0 * CONTINUITY_DEG


def _prev_roll_deg(prev_deg) -> float | None:
    """The previous solution's wrist roll, or ``None`` when there is none."""
    if prev_deg is None:
        return None
    prev = np.asarray(prev_deg, dtype=float).reshape(-1)
    if prev.size < 5 or not np.all(np.isfinite(prev[:5])):
        return None
    return float(prev[4])


class MoveSolver:
    """``ArmKinematics``'s solve API, backed by whichever solver is configured."""

    def __init__(self, kinematics, calibration=None, tip_in_chain=None,
                 use_mink: bool = False, mink=None) -> None:
        self.kinematics = kinematics
        self.tip_in_chain = (np.asarray(tip_in_chain, dtype=float)
                             if tip_in_chain is not None else None)
        self._mink = mink
        self._calibration = calibration
        self.use_mink = False
        if use_mink:
            self.enable_mink()

    # -- lifecycle ---------------------------------------------------------
    def enable_mink(self) -> None:
        """Build the chain-derived mink model and start using it.

        Raises if the model cannot be built: a flag that silently falls back is
        a flag nobody can trust, so a failure here is loud and leaves the
        incumbent in place only if the caller catches it.
        """
        if self._mink is None:
            from mink_arm import MinkArm
            if self._calibration is None:
                raise RuntimeError("mink solver needs the wrist calibration")
            self._mink = MinkArm(self._calibration, self.tip_in_chain,
                                 limits=self.kinematics.limits or None)
        self.use_mink = True

    def sync_limits(self, limits: dict) -> None:
        """Follow the bridge's measured limits, exactly as the chain does."""
        if not self.use_mink or self._mink is None or not limits:
            return
        model = self._mink.model
        for index, name in enumerate(("shoulder_pan", "shoulder_lift",
                                      "elbow_flex", "wrist_flex", "wrist_roll")):
            lo, hi = limits.get(name, (None, None))
            if lo is None:
                continue
            joint = model.joint("so101:" + name)
            model.jnt_range[joint.id] = [float(math.radians(lo)),
                                         float(math.radians(hi))]
            self._mink.ik.lower[index] = float(math.radians(lo))
            self._mink.ik.upper[index] = float(math.radians(hi))

    # -- the two entry points /move uses -----------------------------------
    def solve(self, target_tool, seed_deg, span_deg=None, span_weight=0.12,
              max_nfev=400, freeze_roll=False, tool_frame=None):
        if not self.use_mink or freeze_roll:
            # FREEZE_ROLL GOES TO THE CHAIN ON PURPOSE.  With the wrist roll
            # pinned the 5-joint arm has 4 unknowns for 5 constraints, so the
            # solve is over-determined and the solver must trade position
            # against approach direction.  The mink QP makes that trade badly:
            # a 10 mm board-frame ``rel`` nudge at wrist_flex ~97 deg came back
            # as pos_err 1.28 mm / approach 36.6 deg and was refused by the 8 deg
            # gate (measured 2026-11-24), breaking ``rel`` mode outright.  The
            # chain solve weights the rotation error against a 250 mm lever
            # (ROT_SCALE_M) and returns 0.30 mm / 0.12 deg for the same ask, so
            # it is the correct tool for a frozen-roll target.  Mink keeps every
            # free-roll solve, which is what the IRL gate qualified.
            return self.kinematics.solve(
                target_tool, seed_deg, span_deg=span_deg, span_weight=span_weight,
                max_nfev=max_nfev, freeze_roll=freeze_roll, tool_frame=tool_frame)
        goal = self._tip_goal(target_tool, tool_frame)
        return self._mink.solve(goal, seed_deg, span_deg=span_deg,
                                freeze_roll=freeze_roll)

    def solve_multi(self, target_tool, seed_deg, span_deg=None,
                    freeze_roll=False, tool_frame=None):
        # See solve(): a frozen roll is a different, over-determined problem and
        # belongs to the chain solver.
        if not self.use_mink or freeze_roll:
            return self.kinematics.solve_multi(
                target_tool, seed_deg, span_deg=span_deg, freeze_roll=freeze_roll,
                tool_frame=tool_frame)
        goal = self._tip_goal(target_tool, tool_frame)
        return self._solve_multi_goal(goal, seed_deg, span_deg, freeze_roll)

    def solve_tip(self, tip_position_m, seed_deg, jaw_frame, span_deg=0.0,
                  prev_deg=None):
        """``ArmKinematics.solve_tip``, on whichever solver is configured.

        ``prev_deg`` is the previous solution (or the posture the arm is in
        now).  On the mink path it makes the wrist-roll multi-start prefer
        continuity; the ``least_squares`` path ignores it and is unchanged.
        """
        if not self.use_mink:
            return self.kinematics.solve_tip(tip_position_m, seed_deg, jaw_frame,
                                             span_deg)
        return self._solve_tip_mink(tip_position_m, seed_deg, jaw_frame, span_deg,
                                    prev_deg=prev_deg)

    # -- internals ---------------------------------------------------------
    def _tip_goal(self, target_tool, tool_frame):
        """The chain goal plus ``TIP_IN_CHAIN`` is the tip pose the mink model solves."""
        goal = np.asarray(target_tool, dtype=float)
        frame = (np.asarray(tool_frame, dtype=float) if tool_frame is not None
                 else np.eye(4))
        return goal @ frame

    def _solve_multi_goal(self, tip_goal, seed_deg, span_deg, freeze_roll,
                          prev_deg=None):
        """Same roll multi-start as ``ArmKinematics.solve_multi``, on mink.

        Without ``prev_deg`` this is the original cost-only search: candidates
        in ``(0, 180, 90, -90)`` order, the first one meeting the 4 mm / 3 deg
        gate, otherwise the cheapest.  Existing callers keep that meaning
        exactly.

        With ``prev_deg`` the candidate set is unchanged but the *choice* is a
        continuity one: among candidates whose tip and approach errors are
        within ``CONTINUITY_MM`` / ``CONTINUITY_DEG`` of the best candidate,
        take the wrist roll closest to the previous solution.  The wrist roll
        is a null-space direction at these poses, so this normally costs no
        accuracy at all; it stops the cost-only pick from flipping the wrist a
        half turn between successive waypoints.
        """
        seed = np.asarray(seed_deg, dtype=float)
        if seed.size < 6:
            seed = np.concatenate([seed, np.zeros(6 - seed.size)])
        roll_lo, roll_hi = self.kinematics.limits.get("wrist_roll", (-180.0, 180.0))
        prev_roll = None if freeze_roll else _prev_roll_deg(prev_deg)
        if prev_roll is None:
            best = None
            starts = 0
            for delta in (0.0, 180.0, 90.0, -90.0):
                attempt = seed.copy()
                attempt[4] = (seed[4] if freeze_roll else
                              float(np.clip(seed[4] + delta, roll_lo + 2.0,
                                            roll_hi - 2.0)))
                result = self._mink.solve(tip_goal, attempt, span_deg=span_deg,
                                          freeze_roll=freeze_roll)
                starts += 1
                if best is None or result["cost"] < best["cost"]:
                    best = dict(result, starts=starts)
                if (result["position_error_mm"] < 4.0
                        and result["approach_error_deg"] < 3.0):
                    request = result
                    request["starts"] = starts
                    return request
            best["starts"] = starts
            return best

        candidates = []
        for delta in (0.0, 180.0, 90.0, -90.0):
            attempt = seed.copy()
            attempt[4] = float(np.clip(seed[4] + delta, roll_lo + 2.0,
                                       roll_hi - 2.0))
            candidates.append(self._mink.solve(tip_goal, attempt, span_deg=span_deg,
                                               freeze_roll=False,
                                               roll_target_deg=prev_roll))
        starts = len(candidates)
        best = min(candidates, key=lambda r: float(r["cost"]))
        pool = [r for r in candidates
                if (r["position_error_mm"] <= best["position_error_mm"] + CONTINUITY_MM
                    and r["approach_error_deg"]
                    <= best["approach_error_deg"] + CONTINUITY_DEG)]
        chosen = min(pool, key=lambda r: abs(
            float(r["joints_deg"]["wrist_roll"]) - prev_roll))
        result = dict(chosen)
        result["starts"] = starts
        result["continuity"] = {
            "prev_roll_deg": round(prev_roll, 3),
            "roll_delta_deg": round(
                float(chosen["joints_deg"]["wrist_roll"]) - prev_roll, 3),
            "chosen_cost": round(float(chosen["cost"]), 8),
            "best_cost": round(float(best["cost"]), 8),
            "cost_margin_mm": round(
                (float(chosen["cost"]) - float(best["cost"])) * 1000.0, 4),
            "candidates": starts,
            "in_band": len(pool),
        }
        return result

    def _solve_tip_mink(self, tip_position_m, seed_deg, jaw_frame, span_deg,
                        prev_deg=None):
        """``ArmKinematics.solve_tip``'s search, run on the mink solver.

        The goal construction and the seed list are copied from the chain's own
        ``solve_tip`` on purpose: the point of Phase 1 is to change the solver,
        not the search, so the two columns in the 64-square receipt are
        comparable.  Returns ``(result, chain_goal)`` like the original.
        """
        from kinematics import _orthonormal, transform

        seed = np.asarray(seed_deg, dtype=float)
        if seed.size < 6:
            seed = np.concatenate([seed, np.zeros(6 - seed.size)])
        target = np.asarray(tip_position_m, dtype=float)[:3]
        up = self.kinematics.board_axis("z")
        x_axis, y_axis = self.kinematics.board_axis("x"), self.kinematics.board_axis("y")
        inverse = np.linalg.inv(np.asarray(jaw_frame, dtype=float))

        def goal_for(angle_deg):
            angle = math.radians(angle_deg)
            hint = math.cos(angle) * x_axis + math.sin(angle) * y_axis
            # Chain goal (what the caller gets back) and tip goal (what mink
            # solves) differ only by the tip transform.
            chain_goal = transform(target, _orthonormal(up, hint)) @ inverse
            return chain_goal, chain_goal @ jaw_frame

        seeds = [list(seed)]
        for pan in (0.0, -45.0, 45.0, -80.0, 80.0):
            seeds.append([pan, -55.0, 72.0, 39.0, 0.0, seed[5]])
        for pan in (0.0, -20.0, 20.0, -45.0, 45.0):
            seeds.append([pan, 58.0, -64.0, 90.0, 0.0, seed[5]])

        prev_roll = _prev_roll_deg(prev_deg)
        chain_goal, tip_goal = goal_for(span_deg)
        probe = self._solve_multi_goal(tip_goal, seeds[0], None, False,
                                       prev_deg=prev_deg)
        best = (probe["position_error_mm"] + 15.0 * probe["approach_error_deg"],
                probe, chain_goal)
        attempts = [best]
        if best[1]["position_error_mm"] > 15.0 or best[1]["approach_error_deg"] > 5.0:
            for seed_try in seeds:
                for extra in (0.0, 90.0, 180.0, -90.0):
                    chain_try, tip_try = goal_for(span_deg + extra)
                    attempt = self._solve_multi_goal(tip_try, seed_try, None, False,
                                                     prev_deg=prev_deg)
                    score = (attempt["position_error_mm"]
                             + 15.0 * attempt["approach_error_deg"])
                    attempts.append((score, attempt, chain_try))
                    if score < best[0] - IMPROVEMENT_MM:
                        best = (score, attempt, chain_try)
        if prev_roll is None:
            return best[1], best[2]
        # Escalation changes the goal pose, so continuity cannot be decided
        # inside one multi-start call alone.  Among all attempts that are as
        # accurate as the winner (within the same bands, in score units), take
        # the roll closest to the previous solution.  A genuinely more accurate
        # branch still wins: the bands are +-0.25 mm / 0.25 deg, not 5 mm.
        floor = min(a[0] for a in attempts)
        pool = [a for a in attempts if a[0] <= floor + CONTINUITY_SCORE]
        pick = min(pool, key=lambda a: abs(
            float(a[1]["joints_deg"]["wrist_roll"]) - prev_roll))
        result = dict(pick[1])
        note = dict(result.get("continuity") or {})
        note.update({
            "search_attempts": len(attempts),
            "search_best_score": round(floor, 4),
            "search_chosen_score": round(pick[0], 4),
            "search_band": round(CONTINUITY_SCORE, 4),
        })
        result["continuity"] = note
        return result, pick[2]
