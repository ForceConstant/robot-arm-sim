"""Stage 5b - handover-height descent: the pure policy and its accounting.

Brian, 2026-11-30:

    "at height we don't really need to know how high we are to any accuracy, it
    is only when we get close to pieces and have to know when we are just above
    the pieces, and then when we lower to grasping height."

Stage 5 closed the loop on the lattice estimate from the very first step, and
its one failure (`a1`) was that estimate being trusted at 197 mm camera height.
So Stage 5b changes exactly one thing: the descent policy above a declared
handover height.

* Above the handover the arm steps down open loop, in bounded commanded
  increments, and **no grid estimate may enter the decision**.  The refusal is
  structural (`observe(None)` is the only legal call in the blind phase; a
  numeric estimate raises), not a convention, and every estimate that *was*
  consumed is logged with the command height that consumed it.
* At or below the handover every step is measured and the descent stops when
  the estimate says the tip is at pickup height.  A missing estimate is a
  retry of the same pose, never a step down; two retries and then an abort
  named ``no_estimate_after_2_retries``.
* No command may sit more than ``under_drive_allow_mm`` below the target.

The stop/abort arithmetic is Stage 5's, reused verbatim
(``stage5_descent_tracking_common.stop_rule``): the point of a handover is to
change *when* the estimate is consulted, not how it is judged.

Also here: :func:`audit_consumption` (the machine check behind gate 3) and
:func:`grade_blind_legs`, which grades every blind leg on achieved-vs-commanded
motion with the Task 27 accounting (``live/move_grading.py``): in simulation the
servo is perfect, so the number is a zero - it is reported because it is
exactly the quantity the rig's acceptance rule grades.

Pure logic: no MuJoCo, no EGL, no renderer.  Unit tested in
``tests/test_stage5b_handover.py``.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT), str(ROOT / "tools")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import stage5_descent_tracking_common as D  # noqa: E402

#: A command within this distance of the handover counts as *at* it.
HANDOVER_EPS_MM = 1e-9
#: Hard ceiling on legs per square; exceeding it is an unnamed abort.
MAX_LEGS = 200


@dataclass
class Plan:
    """One leg to execute: a commanded tip height and the phase it belongs to."""

    index: int
    phase: str            # "blind" | "measured"
    cmd_mm: float
    reason: str
    retry: bool = False


@dataclass
class Decision:
    action: str           # "continue" | "stop" | "abort"
    reason: str
    retry: bool = False
    confirmed: bool = True


class HandoverDescent:
    """The descent policy for one square at one handover setting.

    Usage (the runner does exactly this)::

        policy = HandoverDescent(60.0, target_mm, top_tip_mm=113.3)
        plan = policy.start()
        while plan is not None:
            row = measure(plan.cmd_mm)          # render + metrology
            est = row_estimate if plan.phase == "measured" else None
            policy.observe(est)
            plan = policy.plan_next()

    ``observe`` is the only door an estimate can come through, and it refuses
    one in the blind phase.  That is what gate 3 checks: not that the code
    *intended* not to look, but that a number was never handed over.
    """

    def __init__(self, handover_tip_mm: float, target_mm: float,
                 top_tip_mm: float = 113.3, blind_step_mm: float = 8.0,
                 measure_step_mm: float = 6.0, under_drive_allow_mm: float = 2.0,
                 max_retries: int = 2) -> None:
        handover = float(handover_tip_mm)
        target = float(target_mm)
        top = float(top_tip_mm)
        if not target > 0.0:
            raise ValueError(f"target_mm must be positive, got {target}")
        if not handover > target:
            raise ValueError(f"handover_tip_mm ({handover}) must exceed the "
                             f"pickup target ({target})")
        if not top > handover:
            raise ValueError(f"top_tip_mm ({top}) must exceed the handover "
                             f"({handover})")
        if not 0.0 < blind_step_mm <= 8.0:
            raise ValueError(f"blind_step_mm must be in (0, 8], got {blind_step_mm}")
        if not 0.0 < measure_step_mm <= 8.0:
            raise ValueError(f"measure_step_mm must be in (0, 8], got {measure_step_mm}")

        self.handover = handover
        self.target = target
        self.top = top
        self.blind_step = float(blind_step_mm)
        self.measure_step = float(measure_step_mm)
        self.allow = float(under_drive_allow_mm)
        self.max_retries = int(max_retries)

        self.cmd: float | None = None
        self.index = -1
        self.phase: str | None = None
        self.misses = 0
        self.prev_est: float | None = None
        self.prev_cmd: float | None = None
        self.decision: Decision | None = None
        self.done = False
        #: every estimate handed to the policy, with the height that consumed it
        self.consumed: list[dict] = []
        #: estimates the runner measured but the blind phase refused
        self.shadow_refused = 0

    # ---------------------------------------------------------------- planning
    def start(self) -> Plan:
        if self.decision is not None:
            raise RuntimeError("descent already started")
        return self._issue(self.top, "start_at_top")

    def _issue(self, cmd_mm: float, reason: str, retry: bool = False) -> Plan:
        cmd = float(cmd_mm)
        if not D.under_drive(cmd, self.target, self.allow):
            # Structural, not advisory: nothing below target by > 2 mm is issued.
            raise RuntimeError(
                f"refusing to command {cmd:.3f} mm: more than {self.allow:.1f} mm "
                f"below the {self.target:.3f} mm target")
        self.cmd = cmd
        self.index += 1
        self.phase = "blind" if cmd > self.handover + HANDOVER_EPS_MM else "measured"
        return Plan(self.index, self.phase, cmd, reason, bool(retry))

    def plan_next(self) -> Plan | None:
        """The next leg, or ``None`` when the descent has stopped or aborted."""
        if self.done or self.decision is None or self.decision.action != "continue":
            self.done = True
            return None
        if self.decision.retry:
            return self._issue(self.cmd, "retry_same_pose", retry=True)
        if self.phase == "blind":
            target_cmd = max(self.handover, self.cmd - self.blind_step)
            return self._issue(target_cmd, "blind_step")
        nxt = D.next_command_z(self.cmd, self.target, self.measure_step)
        if abs(nxt - self.cmd) < 1e-12:
            # Already palmed the target command and the estimate still disagrees:
            # stop where we are.  Driving lower would break the under-drive guard.
            self.done = True
            self.decision = Decision("stop", "target_command_reached_estimate_disagrees",
                                     confirmed=False)
            return None
        return self._issue(nxt, "measured_step")

    # -------------------------------------------------------------- observing
    def observe(self, est_mm) -> Decision:
        """Feed back what the last leg measured.

        In the blind phase this *must* be ``None``: a number raises.  In the
        measured phase ``None`` means the metrology produced no estimate, which
        the Stage-5 stop rule turns into a retry and then a named abort.
        """
        if self.phase is None:
            raise RuntimeError("observe() before start()")
        if self.phase == "blind":
            if est_mm is not None:
                raise RuntimeError(
                    f"gate 3 violation: a grid estimate ({est_mm!r} mm) was offered "
                    f"to the blind phase at {self.cmd:.3f} mm (handover "
                    f"{self.handover:.1f} mm)")
            self.shadow_refused += 1
            self.decision = Decision("continue", "blind_leg_done")
            return self.decision

        est = None if est_mm is None else float(est_mm)
        if est is not None:
            if self.cmd > self.handover + HANDOVER_EPS_MM:      # belt and braces
                raise RuntimeError(
                    f"gate 3 violation: consuming an estimate at {self.cmd:.3f} mm "
                    f"above the {self.handover:.1f} mm handover")
            self.consumed.append({"index": self.index, "cmd_mm": round(self.cmd, 3),
                                  "est_mm": round(est, 3), "phase": self.phase})

        decision = D.stop_rule(est, self.target, prev_est_mm=self.prev_est,
                               prev_cmd_mm=self.prev_cmd, cmd_mm=self.cmd,
                               misses=self.misses, max_misses=self.max_retries)
        self.misses = self.misses + 1 if decision.retry else 0
        if decision.action == "continue":
            self.prev_est, self.prev_cmd = est, self.cmd
        self.decision = Decision(decision.action, decision.reason,
                                 decision.retry, decision.confirmed)
        return self.decision

    # ------------------------------------------------------------------ audit
    def audit(self) -> dict:
        violations = [c for c in self.consumed
                      if c["cmd_mm"] > self.handover + HANDOVER_EPS_MM]
        cmds = [c["cmd_mm"] for c in self.consumed]
        return {
            "handover_tip_mm": self.handover,
            "target_mm": self.target,
            "n_consumed": len(self.consumed),
            "n_consumed_above_handover": len(violations),
            "violations": violations,
            "max_consumed_cmd_mm": max(cmds) if cmds else None,
            "min_consumed_cmd_mm": min(cmds) if cmds else None,
            "n_shadow_estimates_refused": self.shadow_refused,
            "consumed": self.consumed,
        }


# --------------------------------------------------------------------- gate 3
def audit_consumption(rows: list[dict], handover_tip_mm: float) -> dict:
    """Gate 3 on the *record*, independent of the object that produced it.

    A row that is not marked ``est_consumed`` contributed nothing to a decision
    by construction, so the check only has to look at the consumed ones - and
    it also counts the estimates that were measured above the handover and
    refused, because "no estimate existed up there" is a different claim from
    "estimates existed and were not used".
    """
    handover = float(handover_tip_mm)
    consumed = [r for r in rows if r.get("est_consumed")]
    above = [{"step": r.get("step"), "phase": r.get("phase"),
              "cmd_tip_mm": r.get("cmd_tip_mm"), "est_mm": r.get("est_mm")}
             for r in consumed
             if float(r.get("cmd_tip_mm")) > handover + HANDOVER_EPS_MM]
    blind = [r for r in rows if r.get("phase") == "blind"]
    shadow = [r for r in blind if r.get("shadow_est_mm") is not None]
    measured = [r for r in rows if r.get("phase") == "measured"]
    measured_numeric = [r for r in measured if r.get("est_mm") is not None]
    measured_consumed = [r for r in measured if r.get("est_consumed")]
    cmds = [float(r.get("cmd_tip_mm")) for r in consumed]
    return {
        "handover_tip_mm": handover,
        "n_legs": len(rows),
        "n_blind_legs": len(blind),
        "n_measured_legs": len(measured),
        "n_consumed": len(consumed),
        "n_consumed_above_handover": len(above),
        "violations": above,
        "max_consumed_cmd_mm": max(cmds) if cmds else None,
        "min_consumed_cmd_mm": min(cmds) if cmds else None,
        "n_shadow_estimates_refused": len(shadow),
        "max_shadow_cmd_mm": (max(float(r["cmd_tip_mm"]) for r in shadow)
                              if shadow else None),
        "n_measured_with_numeric_estimate": len(measured_numeric),
        "all_numeric_measured_consumed": len(measured_consumed) == len(measured_numeric),
        # the gate: nothing consumed above the handover, and the loop really did
        # consume estimates below it (otherwise a blind-only run would "pass")
        "pass": bool(len(above) == 0 and len(consumed) > 0
                     and len(measured_consumed) == len(measured_numeric)),
    }


# --------------------------------------------------------------------- gate 4
def _grading_module():
    live = ROOT / "live"
    if str(live) not in sys.path:
        sys.path.insert(0, str(live))
    import move_grading
    return move_grading


def grade_blind_legs(rows: list[dict], tolerance_frac: float = 0.5,
                     min_dz_frac: float = 0.9) -> dict:
    """Grade every blind leg on achieved-vs-commanded motion (Task 27 semantics).

    ``tolerance_mm`` is half the commanded step (a caller tolerance *smaller
    than the step*, which is the Task 27 point), and ``min_dz_frac`` 0.9 is the
    refusal a caller would declare: a leg that achieves less than 90 % of its
    commanded descent is an error rather than a pass.

    On the rig this is the number that catches a servo shortfall.  In the
    simulator the servo is perfect, so any error here is IK saturation or a
    genuine kinematic miss - which is exactly the same failure mode the rule
    exists to name.
    """
    MG = _grading_module()
    blind = [r for r in rows if r.get("phase") == "blind"]
    legs = []
    for before, after in zip(blind, blind[1:]):
        dz = float(after["cmd_tip_mm"]) - float(before["cmd_tip_mm"])
        if abs(dz) < 1e-12:
            continue
        tol = max(float(tolerance_frac) * abs(dz), 0.5)
        report = MG.grade_leg([0.0, 0.0, dz],
                              [0.0, 0.0, float(before["truth_tip_mm"])],
                              [0.0, 0.0, float(after["truth_tip_mm"])],
                              tolerance_mm=tol)
        report["min_dz_frac_error"] = MG.min_fraction_error(report, float(min_dz_frac))
        report["from_cmd_mm"] = round(float(before["cmd_tip_mm"]), 3)
        report["to_cmd_mm"] = round(float(after["cmd_tip_mm"]), 3)
        report["from_true_mm"] = round(float(before["truth_tip_mm"]), 3)
        report["to_true_mm"] = round(float(after["truth_tip_mm"]), 3)
        report["step"] = after.get("step")
        legs.append(report)
    errors = [abs(l["error_mm"]) for l in legs]
    fracs = [l["frac_of_command"] for l in legs if l["frac_of_command"] is not None]
    refusals = [{"step": l["step"], "from_cmd_mm": l["from_cmd_mm"],
                 "to_cmd_mm": l["to_cmd_mm"],
                 "frac_of_command": l["frac_of_command"],
                 "reason": l["min_dz_frac_error"]}
                for l in legs if l["min_dz_frac_error"]]
    return {
        "n_legs": len(legs),
        "tolerance_frac": tolerance_frac,
        "min_dz_frac": min_dz_frac,
        "error_stats": D.stats(errors),
        "frac_stats": D.stats(fracs),
        "n_outside_tolerance": sum(1 for l in legs if not l["within_goal"]),
        "n_below_min_dz_frac": len(refusals),
        "refusals": refusals,
        "legs": legs,
    }


def handover_offset_mm(rows: list[dict], handover_tip_mm: float) -> dict | None:
    """How far the true tip sits from the handover command when measuring starts.

    The blind phase has no feedback by design, so this is the accumulated
    open-loop offset the first measured leg has to absorb.
    """
    for row in rows:
        if row.get("phase") == "measured":
            true = float(row["truth_tip_mm"])
            return {"step": row.get("step"), "cmd_tip_mm": round(float(row["cmd_tip_mm"]), 3),
                    "truth_tip_mm": round(true, 3),
                    "offset_mm": round(true - float(handover_tip_mm), 3)}
    return None
