"""Unit tests for tools/stage5b_handover_common.py.

Pure logic - no simulator, no EGL, no renderer.  These pin the four things the
brief names for the test file:

* the handover policy (no estimate is consumed above the handover - and a
  numeric estimate offered to the blind phase raises);
* the retry-then-abort path (and that a retry re-measures the same pose instead
  of stepping down, so the loop never becomes command-only below the handover);
* the under-drive guard (nothing commanded more than 2 mm below target);
* the blind-phase accounting (achieved-vs-commanded via live/move_grading, and
  the record-level gate-3 audit, which must be able to *fail*).

The simulated drive below is the same loop the runner uses: ``observe`` is the
only door an estimate can come through.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage5b_handover_common as HB  # noqa: E402


# ------------------------------------------------------------------ helper
def drive(policy, est_fn, truth_fn=None, max_legs=120):
    """Run the policy against a synthetic estimator; return the row record."""
    rows = []
    plan = policy.start()
    truth_fn = truth_fn or (lambda cmd: float(cmd))
    while plan is not None and len(rows) < max_legs:
        est = est_fn(plan.cmd_mm) if plan.phase == "measured" else None
        shadow = est_fn(plan.cmd_mm) if plan.phase == "blind" else None
        row = {"step": plan.index, "phase": plan.phase, "cmd_tip_mm": plan.cmd_mm,
               "truth_tip_mm": truth_fn(plan.cmd_mm),
               "est_mm": est, "shadow_est_mm": shadow,
               "est_consumed": est is not None, "retry": plan.retry}
        policy.observe(est)
        rows.append(row)
        plan = policy.plan_next()
    return rows


def perfect(cmd):
    return float(cmd)


# ------------------------------------------------------- blind-phase policy
def test_blind_steps_are_bounded_and_end_exactly_on_the_handover():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3, blind_step_mm=8.0)
    plan = policy.start()
    cmds = [plan.cmd_mm]
    while plan.phase == "blind":
        policy.observe(None)
        plan = policy.plan_next()
        cmds.append(plan.cmd_mm)
    # every blind command is above the handover, the transition is exactly it
    assert all(c > 60.0 for c in cmds[:-1])
    assert cmds[-1] == pytest.approx(60.0)
    assert plan.phase == "measured"
    assert all(a - b <= 8.0 + 1e-9 for a, b in zip(cmds, cmds[1:]))


def test_every_blind_leg_is_blind_and_the_first_measured_leg_is_the_handover():
    policy = HB.HandoverDescent(35.0, 18.5, top_tip_mm=113.3)
    rows = drive(policy, perfect)
    blind = [r for r in rows if r["phase"] == "blind"]
    measured = [r for r in rows if r["phase"] == "measured"]
    assert blind and measured
    assert max(r["cmd_tip_mm"] for r in blind) == pytest.approx(113.3)
    assert min(r["cmd_tip_mm"] for r in blind) > 35.0
    assert measured[0]["cmd_tip_mm"] == pytest.approx(35.0)
    # phases are contiguous: all blind legs precede all measured legs
    phases = [r["phase"] for r in rows]
    assert phases == sorted(phases, key=lambda p: 0 if p == "blind" else 1)


def test_a_numeric_estimate_offered_to_the_blind_phase_raises():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    plan = policy.start()
    assert plan.phase == "blind"
    with pytest.raises(RuntimeError, match="gate 3 violation"):
        policy.observe(88.0)


def test_no_estimate_is_consumed_above_the_handover_on_a_full_descent():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    rows = drive(policy, perfect)
    audit = HB.audit_consumption(rows, 60.0)
    assert audit["pass"] is True
    assert audit["n_consumed_above_handover"] == 0
    assert audit["n_consumed"] > 0
    assert audit["max_consumed_cmd_mm"] <= 60.0 + 1e-9
    assert audit["n_shadow_estimates_refused"] > 0
    obj = policy.audit()
    assert obj["n_consumed_above_handover"] == 0
    assert all(c["cmd_mm"] <= 60.0 for c in obj["consumed"])


def test_the_gate3_audit_can_fail_on_a_fabricated_record():
    # A gate that cannot fail is worthless: a consumed estimate above the
    # handover must be caught from the record alone.
    rows = [
        {"step": 0, "phase": "blind", "cmd_tip_mm": 80.0, "truth_tip_mm": 80.0,
         "shadow_est_mm": 79.9, "est_mm": None, "est_consumed": False},
        {"step": 1, "phase": "measured", "cmd_tip_mm": 60.0, "truth_tip_mm": 60.0,
         "shadow_est_mm": None, "est_mm": 60.1, "est_consumed": True},
        {"step": 2, "phase": "measured", "cmd_tip_mm": 54.0, "truth_tip_mm": 54.0,
         "shadow_est_mm": None, "est_mm": 80.2, "est_consumed": True},
    ]
    bad = HB.audit_consumption(rows, 60.0)
    assert bad["n_consumed_above_handover"] == 0
    # now the same record with the top leg's estimate consumed
    rows[0]["est_consumed"] = True
    rows[0]["est_mm"] = 79.9
    caught = HB.audit_consumption(rows, 60.0)
    assert caught["n_consumed_above_handover"] == 1
    assert caught["pass"] is False
    assert caught["violations"][0]["step"] == 0


def test_audit_fails_when_nothing_was_consumed_at_all():
    # A blind-only descent must not pass gate 3 by vacuity.
    rows = [{"step": i, "phase": "blind", "cmd_tip_mm": 100.0 - 8 * i,
             "truth_tip_mm": 100.0 - 8 * i, "shadow_est_mm": 99.0,
             "est_mm": None, "est_consumed": False} for i in range(3)]
    audit = HB.audit_consumption(rows, 50.0)
    assert audit["n_consumed"] == 0
    assert audit["pass"] is False


# ------------------------------------------------------------ retry, abort
def test_retry_twice_then_abort_when_no_estimate_within_3_steps():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    rows = drive(policy, lambda cmd: None)
    measured = [r for r in rows if r["phase"] == "measured"]
    # three attempts at the first measured pose: the leg and its two retries
    assert len(measured) == 3
    assert {r["cmd_tip_mm"] for r in measured} == {60.0}
    assert policy.decision.action == "abort"
    assert policy.decision.reason == "no_estimate_after_2_retries"
    assert [r["retry"] for r in measured] == [False, True, True]
    # and it never stepped down into a command-only descent
    assert min(r["cmd_tip_mm"] for r in rows) == pytest.approx(60.0)


def test_a_retry_never_advances_the_command():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    state = {"n": 0}

    def flaky(cmd):
        if abs(cmd - 60.0) > 1e-9:
            return cmd
        state["n"] += 1
        return None if state["n"] <= 2 else cmd

    rows = drive(policy, flaky)
    first_measured = rows[[r["phase"] for r in rows].index("measured"):][:3]
    assert all(r["cmd_tip_mm"] == 60.0 for r in first_measured)
    # recovered: the loop continues and lands
    assert policy.decision.action == "stop"


def test_missing_estimate_does_not_stop_a_healthy_descent():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    drive(policy, perfect)
    assert policy.decision.action == "stop"
    assert policy.decision.reason == "estimated_at_or_below_target"


def test_stop_happens_on_the_estimate_at_target():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    rows = drive(policy, perfect)
    last = rows[-1]
    assert last["est_mm"] <= 10.6 + 1e-9
    assert policy.decision.action == "stop"


def test_target_command_reached_with_the_estimate_still_high_is_a_stop_not_a_dive():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    # a permanently +1 mm biased estimator: the loop walks to the target command
    rows = drive(policy, lambda cmd: cmd + 1.0)
    assert policy.decision.action == "stop"
    assert policy.decision.reason == "target_command_reached_estimate_disagrees"
    assert min(r["cmd_tip_mm"] for r in rows) == pytest.approx(10.6)


# --------------------------------------------------------------- under-drive
def test_nothing_is_ever_commanded_below_target_minus_two():
    for handover in (60.0, 35.0):
        policy = HB.HandoverDescent(handover, 10.6, top_tip_mm=113.3)
        # an estimator that always says "far too high" tries to walk through it
        rows = drive(policy, lambda cmd: cmd + 25.0)
        deepest = min(r["cmd_tip_mm"] for r in rows)
        assert deepest >= 10.6 - 2.0 - 1e-9
        assert all(10.6 - r["cmd_tip_mm"] <= 2.0 + 1e-9 for r in rows)


def test_issuing_a_command_more_than_two_mm_below_target_raises():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    with pytest.raises(RuntimeError, match="below the"):
        policy._issue(10.6 - 2.5, "forced")


def test_issuing_exactly_two_mm_below_target_is_allowed():
    policy = HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3)
    plan = policy._issue(10.6 - 2.0, "edge")
    assert plan.cmd_mm == pytest.approx(8.6)


# ------------------------------------------------------------ construction
def test_handover_must_be_above_the_target_and_below_the_top():
    with pytest.raises(ValueError, match="must exceed the pickup target"):
        HB.HandoverDescent(10.0, 10.6, top_tip_mm=113.3)
    with pytest.raises(ValueError, match="must exceed the handover"):
        HB.HandoverDescent(120.0, 10.6, top_tip_mm=113.3)
    with pytest.raises(ValueError, match="blind_step_mm"):
        HB.HandoverDescent(60.0, 10.6, top_tip_mm=113.3, blind_step_mm=9.0)


# ------------------------------------------------------- blind-phase grading
def _blind_rows(fractions):
    """Rows whose achieved blind motion is ``fraction`` of each 8 mm command."""
    rows, cmd, truth = [], 113.3, 113.3
    rows.append({"step": 0, "phase": "blind", "cmd_tip_mm": cmd, "truth_tip_mm": truth})
    for i, frac in enumerate(fractions, start=1):
        cmd -= 8.0
        truth -= 8.0 * frac
        rows.append({"step": i, "phase": "blind", "cmd_tip_mm": round(cmd, 3),
                     "truth_tip_mm": round(truth, 3)})
    return rows


def test_perfect_blind_servo_grades_zero():
    report = HB.grade_blind_legs(_blind_rows([1.0, 1.0, 1.0]))
    assert report["n_legs"] == 3
    assert report["error_stats"]["max"] == pytest.approx(0.0, abs=1e-9)
    assert report["n_below_min_dz_frac"] == 0
    assert report["n_outside_tolerance"] == 0


def test_a_short_blind_leg_is_caught_by_the_min_dz_frac_rule():
    # 60 % of the commanded 8 mm - the Stage-2 hardware failure mode.  The #27
    # point is exactly this: half-the-step tolerance (4 mm) still passes it, and
    # only the caller-declared min_dz_frac turns it into an error.
    report = HB.grade_blind_legs(_blind_rows([0.6, 1.0, 1.0]))
    assert report["n_below_min_dz_frac"] == 1
    assert report["legs"][0]["within_goal"] is True
    bad = report["refusals"][0]
    assert bad["frac_of_command"] == pytest.approx(0.6, abs=1e-3)
    assert "min_dz_frac" in bad["reason"]
    assert report["error_stats"]["max"] == pytest.approx(3.2, abs=1e-6)


def test_a_collapsed_blind_leg_fails_both_the_tolerance_and_the_fraction():
    report = HB.grade_blind_legs(_blind_rows([0.3, 1.0]))
    assert report["n_outside_tolerance"] == 1
    assert report["n_below_min_dz_frac"] == 1


def test_a_blind_leg_that_does_not_move_is_a_refusal_not_a_pass():
    report = HB.grade_blind_legs(_blind_rows([0.0, 1.0]))
    assert report["n_below_min_dz_frac"] == 1
    assert report["refusals"][0]["frac_of_command"] == pytest.approx(0.0, abs=1e-9)


def test_handover_offset_is_read_from_the_first_measured_leg():
    rows = [{"step": 0, "phase": "blind", "cmd_tip_mm": 68.0, "truth_tip_mm": 67.2},
            {"step": 1, "phase": "measured", "cmd_tip_mm": 60.0, "truth_tip_mm": 59.4},
            {"step": 2, "phase": "measured", "cmd_tip_mm": 54.0, "truth_tip_mm": 53.9}]
    offset = HB.handover_offset_mm(rows, 60.0)
    assert offset["step"] == 1
    assert offset["offset_mm"] == pytest.approx(-0.6)
