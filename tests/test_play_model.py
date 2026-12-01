"""Task 45: the play model's arithmetic, and its inertness where there is no play.

The constants are calibrated data, so these tests pin two things that matter more
than the numbers themselves:

* the committed calibration is the table that was actually measured - if a servo
  is replaced and the file is updated, the test must be updated with a fresh
  receipt, not quietly relaxed;
* zero play is EXACTLY inert.  The simulator's arm has no backlash and never loads
  this module, but the proof has to be mechanical, not an argument.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))

import play_model as M  # noqa: E402


ZERO = {"schema": "arm-play-model/1", "constants_deg": {}}


def test_zero_constants_are_identity():
    start = [0.1, -55.0, 40.0, 39.0, 22.4, 38.4]
    goal = [12.0, -50.0, 46.0, 35.0, 22.4, 38.4]
    adjusted, applied = M.compensate(start, goal, ZERO)
    assert adjusted == goal
    assert applied == []


def test_compensate_does_not_mutate_its_inputs():
    start = [0.0, 0.0, 30.0, 0.0, 0.0, 0.0]
    goal = [0.0, 0.0, 40.0, 0.0, 0.0, 0.0]
    M.compensate(start, goal, M.load_constants())
    assert goal == [0.0, 0.0, 40.0, 0.0, 0.0, 0.0]


def test_direction_selects_the_constant():
    c = {"constants_deg": {"elbow_flex": {"positive": 1.72, "negative": 0.13}}}
    up, _ = M.compensate([0, 0, 30, 0, 0, 0], [0, 0, 40, 0, 0, 0], c)
    assert up[2] == 40.0 - 1.72
    down, _ = M.compensate([0, 0, 50, 0, 0, 0], [0, 0, 40, 0, 0, 0], c)
    assert down[2] == 40.0 - 0.13


def test_a_joint_that_is_not_moving_is_left_alone():
    c = {"constants_deg": {"elbow_flex": {"positive": 1.72, "negative": 0.13}}}
    adjusted, applied = M.compensate([0, 0, 40, 0, 0, 0], [0, 0, 40, 0, 0, 0], c)
    assert adjusted[2] == 40.0 and applied == []


def test_uncalibrated_joint_is_not_guessed_at():
    c = {"constants_deg": {"elbow_flex": {"positive": 1.72, "negative": 0.13}}}
    adjusted, applied = M.compensate([0, 0, 40, 0, 0, 0], [10, 0, 40, 0, 0, 0], c)
    assert adjusted[0] == 10.0
    assert [a["joint"] for a in applied] == []


def test_missing_calibration_file_is_inert(tmp_path):
    c = M.load_constants(tmp_path / "absent.json")
    assert c["constants_deg"] == {}
    adjusted, applied = M.compensate([0, 0, 30, 0, 0, 0], [0, 0, 40, 0, 0, 0], c)
    assert adjusted[2] == 40.0 and applied == []


def test_committed_calibration_is_the_measured_table():
    """2026-12-01, reports/task36_backlash_20261201.md."""
    c = M.load_constants()
    assert c["measured_at"] == "2026-12-01"
    assert c["constants_deg"]["elbow_flex"] == {"positive": 1.715, "negative": 0.22}
    assert c["constants_deg"]["shoulder_lift"] == {"positive": 0.71, "negative": -0.16}
    # The three sessions must stay in the file: the constant is their median, and
    # a future recalibration is only meaningful next to what it replaced.
    assert c["samples"]["elbow_flex"]["positive"] == [1.72, 1.715, 1.54]


def test_receipt_reports_the_offset_not_the_goal():
    c = {"constants_deg": {"elbow_flex": {"positive": 1.72, "negative": 0.13}},
         "measured_at": "2026-12-01", "source": "test"}
    adjusted, applied = M.compensate([0, 0, 30, 0, 0, 0], [0, 0, 40, 0, 0, 0], c)
    r = M.receipt(applied, c)
    assert r["applied"] is True
    assert r["joints"][0]["commanded_deg"] == round(adjusted[2], 3)
    assert r["joints"][0]["goal_deg"] == 40.0
    assert r["calibrated_at"] == "2026-12-01"


def test_the_simulator_never_imports_the_play_model():
    """The sim's arm has no play; nothing on the sim path may load this module."""
    offenders = []
    for py in (ROOT / "tools").rglob("*.py"):
        text = py.read_text(errors="replace")
        if "import play_model" in text and py.name != "play_model_calibrate.py":
            offenders.append(str(py.relative_to(ROOT)))
    for py in (ROOT / "tests").rglob("*.py"):
        if py.name == Path(__file__).name:
            continue
        if "import play_model" in py.read_text(errors="replace"):
            offenders.append(str(py.relative_to(ROOT)))
    assert offenders == []
