"""Task 27: grade a rel dz leg on achieved vs commanded motion.

Pure arithmetic (``live/move_grading.py``), no simulator and no bridge.  The
four things the brief names are pinned here:

* a caller tolerance smaller than the step;
* achieved-vs-commanded reporting;
* the ``min_dz_frac`` refusal path (including "went down");
* the default request behaves exactly as the old ``max(5, 0.6*|d|)`` budget.

The measured stage-2 instance of the bug is used as a fixture: commanded
``dz +5 mm``, achieved ``+0.7 mm`` (``reports/stage2_physical_section7.md`` 7.2).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "live"
if str(LIVE) not in sys.path:
    sys.path.insert(0, str(LIVE))

import move_grading as G  # noqa: E402


def legacy(delta_mm: float) -> float:
    """The pre-Task-27 acceptance budget, reproduced verbatim."""
    return max(5.0, 0.6 * float(delta_mm))


# ------------------------------------------------------------ tolerance
def test_default_tolerance_is_the_legacy_budget():
    mm, deg, explicit = G.leg_tolerance({}, legacy_mm=legacy(5.0))
    assert (mm, deg, explicit) == (5.0, 3.0, False)
    # a 12 mm leg keeps its larger proportional budget
    assert G.leg_tolerance({}, legacy_mm=legacy(12.0))[0] == pytest.approx(7.2)
    # and an explicit tolerance turns the old budget off, not just trims it
    assert G.leg_tolerance({"tolerance_mm": 1.0}, legacy_mm=legacy(12.0))[:2] == (1.0, 3.0)


def test_tolerance_must_be_positive():
    for bad in (0, -1.0, "wide"):
        with pytest.raises(ValueError):
            G.leg_tolerance({"tolerance_mm": bad}, legacy_mm=5.0)
        with pytest.raises(ValueError):
            G.leg_tolerance({"tolerance_deg": bad}, legacy_mm=5.0)


# --------------------------------------------------- achieved vs commanded
def test_achieved_vs_commanded_arithmetic():
    report = G.grade_leg([0, 0, 5.0], [10, 20, 100.0], [10, 20, 100.7], 5.0)
    assert report["commanded_mm"] == [0.0, 0.0, 5.0]
    assert report["achieved_mm"] == [0.0, 0.0, 0.7]
    assert report["residual_mm"] == [0.0, 0.0, -4.3]
    assert report["error_mm"] == pytest.approx(4.3)
    assert report["frac_of_command"] == pytest.approx(0.14)
    assert report["before_mm"] == [10.0, 20.0, 100.0]
    assert report["after_mm"] == [10.0, 20.0, 100.7]


def test_no_motion_and_downward_motion_grade_honestly():
    still = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 100.0], 5.0)
    assert still["frac_of_command"] == 0.0
    down = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 97.0], 5.0)
    assert down["achieved_mm"][2] == -3.0
    assert down["frac_of_command"] == pytest.approx(-0.6)
    assert down["error_mm"] == pytest.approx(8.0)


def test_a_tolerance_smaller_than_the_step_rejects_a_short_leg():
    # 0.7 mm of a 5 mm command passes the old 5 mm budget ...
    old = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 100.7], legacy(5.0))
    assert old["within_goal"] is True
    # ... and fails a caller tolerance of 1 mm, on the same motion.
    new = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 100.7], 1.0)
    assert new["within_goal"] is False


def test_lateral_drift_is_part_of_the_residual():
    report = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [4.0, 0, 105.0], 1.0)
    assert report["achieved_mm"][2] == 5.0
    assert report["within_goal"] is False       # z on target, 4 mm off sideways
    assert report["error_mm"] == pytest.approx(4.0)


def test_zero_command_has_no_fraction():
    report = G.grade_leg([0, 0, 0], [0, 0, 100.0], [0, 0, 100.0], 5.0)
    assert report["frac_of_command"] is None
    assert report["within_goal"] is True


# ------------------------------------------------------- refusal (min frac)
def test_refusal_path_rejects_a_short_lift():
    report = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 100.7], 5.0)
    problem = G.min_fraction_error(report, 0.75)
    assert problem is not None
    assert "14%" in problem and "min_dz_frac 0.75" in problem


def test_refusal_path_rejects_a_leg_that_went_down():
    report = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 97.0], 5.0)
    problem = G.min_fraction_error(report, 0.75)
    assert problem is not None and "-60%" in problem


def test_refusal_passes_a_leg_that_did_the_work():
    report = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 104.1], 1.0)
    assert G.min_fraction_error(report, 0.75) is None


def test_refusal_is_skipped_without_a_vertical_command():
    flat = G.grade_leg([5.0, 0, 0], [0, 0, 100.0], [0, 0, 100.0], 5.0)
    assert G.min_fraction_error(flat, 0.75) is None
    # and with no declared fraction nothing is ever refused
    short = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 100.7], 5.0)
    assert G.min_fraction_error(short, None) is None


def test_min_dz_frac_validation():
    assert G.min_dz_frac({}) is None
    assert G.min_dz_frac({"min_dz_frac": 0.75}) == 0.75
    for bad in (0, -0.5, 1.5, "most"):
        with pytest.raises(ValueError):
            G.min_dz_frac({"min_dz_frac": bad})


# ------------------------------------------- default preserves old behaviour
def test_default_request_passes_exactly_as_before():
    """No new keys: the stage-2 droop is still accepted, as it was."""
    body = {"mode": "rel", "dz_mm": 5.0}
    mm, deg, explicit = G.leg_tolerance(body, legacy_mm=legacy(5.0))
    assert explicit is False
    report = G.grade_leg([0, 0, 5.0], [0, 0, 100.0], [0, 0, 100.7], mm)
    assert report["within_goal"] is True
    assert G.min_dz_frac(body) is None
    assert G.min_fraction_error(report, None) is None


# ---------------------------------------------------------------- overshoot
def test_overshoot_limit_parsing():
    assert G.max_dz_frac({"max_dz_frac": 1.25}) == 1.25
    assert G.max_dz_frac({}) is None
    for bad in (1.0, 0.9, -2, "x"):
        with pytest.raises(ValueError):
            G.max_dz_frac({"max_dz_frac": bad})


def test_descent_overshoot_is_refused_by_default_when_a_tolerance_is_declared():
    """Measured: a -7.8 mm descent achieved -12.6 mm (1.62x). Must not pass."""
    report = {"commanded_mm": [0, 0, -7.8], "achieved_mm": [0, 0, -12.6]}
    assert G.max_fraction_error(report, None) is None            # legacy: unchanged
    assert G.max_fraction_error(report, None, explicit_tolerance=True) is not None


def test_overshoot_explicit_limit_applies_to_both_directions():
    up = {"commanded_mm": [0, 0, 5.0], "achieved_mm": [0, 0, 7.0]}
    assert G.max_fraction_error(up, None, explicit_tolerance=True) is None
    assert G.max_fraction_error(up, 1.25) is not None


def test_overshoot_passes_a_leg_within_the_limit():
    report = {"commanded_mm": [0, 0, -6.0], "achieved_mm": [0, 0, -7.0]}
    assert G.max_fraction_error(report, None, explicit_tolerance=True) is None


def test_overshoot_ignores_a_short_leg_and_a_lateral_leg():
    short = {"commanded_mm": [0, 0, -6.0], "achieved_mm": [0, 0, -3.0]}
    assert G.max_fraction_error(short, 1.25) is None
    lateral = {"commanded_mm": [10, 0, 0], "achieved_mm": [10, 0, 0]}
    assert G.max_fraction_error(lateral, 1.25) is None


def test_a_trim_inside_the_tolerance_is_not_graded_for_overshoot():
    """Measured: an aim correction commanded -0.12 mm and achieved -2.54 mm.

    The ratio is 21x, but the leg is a trim and the motion is take-up. Refusing it
    stopped every aim correction in the loop, so a command inside the caller's own
    tolerance is not ratio-checked.
    """
    trim = {"commanded_mm": [0, 0, -0.12], "achieved_mm": [0, 0, -2.54],
            "tolerance_mm": 1.5}
    assert G.max_fraction_error(trim, None, explicit_tolerance=True) is None
    # A genuine step of the same size relative to a tight tolerance still bites.
    step = {"commanded_mm": [0, 0, -5.0], "achieved_mm": [0, 0, -9.6],
            "tolerance_mm": 1.0}
    assert G.max_fraction_error(step, None, explicit_tolerance=True) is not None
