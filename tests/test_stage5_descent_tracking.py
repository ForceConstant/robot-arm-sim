"""Unit tests for tools/stage5_descent_tracking_common.py.

Pure logic, no simulator, no EGL - these lock down the four things the brief
names explicitly plus the arithmetic the gates depend on:

* the ladder generator (geometric, proportionally finer near the bottom);
* the monotonic-pitch / index-slip detector (catches a ~2x slip, ignores noise);
* the closed-loop stop rule (stop at target, retry then abort on no estimate,
  abort on rising / jumping estimates, never falsely trip on a normal step);
* the under-drive guard (a command never goes more than 2 mm below target).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import stage5_descent_tracking_common as D  # noqa: E402


# ------------------------------------------------------------------ ladder
def test_ladder_endpoints_exact():
    ladder = D.geometric_ladder(113.3, 10.6, 14)
    assert len(ladder) == 14
    assert ladder[0] == pytest.approx(113.3)
    assert ladder[-1] == pytest.approx(10.6)


def test_ladder_is_strictly_decreasing():
    ladder = D.geometric_ladder(113.3, 10.6, 14)
    assert all(a > b for a, b in zip(ladder, ladder[1:]))


def test_ladder_is_geometric_not_linear():
    ladder = D.geometric_ladder(113.3, 10.6, 14)
    ratios = [b / a for a, b in zip(ladder, ladder[1:])]
    # a constant ratio is what makes it geometric (and proportionally finer low)
    assert max(ratios) - min(ratios) < 1e-9
    steps = D.step_sizes(ladder)
    assert steps[0] > steps[-1] * 5          # coarse at the top, fine at the bottom
    # a linear ladder over the same span would have equal steps
    linear = [113.3 + (10.6 - 113.3) * k / 13 for k in range(14)]
    assert max(D.step_sizes(linear)) - min(D.step_sizes(linear)) < 1e-9


def test_ladder_rejects_bad_input():
    with pytest.raises(ValueError):
        D.geometric_ladder(10.0, 20.0, 5)      # top below target
    with pytest.raises(ValueError):
        D.geometric_ladder(100.0, 10.0, 1)     # fewer than two steps
    with pytest.raises(ValueError):
        D.geometric_ladder(100.0, 0.0, 5)      # non-positive target


# ------------------------------------------------------------------ pitch trend
def _rows_from_heights(heights, slip_at=None, noise=0.0):
    """Rows with pitch following the 1/range law, optionally with one 2x slip."""
    rows, pitch = [], None
    for i, h in enumerate(heights):
        pitch = 551.96 * 28.0 / h
        if slip_at is not None and i >= slip_at:
            pitch *= 2.0
        rows.append({"h_cam_mm": h, "pitch_px": pitch * (1.0 + noise)})
    return rows


def test_pitch_trend_accepts_a_clean_descent():
    rows = _rows_from_heights([199, 180, 160, 140, 120, 105, 97])
    trend = D.pitch_trend(rows)
    assert trend["monotonic"] is True
    assert trend["n_slips"] == 0
    assert trend["n_steps"] == 7


def test_pitch_trend_tolerates_fit_noise():
    rows = _rows_from_heights([199, 180, 160, 140, 120, 105, 97], noise=0.02)
    trend = D.pitch_trend(rows)
    assert trend["n_slips"] == 0


def test_pitch_trend_flags_a_two_x_index_slip():
    rows = _rows_from_heights([199, 180, 160, 140, 120, 105, 97], slip_at=3)
    trend = D.pitch_trend(rows)
    assert trend["n_slips"] == 1
    slip = trend["slips"][0]
    # the slip is the 160 -> 140 step; the observed ratio is ~2x the prediction
    assert slip["from_h_cam_mm"] == pytest.approx(160.0)
    assert slip["slip_ratio"] > D.SLIP_FACTOR


def test_pitch_trend_reports_a_non_monotonic_sequence():
    rows = _rows_from_heights([199, 180, 160, 140, 120, 105, 97])
    rows[3]["pitch_px"] = rows[2]["pitch_px"] - 1.0     # pitch falls while we descend
    trend = D.pitch_trend(rows)
    assert trend["monotonic"] is False


def test_pitch_trend_sorts_by_true_height():
    # an IK-limited step can make the commanded order differ from the true order
    rows = _rows_from_heights([199, 105, 180, 97])
    trend = D.pitch_trend(rows)
    assert trend["monotonic"] is True
    assert trend["n_slips"] == 0


def test_pitch_trend_skips_rows_without_a_pitch():
    rows = _rows_from_heights([199, 180, 160])
    rows[1]["pitch_px"] = None
    trend = D.pitch_trend(rows)
    assert trend["n_steps"] == 2
    assert trend["n_skipped"] == 1


# ------------------------------------------------------------------ stop rule
def test_stop_rule_stops_at_target():
    assert D.stop_rule(20.0, 18.5).action == "continue"
    d = D.stop_rule(18.4, 18.5)
    assert d.action == "stop" and d.confirmed
    d = D.stop_rule(18.5, 18.5)
    assert d.action == "stop" and d.confirmed


def test_stop_rule_retries_then_aborts_without_an_estimate():
    d = D.stop_rule(None, 16.0, misses=0)
    assert d.action == "continue" and d.retry and not d.confirmed
    d = D.stop_rule(None, 16.0, misses=1)
    assert d.action == "continue" and d.retry
    d = D.stop_rule(None, 16.0, misses=2)
    assert d.action == "abort" and "no_estimate" in d.reason


def test_stop_rule_aborts_when_the_estimate_rises():
    d = D.stop_rule(40.0, 16.0, prev_est_mm=30.0, prev_cmd_mm=50.0, cmd_mm=44.0)
    assert d.action == "abort"
    assert "rose" in d.reason


def test_stop_rule_aborts_on_a_jump():
    # an index slip at mid range: the estimate halves in one 6 mm step (a half-pitch
    # lock).  A 30 mm drop on a 60 mm estimate is 50 %, far beyond what the move
    # explains, so it is a detector failure and the square is aborted, not smoothed.
    d = D.stop_rule(30.0, 16.0, prev_est_mm=60.0, prev_cmd_mm=66.0, cmd_mm=60.0)
    assert d.action == "abort"
    assert "jumped" in d.reason


def test_stop_rule_does_not_trip_on_a_normal_step_near_the_bottom():
    # 6 mm out of 10 mm is 60 % - above the 30 % fraction, but exactly what the
    # commanded move predicts, so it must NOT be called a slip.
    d = D.stop_rule(10.0, 4.0, prev_est_mm=16.0, prev_cmd_mm=16.0, cmd_mm=10.0)
    assert d.action == "continue", d.reason


def test_stop_rule_stop_wins_over_jump_detection():
    # the final step can be a big relative change; a correct stop is a stop
    d = D.stop_rule(6.0, 10.6, prev_est_mm=12.0, prev_cmd_mm=12.0, cmd_mm=10.6)
    assert d.action == "stop"


# ------------------------------------------------------------------ step guard
def test_next_command_is_bounded():
    assert D.next_command_z(113.3, 10.6, 6.0) == pytest.approx(107.3)
    assert D.next_command_z(12.0, 10.6, 6.0) == pytest.approx(10.6)   # never below


def test_next_command_does_not_overshoot_the_target():
    cmd = 113.3
    for _ in range(100):
        nxt = D.next_command_z(cmd, 16.0, 6.0)
        assert nxt >= 16.0 - 1e-9
        if abs(nxt - cmd) < 1e-9:
            break
        cmd = nxt
    assert cmd == pytest.approx(16.0)


def test_under_drive_guard():
    assert D.under_drive(10.6, 10.6) is True
    assert D.under_drive(8.7, 10.6) is True          # 1.9 mm below: allowed
    assert D.under_drive(8.5, 10.6) is False         # 2.1 mm below: violation
    assert D.under_drive(10.6, 10.6, allowed_mm=0.0) is True


# ------------------------------------------------------------------ arithmetic
def test_fk_stop_replays_the_measured_trajectory():
    # chain FK reads high (the calibration tool-frame offset), so it keeps
    # descending past the target and lands low: that is the whole point of the
    # contrast against the grid, which sees the board.
    rows = [{"step": 0, "cmd_tip_mm": 20.0, "fk_chain_mm": 31.0, "truth_tip_mm": 20.0},
            {"step": 1, "cmd_tip_mm": 14.0, "fk_chain_mm": 25.0, "truth_tip_mm": 14.0},
            {"step": 2, "cmd_tip_mm": 10.6, "fk_chain_mm": 21.6, "truth_tip_mm": 10.6}]
    assert D.fk_stop(rows, 16.0, "fk_chain_mm") is None   # never believes it arrived
    hit = D.fk_stop(rows, 22.0, "fk_chain_mm")
    assert hit["step"] == 2
    assert hit["truth_tip_mm"] - 22.0 == pytest.approx(-11.4)
    assert D.fk_stop(rows, 5.0, "fk_chain_mm") is None


def test_stats_are_absolute_for_max():
    st = D.stats([-2.0, 0.5, 1.0])
    assert st["n"] == 3
    assert st["max"] == pytest.approx(2.0)
    assert st["p50"] == pytest.approx(0.5)
    assert D.stats([None, None])["n"] == 0
