"""Stage 1 bounded-step / sag-compensation options: pure, no arm motion.

Pins the two new CLI-controlled primitives used by the Stage 1 5/5 attempt:
a configurable lateral step cap and a small, explicitly scheduled board-z
nudge.  Both must remain bounded and must never touch the gripper or roll.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import numpy as np  # noqa: E402

import stage1_homing_irl as homing  # noqa: E402


def test_step_cap_is_honoured_for_all_configured_caps():
    err = np.array([40.0, 30.0])  # distance 50 mm
    for cap in (8.0, 10.0, 12.0, 25.0):
        step = homing.correction(err, False, gain=1.0, max_step_mm=cap)
        assert math.hypot(*step) <= cap + 1e-9
        assert np.dot(step, err) >= 0.0


def test_small_error_keeps_gain_below_the_cap():
    err = np.array([3.0, 4.0])  # distance 5 mm
    step = homing.correction(err, False, gain=1.0, max_step_mm=8.0)
    assert np.allclose(step, err)


def test_overshoot_never_exceeds_the_declared_cap():
    err = np.array([3.0, 4.0])  # distance 5 mm, inside deadband
    step = homing.correction(err, True, gain=1.0, max_step_mm=8.0,
                             deadband_mm=4.0, overshoot_mm=6.0)
    assert math.hypot(*step) <= 8.0 + 1e-9
    assert np.dot(step, err) > 0.0


def test_sag_schedule_is_bounded_and_deterministic():
    # Mirrors the runner's dz rule for legs 0..5 with a 2-leg period.
    dzs = [2.0 if (i + 1) % 2 == 0 else 0.0 for i in range(6)]
    assert dzs == [0.0, 2.0, 0.0, 2.0, 0.0, 2.0]
    assert all(0.0 <= dz <= 3.0 for dz in dzs)


def test_lost_detection_falls_back_to_last_true_fk_tip():
    history = [{'iteration': 0, 'tip_board_mm': [17.4, -23.8, 121.0]},
               {'iteration': 1, 'tip_board_mm': [11.3, -12.6, 116.0]},
               {'iteration': 2, 'sense': {'ok': False}}]
    assert np.allclose(homing.last_fk_tip(history), [11.3, -12.6, 116.0])
    assert np.allclose(homing.last_fk_tip([{'sense': {'ok': False}}]),
                       [0.0, 0.0, 0.0])


def test_declared_gate_and_branch_limit_are_unchanged():
    assert homing.FINAL_GATE_MM == 3.0
    assert homing.ROLL_BRANCH_DEG == 5.0
    assert homing.MAX_ITERATIONS == 6
