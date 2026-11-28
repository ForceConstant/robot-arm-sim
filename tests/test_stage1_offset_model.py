"""Height-dependent Stage 1 offset model: deterministic, no arm motion.

Pins piecewise-linear interpolation, clamping, and the bounded correction that
uses O(z) rather than a single constant.  Uses the shape of the measured sag
(~+4..8 mm x shift over a 20 mm drop) without importing any project runtime.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

import stage1_offset_model as m  # noqa: E402


def _model():
    return m.HeightOffsetModel([
        m.Sample(120.0, (41.6, -48.6), 3.4, 4),
        m.Sample(110.0, (45.5, -49.3), 3.0, 4),
        m.Sample(100.0, (47.7, -44.8), 2.8, 4),
    ])


def test_interpolates_between_samples():
    model = _model()
    assert model.at(120.0) == (41.6, -48.6)
    assert model.at(110.0) == (45.5, -49.3)
    got = model.at(115.0)
    assert math.isclose(got[0], 43.55, abs_tol=1e-9)
    assert math.isclose(got[1], -48.95, abs_tol=1e-9)


def test_clamps_outside_measured_corridor():
    model = _model()
    assert model.at(200.0) == (41.6, -48.6)
    assert model.at(50.0) == (47.7, -44.8)
    assert model.corridor() == (100.0, 120.0)


def test_rejects_single_sample():
    try:
        m.HeightOffsetModel([m.Sample(120.0, (0.0, 0.0), 1.0, 2)])
    except ValueError:
        return
    raise AssertionError('single sample must be refused')


def test_correction_uses_height_offset_and_stays_bounded():
    # gaze (-23.8, 25.4), target e5 (14,14), O(110) = (45.5,-49.3):
    # desired gaze = (-31.5, 63.3) => residual (-7.7, 37.9), capped at 25 mm.
    d = m.plan_correction((-23.8, 25.4), (14.0, 14.0), (45.5, -49.3))
    assert math.hypot(*d) <= m.MAX_STEP_MM + 1e-9
    assert d[0] < 0 and d[1] > 0


def test_final_small_step_overshoots_once():
    d = m.plan_correction((-31.5, 62.0), (14.0, 14.0), (45.5, -49.3),
                          last=True)
    assert math.hypot(*d) > 6.0  # bounded residual plus overshoot excursion
    assert d[1] > 0


def test_declared_gate_unchanged():
    assert m.FINAL_GATE_MM == 3.0
    assert m.MAX_ITERATIONS == 6
    assert m.Z_DRIFT_STOP_MM == 25.0
