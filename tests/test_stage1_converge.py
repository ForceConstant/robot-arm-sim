"""Stage 1 fixed-pose convergence primitive: deterministic, no arm motion.

Pins the declared gate (3 mm), iteration cap (6), bounded corrections,
overshoot-then-return for deadband-sized errors, and the three stop rules.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import stage1_converge as conv  # noqa: E402


def _model(start_mm, *, noise=((0.0, 0.0),), landing=1.0):
    """Pure simulated measurements: corrections land with optional noise."""
    state = {"error": [float(start_mm[0]), float(start_mm[1])], "n": 0}

    def measure():
        sample = noise[min(state["n"], len(noise) - 1)]
        state["n"] += 1
        return (state["error"][0] + sample[0], state["error"][1] + sample[1])

    def apply(correction):
        state["error"][0] -= correction[0] * landing
        state["error"][1] -= correction[1] * landing

    return measure, apply, state


def test_gate_and_cap_are_declared_values():
    assert conv.FINAL_GATE_MM == 3.0
    assert conv.MAX_ITERATIONS == 6
    assert conv.DEADBAND_MM == 4.0
    assert conv.OVERSHOOT_MM == 6.0


def test_bounded_correction_never_exceeds_step_cap():
    for error in [(100.0, 0.0), (0.0, -80.0), (70.0, 70.0)]:
        dx, dy = conv.plan_correction(error)
        assert math.hypot(dx, dy) <= conv.MAX_STEP_MM + 1e-9
        assert dx * error[0] + dy * error[1] >= 0.0


def test_converges_from_a_large_offset_within_cap():
    measure, apply, _ = _model((30.0, -18.0))
    result = conv.run(measure, apply_fn=apply)
    assert result["status"] == "converged", result
    assert result["final_error_mm"] <= conv.FINAL_GATE_MM
    assert result["iterations"] <= conv.MAX_ITERATIONS
    assert math.isclose(result["before_mm"], math.hypot(30.0, 18.0), abs_tol=0.1)


def test_final_small_step_overshoots_then_returns():
    measure, apply, _ = _model((3.6, 0.0))
    result = conv.run(measure, apply_fn=apply)
    assert result["status"] == "converged", result
    assert result["overshoots"] == 1
    assert any(s.note == "overshoot" for s in result["history"])


def test_stall_is_named_instead_of_grinding():
    # Commanded corrections have no effect (deadband / jam): the post-correction
    # measurement stays put, so the primitive stops instead of grinding.
    def measure():
        return (10.0, 0.0)

    result = conv.run(measure, apply_fn=lambda _correction: None)
    assert result["status"] == "stalled"
    assert result["final_error_mm"] == 10.0


def test_lost_detection_stops_immediately():
    calls = {"n": 0}

    def measure():
        calls["n"] += 1
        return None if calls["n"] == 2 else (20.0, 0.0)

    result = conv.run(measure)
    assert result["status"] == "lost"
    assert result["iterations"] == 1


def test_commands_target_not_measured_pose():
    """One correction must equal the bounded residual, with no pose feedback."""
    dx, dy = conv.plan_correction((12.0, -5.0), gain=1.0, max_step_mm=100.0)
    assert math.isclose(dx, 12.0, abs_tol=1e-9)
    assert math.isclose(dy, -5.0, abs_tol=1e-9)
