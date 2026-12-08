"""Task #54: the opt-in joint-boundary hardware-error profile.

These tests pin the arithmetic of ``chess_sim.servo_model`` and the two
invariants the sim gate depends on:

* ``ideal`` is exactly inert -- attaching it to the renderer cannot change the
  achieved joint state, the FK tip or the rendered frame;
* every non-ideal profile's constants come from the calibration sources named
  in the module, not from a fitted number.

Run on the BC-250: ``robot-arm-sim test tests/test_servo_model.py``.
"""
from __future__ import annotations

import os
import math
from pathlib import Path

import numpy as np
import pytest

# The renderer seam needs the committed reference rig pinned before
# ``chess_sim.gripper`` is first imported (``wrist_landscape`` exists only on the
# custom CAD gripper).  A whole-suite run may have imported chess_sim earlier,
# so the seam tests skip with a reason when that happened; everything else in
# this module is pure arithmetic.
_ROOT = Path(__file__).resolve().parents[1]
_PROFILE = _ROOT / "rig_profile" / "static.json"
if _PROFILE.exists():
    import json as _json
    _prof = _json.loads(_PROFILE.read_text())
    _tool, _cap = _prof.get("tool", {}), _prof.get("capture", {})
    os.environ.setdefault("ROBOT_GRIPPER", str(_tool.get("gripper")))
    if _tool.get("asset_pack"):
        os.environ.setdefault("ROBOT_GRIPPER_ASSETS",
                              str((_ROOT / _tool["asset_pack"]).resolve()))
    if _cap.get("camera_source"):
        os.environ.setdefault("ROBOT_WRIST_CAMERA", str(_cap["camera_source"]))
os.environ.setdefault("MUJOCO_GL", "egl")

from chess_sim.servo_model import (
    COUNTS_PER_REV,
    DEADBAND_COUNTS,
    DEG_PER_COUNT,
    JOINTS,
    ServoModel,
)

ARM = JOINTS[:5]


def _flat(value: float) -> np.ndarray:
    return np.full(len(JOINTS), float(value))


# -- ideal is inert ---------------------------------------------------------
def test_ideal_returns_command_exactly():
    model = ServoModel("ideal", seed=7)
    command = np.array([3.3, -55.1, 54.9, 0.2, -17.7, 40.0])
    for _ in range(5):
        got = model.apply(command)
        assert np.array_equal(got, command), "ideal must not alter a single bit"


def test_ideal_is_flagged_inert_and_draws_nothing():
    model = ServoModel("ideal")
    assert model.is_inert
    model.apply(_flat(10.0))
    assert model.move_index == 0, "ideal must not advance the settle seed"


def test_ideal_radians_wrapper_is_exact():
    model = ServoModel("ideal")
    command = np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.6])
    assert np.array_equal(model.apply_radians(command), command)


# -- quantisation -----------------------------------------------------------
def test_quantisation_lands_on_encoder_counts():
    model = ServoModel("measured-rig", seed=0, settle_sd_deg={j: 0.0 for j in JOINTS},
                       deadband_deg=0.0, quantize=True)
    model.reset(_flat(40.0))
    got = model.apply(np.array([41.234567, 42.345678, 43.456789,
                                44.567891, 45.678912, 40.0]))
    for value in got:
        counts = value / DEG_PER_COUNT
        assert abs(counts - round(counts)) < 1e-9, f"{value} is not on a count boundary"
    assert COUNTS_PER_REV == 4096


# -- deadband ---------------------------------------------------------------
def test_command_inside_deadband_does_not_move():
    model = ServoModel("measured-rig", seed=0, settle_sd_deg={j: 0.0 for j in JOINTS},
                       deadband_deg=DEADBAND_COUNTS * DEG_PER_COUNT, quantize=False)
    model.reset(_flat(40.0))
    got = model.apply(_flat(40.0 + 0.5))       # 0.5 deg < 0.879 deg band
    assert np.allclose(got, 40.0), "a sub-band command is ignored"


def test_command_outside_deadband_moves():
    model = ServoModel("measured-rig", seed=0, settle_sd_deg={j: 0.0 for j in JOINTS},
                       deadband_deg=DEADBAND_COUNTS * DEG_PER_COUNT, quantize=False)
    model.reset(_flat(40.0))
    got = model.apply(_flat(41.5))
    assert np.all(got > 40.5)


# -- direction-dependent play ----------------------------------------------
def test_measured_play_constants_are_the_calibration_values():
    model = ServoModel("measured-rig", seed=0)
    receipt = model.profile_receipt
    assert receipt["play_deg"]["elbow_flex"] == [1.715, 0.22]
    assert receipt["play_deg"]["shoulder_lift"] == [0.71, -0.16]


def test_play_lands_on_the_measured_side_of_the_target():
    model = ServoModel("measured-rig", seed=0, settle_sd_deg={j: 0.0 for j in JOINTS},
                       deadband_deg=0.0, quantize=False)
    model.reset(_flat(40.0))
    up = model.apply(_flat(41.0))
    # elbow +1.715, shoulder_lift +0.71, others symmetric half-band
    assert up[JOINTS.index("elbow_flex")] == pytest.approx(42.715)
    assert up[JOINTS.index("shoulder_lift")] == pytest.approx(41.71)
    assert up[JOINTS.index("shoulder_pan")] == pytest.approx(40.625)

    down = model.apply(_flat(40.0))
    assert down[JOINTS.index("elbow_flex")] == pytest.approx(40.22)
    assert down[JOINTS.index("shoulder_lift")] == pytest.approx(39.84)


def test_play_not_taken_up_means_no_motion():
    """A move smaller than the play band in that direction does not land."""
    model = ServoModel("population-p95", seed=0, settle_sd_deg={j: 0.0 for j in JOINTS},
                       deadband_deg=0.0, quantize=False)
    model.reset(_flat(40.0))
    # elbow symmetric band is 2.59 deg wide; a 1.0 deg move is inside it.
    got = model.apply(np.array([40.0, 40.0, 41.0, 40.0, 40.0, 40.0]))
    assert got[JOINTS.index("elbow_flex")] == pytest.approx(40.0)


# -- seeded settle scatter --------------------------------------------------
def test_seeded_settle_is_reproducible_and_seed_dependent():
    def run(seed: int) -> np.ndarray:
        model = ServoModel("measured-rig", seed=seed)
        model.reset(_flat(40.0))
        return model.apply(_flat(60.0))

    first = run(11)
    second = run(11)
    other = run(12)
    assert np.array_equal(first, second), "same seed must repeat exactly"
    assert not np.array_equal(first, other), "a different seed must draw differently"


def test_settle_only_moves_joints_that_moved():
    model = ServoModel("measured-rig", seed=3, deadband_deg=0.0, quantize=False)
    model.reset(_flat(40.0))
    got = model.apply(_flat(40.0))          # nothing moves
    assert np.allclose(got, 40.0), "a held pose does not gain settle noise"


# -- populations differ from measured data ---------------------------------
def test_population_profile_uses_all_joint_medians():
    model = ServoModel("population-p95")
    receipt = model.profile_receipt
    assert receipt["play_deg"]["elbow_flex"] == [-1.295, 1.295]
    assert receipt["play_deg"]["shoulder_lift"] == [-0.395, 0.395]
    assert receipt["settle_sd_deg"]["elbow_flex"] == 0.42


def test_measured_profile_labels_unmeasured_joints():
    receipt = ServoModel("measured-rig").profile_receipt
    provenance = receipt["provenance"]["play_deg"]
    assert provenance["shoulder_pan"].startswith("UNMEASURED")
    assert "play_model.json" in provenance["elbow_flex"]


# -- renderer seam ----------------------------------------------------------
def _reference_rig_available() -> bool:
    try:
        from chess_sim import gripper as _g
    except Exception:
        return False
    return bool(getattr(_g, "CUSTOM", False))


def test_renderer_ideal_model_is_byte_identical():
    """The seam itself: attaching an ideal model changes no qpos and no tip."""
    pytest.importorskip("mujoco")
    if not _reference_rig_available():
        pytest.skip("chess_sim.gripper was imported before the reference rig was "
                    "pinned; the model has no 'wrist_landscape' camera")
    import sys

    sys.path.insert(0, str(_ROOT / "tools"))
    import review_film as rf

    renderer = rf.ReviewRenderer()
    renderer.set_servo_model(None)
    without = renderer.pose("e4", 80.0)
    renderer.set_servo_model(ServoModel("ideal", seed=99))
    with_ideal = renderer.pose("e4", 80.0)
    assert with_ideal["qpos"] == without["qpos"]
    assert with_ideal["tip_world_mm"] == without["tip_world_mm"]
    assert with_ideal["ik_error_mm"] == without["ik_error_mm"]
    assert "servo" not in with_ideal, "ideal must not add a servo receipt"


def test_renderer_measured_model_changes_the_achieved_state():
    pytest.importorskip("mujoco")
    if not _reference_rig_available():
        pytest.skip("chess_sim.gripper was imported before the reference rig was "
                    "pinned; the model has no 'wrist_landscape' camera")
    import sys

    sys.path.insert(0, str(_ROOT / "tools"))
    import review_film as rf

    renderer = rf.ReviewRenderer()
    renderer.set_servo_model(None)
    planned = renderer.pose("e4", 80.0)
    renderer.set_servo_model(ServoModel("measured-rig", seed=5))
    achieved = renderer.pose("e4", 80.0)
    assert achieved["qpos"] != planned["qpos"], "achieved state must differ"
    assert "servo" in achieved
    assert achieved["servo"]["profile"] == "measured-rig"
    tilt = math.radians(0.0)  # keep the import used on minimal builds
    assert tilt == 0.0
