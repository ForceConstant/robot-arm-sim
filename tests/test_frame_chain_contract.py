"""#25 contract 5/6 - chain -> tool -> tip -> camera compose to the compiled model.

The rig has two declarations of the same chain, in two frames:

  ``tool.tip_in_chain_m``    the jaw tip, 110.45 mm along the chain body's -z;
  ``capture.camera_in_tool`` the calibrated lens, a full 4x4 in the body frame;
  ``gripperframe``           the site the sim's IK and grasp code work on.

This test composes them and compares with the *compiled* model, so the numbers
and the geometry cannot drift apart.  It also records the frame relationship
explicitly: the sim compiles ``gripperframe`` at the declared tip (0.000 mm of
translation between "tip" and "site"), and the camera is a rigid body-fixed
mount, not a site offset.

Regression: dropping the chain/site transform (using a zero tip) must fail.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _rigprobe as PROBE  # noqa: E402
from chess_sim import rig  # noqa: E402

TOL_M = 1e-6


def test_site_is_the_declared_tip_in_the_chain_body_frame():
    payload = PROBE.run("chain")
    tip = payload["tip_local_m"]
    site = payload["site_local_m"]
    for a, b in zip(site, tip):
        assert a == pytest.approx(b, abs=TOL_M), \
            f"compiled gripperframe at {site} m, declared tip at {tip} m"
    # the named translation between "tip" and "sim site" is zero, measured -
    # not the 71.24 mm the brief assumed; the real 110.45 mm is the chain->tip
    # distance along the body's -z, which is what tip_local_m records.
    assert payload["site_tip_gap_mm"] == pytest.approx(0.0, abs=1e-4)
    assert abs(payload["tip_local_m"][2]) == pytest.approx(0.11045, abs=1e-9)
    assert payload["site_local_m"][2] == pytest.approx(-0.11045, abs=1e-9)


def test_site_rotation_is_the_declared_quarter_turn():
    payload = PROBE.run("chain")
    R = payload["site_R_in_body"]
    # R maps site axes into the body frame; a rigid rotation: orthonormal, det +1
    det = (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
           - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
           + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))
    assert det == pytest.approx(1.0, abs=1e-6)
    # +x of the site (approach axis) is -z of the body
    assert R[0][0] == pytest.approx(0.0, abs=1e-9)
    assert R[1][0] == pytest.approx(0.0, abs=1e-9)
    assert R[2][0] == pytest.approx(-1.0, abs=1e-9)


def test_deep_geometry_numbers_are_the_committed_ones():
    payload = PROBE.run("chain")
    assert rig.mount_gap_mm() == pytest.approx(158.745, abs=1e-6)
    assert rig.parked_tip_mm() == pytest.approx(84.533, abs=1e-6)
    assert payload["mount_gap_mm"] == pytest.approx(158.745, abs=1e-6)
    assert payload["parked_tip_mm"] == pytest.approx(84.533, abs=1e-6)


def test_camera_mount_composes_through_the_tool_frame():
    from chess_sim import tool_reference
    payload = PROBE.run("mount")
    declared = payload["declared"]["reference"]["pos_mm"]
    measured = payload["configs"]["over_e4"]["pos_mm"]
    for a, b in zip(measured, declared):
        assert a == pytest.approx(b, abs=1e-3)
    # camera_in_tool is the 4c lens, a different rigid mount; it must be
    # recoverable as a 4x4 with a unit determinant, not a site-relative offset
    cam = rig.camera_in_tool()
    R = [row[:3] for row in cam[:3]]
    det = (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
           - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
           + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))
    assert det == pytest.approx(1.0, abs=1e-6)
    assert cam[3] == [0.0, 0.0, 0.0, 1.0]
    # the 4c lens and the reference mount are different rigid mounts, not the
    # same pose in two frames: name the distance explicitly
    lens_mm = [cam[i][3] * 1000.0 for i in range(3)]
    gap = sum((a - b) ** 2 for a, b in zip(lens_mm, declared)) ** 0.5
    assert gap > 50.0, f"4c lens and reference mount are only {gap:.2f} mm apart"
    assert tool_reference.fovy_deg() == pytest.approx(32.14448310040661, abs=1e-9)


# ------------------------------------------------- deliberate regression
def _compose(site_local, tip_m):
    return [site_local[i] - (0.0 if i < 2 else tip_m) for i in range(3)]


def test_regression_dropping_the_chain_site_transform_fails():
    payload = PROBE.run("chain")
    site = payload["site_local_m"]
    tip = payload["tip_local_m"]
    dropped = [site[0], site[1], 0.0]              # transform dropped: no -z
    with pytest.raises(AssertionError):
        for a, b in zip(dropped, tip):
            assert a == pytest.approx(b, abs=TOL_M)
    err_mm = abs(dropped[2] - tip[2]) * 1000.0
    assert err_mm == pytest.approx(110.45, abs=1e-6)
