"""#25 contract 2/6 - the compiled camera sits where the profile says it does.

The reference mount is the accepted B5 arrangement: a camera rigidly fixed to
``so101:gripper``, given in ``tool_reference`` and ported into the body frame.
This test compiles the scene and measures the camera *in that body frame* at
three quite different joint configurations.  A body-fixed camera must move with
the body, so the body-frame pose must be invariant; and it must equal the
declared mount, which is what catches a camera accidentally placed relative to
the site, a swapped mount, or a mount whose fov is the stock 36 deg.

The deliberate regression at the bottom compiles the *4c* mount (a labelled
experiment) and asserts the reference expectation then fails.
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
import rig_profile as RP    # noqa: E402

TOL_MM = 1e-3
TOL_AXIS = 1e-6


def _assert_reference_mount(payload: dict) -> None:
    """The one assertion set; used positively and, deliberately, negatively."""
    assert payload["camera_source"] == "reference"
    declared = payload["declared"]["reference"]
    for name, row in payload["configs"].items():
        for i in range(3):
            assert row["pos_mm"][i] == pytest.approx(declared["pos_mm"][i], abs=TOL_MM), \
                f"{name}: camera x/y/z {i} is not the declared mount"
        for i in range(6):
            assert row["xyaxes"][i] == pytest.approx(declared["xyaxes"][i], abs=TOL_AXIS), \
                f"{name}: camera axis {i} is not the declared mount"
    assert payload["fovy_model"] == pytest.approx(47.0, abs=1e-9)
    assert payload["fovy_scene"] == pytest.approx(47.0, abs=1e-9)
    # f = 240 / tan(47/2): the metrology lens, never the stock 36 deg lens
    assert payload["focal_model_px"] == pytest.approx(240.0 / math.tan(math.radians(23.5)),
                                                      abs=0.05)
    assert payload["focal_model_px"] != pytest.approx(240.0 / math.tan(math.radians(18.0)),
                                                      abs=5.0)


def test_reference_mount_is_body_fixed_and_declared():
    payload = PROBE.run("mount")
    _assert_reference_mount(payload)
    # rigid: every joint configuration must agree with every other
    pos = [row["pos_mm"] for row in payload["configs"].values()]
    for other in pos[1:]:
        for a, b in zip(pos[0], other):
            assert a == pytest.approx(b, abs=TOL_MM)


def test_reference_mount_is_not_the_4c_mount():
    payload = PROBE.run("mount")
    four_c = payload["declared"]["measured_4c"]["pos_mm"]
    ref = payload["declared"]["reference"]["pos_mm"]
    gap = sum((a - b) ** 2 for a, b in zip(ref, four_c)) ** 0.5
    assert gap > 50.0, f"the two mounted cameras only differ by {gap:.2f} mm"


# ------------------------------------------------- deliberate regression
def test_regression_swapping_the_render_to_4c_fails_the_reference_contract():
    """Compile the 4c mount under reference optics and prove the contract fails."""
    payload = PROBE.run("mount", {"ROBOT_WRIST_CAMERA": "4c",
                                  "RIG_EXPERIMENT_LABEL": "regression-mount-4c"})
    assert payload["camera_source"] == "4c"
    with pytest.raises(AssertionError):
        _assert_reference_mount(payload)


def test_regression_stock_fovea_fails_the_metrology_lens():
    """A 36 deg stock lens (f = 739 px) must fail against the declared 552 px."""
    assert 240.0 / math.tan(math.radians(18.0)) == pytest.approx(738.8, abs=0.2)
    with pytest.raises(AssertionError):
        assert 240.0 / math.tan(math.radians(18.0)) == pytest.approx(
            240.0 / math.tan(math.radians(23.5)), abs=0.05)
