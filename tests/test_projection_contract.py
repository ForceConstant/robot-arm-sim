"""#25 contract 3/6 - rendered projection agrees with the declared optics.

The camera compiles at *one* fovy and the consumer projects with *one* focal.
Those must be the same number, at several depths and off-axis, or a target on
screen and a target in millimetres come from two different cameras - the exact
failure that put Stage 5b 12-42 mm high.

Positive cases:
  * reference mount: compiled fovy 47 deg, f = 552.0 px;
  * 4c mount (labelled): compiled fovy 32.1445 deg, f = 833 px scaled to 480 px.

Regression: projecting the 4c render with the reference 47 deg lens must put an
off-axis point more than 3 px away - so a consumer that "just uses the default"
cannot pass.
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

MAX_PX = 1e-3   # the profile stores the focal to 4 dp


def _assert_projection_matches(payload: dict, *, declared_fovy: float) -> None:
    assert payload["fovy_model"] == pytest.approx(declared_fovy, abs=1e-6), \
        f"compiled fovy {payload['fovy_model']} is not the declared {declared_fovy}"
    # the profile stores the focal to 4 dp; the compiled camera is exact
    assert payload["fx_model"] == pytest.approx(payload["fx_profile"], abs=0.01)
    for model, profile, canon in zip(payload["pred_model"], payload["pred_profile"],
                                     payload["canonical"]):
        for i in range(2):
            assert model[i] == pytest.approx(profile[i], abs=MAX_PX), \
                "declared focal disagrees with the compiled fovy"
            assert model[i] == pytest.approx(canon[i], abs=1e-3), \
                "the project's canonical projection disagrees with the compiled camera"
    # off-axis really is off-axis: the points are not bunched at the centre
    assert abs(payload["pred_model"][-1][0] - 320.0) > 40.0


def test_reference_projection_uses_the_declared_focal():
    payload = PROBE.run("projection")
    _assert_projection_matches(payload, declared_fovy=47.0)
    assert payload["fx_profile"] == pytest.approx(551.9622, abs=0.05)


def test_measured_mount_projection_uses_the_measured_lens():
    payload = PROBE.run("projection", {"ROBOT_WRIST_CAMERA": "4c",
                                       "RIG_EXPERIMENT_LABEL": "regression-4c"})
    assert payload["fovy_model"] == pytest.approx(32.1445, abs=1e-3)
    assert payload["fovy_measured_declared"] == pytest.approx(32.1445, abs=1e-3)


# ------------------------------------------------- deliberate regression
def _worst_px(payload: dict) -> float:
    worst = 0.0
    for cam in payload["rows"]:
        x, y, z = cam["cam"]
        depth = -z
        u47 = 320.0 + payload["fx_47"] * x / depth
        u_model = 320.0 + payload["fx_model"] * x / depth
        worst = max(worst, abs(u47 - u_model))
    return worst


def test_regression_restoring_47_deg_against_measured_optics_fails():
    """A consumer that keeps 47 deg while the camera compiles the measured lens."""
    payload = PROBE.run("projection", {"ROBOT_WRIST_CAMERA": "4c",
                                       "RIG_EXPERIMENT_LABEL": "regression-47"})
    worst = _worst_px(payload)
    # the nearest point is 0.35 of the focal length off axis, so a 833 -> 552 px
    # focal change moves it by ~0.35 * 281 = 98 px. Guard both ends: a wrong
    # lens must be visibly wrong, and the size must match that arithmetic.
    assert worst > 3.0, "guard: the wrong fovy should be visibly wrong"
    assert worst == pytest.approx(98.4, abs=8.0), (
        f"{worst:.2f} px does not match 0.35 * (833.0 - 551.96) px")
    with pytest.raises(AssertionError):
        assert payload["fx_47"] == pytest.approx(payload["fx_model"], rel=1e-3)
