"""Aim pixel column: a bad marker solve is not a pixel measurement.

Regression for the 2026-11-27b aim sweep.  Two-tag board solves at 1597.8 px
(a3 tip) and 942.2 px (a4 aim) projected the square centre off the 640x480
image and produced 611 / 1046 px "measurements", while the millimetre legs on
those same squares were normal.  The plane tracker already refuses solves above
6 px RMS; the diagnostic pixel column used to quote them.  These tests pin the
shared validity rule and the off-image refusal without needing an arm.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import aim_squares as sweep  # noqa: E402


def test_bad_two_tag_solve_is_named_and_gated():
    # Exact shape of the corrupted receipt solves: two ids, huge reprojection.
    for rms in (1597.842, 942.228, 141.274, 52.092):
        ok, reason = sweep.marker_solve_valid(
            {"rms_px": rms, "ids": [11, 12]})
        assert not ok
        assert "px gate" in reason
        assert str(rms) in reason or f"{rms:.3f}" in reason


def test_clean_multi_tag_solve_is_accepted():
    ok, reason = sweep.marker_solve_valid(
        {"rms_px": 1.61, "ids": [5, 6, 7]})
    assert ok, reason
    assert reason == ""


def test_one_tag_and_missing_rms_are_not_pixel_truth():
    assert not sweep.marker_solve_valid({"rms_px": 0.4, "ids": [7]})[0]
    assert not sweep.marker_solve_valid({"ids": [5, 6]})[0]
    assert not sweep.marker_solve_valid(
        {"rms_px": float("nan"), "ids": [5, 6]})[0]


def test_off_image_projection_is_refused():
    # The exact off-image centres recorded in the corrupted receipt.
    assert not sweep.projected_in_frame([271.09, -337.83], 640, 480)
    assert not sweep.projected_in_frame([670.12, 1202.25], 640, 480)
    assert sweep.projected_in_frame([209.04, 263.87], 640, 480)
    assert np.isfinite(sweep.BOARD_SOLVE_MAX_RMS_PX)
