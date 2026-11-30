"""Pin the film's one rotation, and only that rotation (task 35b).

The aim film's presentation transform is fixed by the console:
``live_config.json`` ``rotate_deg: 90``, applied by ``Live._orient`` as
``cv2.ROTATE_90_CLOCKWISE``.  Every overlay pixel must use the exact map of that
operation, ``(u, v) -> (H - 1 - v, u)`` for a landscape ``H`` x ``W`` source
(the same map ``live/target_overlay.py::draw.to_portrait`` uses).

These tests pin the map two ways: against ``cv2.rotate`` itself with single
pixels, and against a real printed marker imaged at a known pixel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "live"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import task35b_rotation as t35b  # noqa: E402


H_LAND, W_LAND = 480, 640


def test_point_map_matches_cv2_rotate_for_single_pixels():
    """The documented map is exactly what cv2.ROTATE_90_CLOCKWISE does."""
    points = [(0, 0), (639, 0), (0, 479), (639, 479), (123, 456), (320, 240)]
    img = np.zeros((H_LAND, W_LAND, 3), np.uint8)
    for u, v in points:
        img[v, u] = 255
    rotated = t35b.orient_image(img, 90)
    assert rotated.shape[:2] == (W_LAND, H_LAND)
    for u, v in points:
        nu, nv = t35b.orient_point((u, v), H_LAND, W_LAND, 90)
        # exactly one lit pixel at the mapped location, and it is the only one
        assert rotated[int(round(nv)), int(round(nu))].tolist() == [255, 255, 255]
    assert int(rotated.any(axis=2).sum()) == len(points)


def test_documented_pixel_is_a_literal():
    """Guard the literal numbers in the report: (100, 80) -> (399, 100)."""
    assert t35b.orient_point((100, 80), H_LAND, W_LAND, 90) == (399.0, 100.0)


def test_live_console_rotation_is_90_and_supported():
    cfg = json.loads((ROOT / "live" / "live_config.json").read_text())
    deg = int(cfg["rotate_deg"]) % 360
    assert deg == 90, "the console presentation this film mirrors is rotate_deg 90"
    assert t35b.orient_image(np.zeros((2, 2, 3), np.uint8), deg).shape[:2] == (2, 2)


def _synthetic_marker(cx: int, cy: int) -> np.ndarray:
    """A 640x480 frame with ArUco id 19 centred on (cx, cy)."""
    from chess_sim import fiducials
    marker = cv2.aruco.generateImageMarker(fiducials._dictionary(), 19, 200)
    frame = np.full((H_LAND, W_LAND), 250, np.uint8)
    x0, y0 = cx - 100, cy - 100
    assert 40 <= x0 and x0 + 200 <= W_LAND - 40
    assert 40 <= y0 and y0 + 200 <= H_LAND - 40
    frame[y0:y0 + 200, x0:x0 + 200] = marker
    return frame


def _detect_centres(image: np.ndarray) -> dict[int, np.ndarray]:
    from chess_sim import fiducials
    rgb = np.dstack([image, image, image]) if image.ndim == 2 else image
    return {int(d.marker_id): np.asarray(d.corners, float).mean(axis=0)
            for d in fiducials.detect_markers(rgb)}


@pytest.mark.parametrize("centre", [(220, 150), (400, 260)])
def test_known_marker_lands_on_the_documented_pixel(centre):
    frame = _synthetic_marker(*centre)
    before = _detect_centres(frame)
    assert set(before) == {19}, f"synthetic marker not detected: {before.keys()}"
    # the marker is where we put it, within half a pixel
    assert np.linalg.norm(before[19] - np.asarray(centre, float)) < 1.0

    rotated = t35b.orient_image(frame, 90)
    after = _detect_centres(rotated)
    assert set(after) == {19}

    expected = np.asarray(t35b.orient_point(tuple(before[19]), H_LAND, W_LAND, 90))
    assert np.linalg.norm(after[19] - expected) < 1.0, (
        f"marker 19 landed at {after[19]} but the map says {expected}")
    # and the documented closed form, spelled out
    assert abs(after[19][0] - (H_LAND - 1 - before[19][1])) < 1.0
    assert abs(after[19][1] - before[19][0]) < 1.0


def test_rotate_180_and_270_maps_are_consistent_with_cv2():
    img = np.zeros((H_LAND, W_LAND, 3), np.uint8)
    for u, v in [(10, 20), (300, 400)]:
        img[v, u] = 255
    for deg in (180, 270):
        rot = t35b.orient_image(img, deg)
        for u, v in [(10, 20), (300, 400)]:
            nu, nv = t35b.orient_point((u, v), H_LAND, W_LAND, deg)
            assert rot[int(round(nv)), int(round(nu))].tolist() == [255, 255, 255]
