"""Tests for live/edge_locate.py (task 50).

Two cases:
* a synthetic checkerboard rendered with the printed face's own geometry
  (28 mm cells, a 20 mm dark block inside each light cell, which is what makes
  the 4 mm bright margin) under a known homography - the answer is exact, so
  the tolerance can be a fraction of a cell;
* a real captured frame (reports/task50_fixture.png) whose square centre was
  solved independently from the four ArUco tags on the same frame, so a
  regression shows up in millimetres rather than in pixels.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'live'))

import edge_locate as el  # noqa: E402

CELL_MM = 28.0
MARKER_MM = 20.0
SCALE = 6.0                     # px per mm in the synthetic board


def _homography(scale: float, angle_deg: float, shift,
                persp=(0.0, 0.0)) -> np.ndarray:
    """Board millimetres -> image pixels, with a real projective term."""
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    rot = np.array([[c, -s], [s, c]]) * scale
    return np.array([[rot[0, 0], rot[0, 1], shift[0]],
                     [rot[1, 0], rot[1, 1], shift[1]],
                     [persp[0], persp[1], 1.0]])


def _warp(H: np.ndarray, points) -> np.ndarray:
    pts = np.asarray(points, float).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def synth_frame(scale=SCALE, angle_deg=11.0, size=(900, 900),
                persp=(6e-5, -4e-5)):
    """Render the printed face's local pattern around the board centre."""
    H = _homography(scale, angle_deg, (size[1] / 2, size[0] / 2), persp)
    image = np.full((size[0], size[1]), 26, np.uint8)
    for rank in range(-4, 4):
        for col in range(-4, 4):
            x0, y0 = col * CELL_MM, rank * CELL_MM
            quad = _warp(H, [(x0, y0), (x0 + CELL_MM, y0),
                             (x0 + CELL_MM, y0 + CELL_MM), (x0, y0 + CELL_MM)])
            if (col + rank) % 2 == 0:
                cv2.fillPoly(image, [np.round(quad).astype(np.int32)], 26)
            else:
                cv2.fillPoly(image, [np.round(quad).astype(np.int32)], 236)
                h = MARKER_MM / 2
                cx, cy = x0 + CELL_MM / 2, y0 + CELL_MM / 2
                inner = _warp(H, [(cx - h, cy - h), (cx + h, cy - h),
                                  (cx + h, cy + h), (cx - h, cy + h)])
                cv2.fillPoly(image, [np.round(inner).astype(np.int32)], 26)
    return cv2.GaussianBlur(image, (3, 3), 0.8), H


def test_synthetic_square_centre_is_exact():
    gray, H = synth_frame()
    lines = el.detect_bands(gray)
    assert len(lines) >= 4, f'only {len(lines)} strips detected'
    cell_px = CELL_MM * SCALE
    # Floor of this method is ~2-3 % of a cell: the 4 mm margin is 24 px and
    # its two edges are each located to about a third of a pixel.
    for col, rank in ((0, 0), (1, 0), (0, 1), (1, 1)):
        centre_mm = (col * CELL_MM + CELL_MM / 2, rank * CELL_MM + CELL_MM / 2)
        expected = _warp(H, [centre_mm])[0]
        target = expected + np.array([0.18, -0.15]) * cell_px
        fix = el.locate_square(gray, target, lines)
        assert fix is not None, f'no fix for cell ({col},{rank})'
        err = float(np.linalg.norm(fix.centre_px - expected))
        assert err < 0.03 * cell_px, (
            f'cell ({col},{rank}) centre off by {err:.2f} px '
            f'({100 * err / cell_px:.1f} % of a cell); '
            f'got {fix.centre_px.round(2)}, want {expected.round(2)}')


def test_synthetic_scale_and_offset_are_consistent():
    gray, H = synth_frame()
    lines = el.detect_bands(gray)
    uv = _warp(H, [(0.0, 0.0)])[0]
    target = uv + np.array([0.6, 0.4]) * CELL_MM * SCALE
    fix = el.locate_square(gray, target, lines)
    assert fix is not None
    expected = _warp(H, [(CELL_MM / 2, CELL_MM / 2)])[0]
    assert np.linalg.norm(fix.centre_px - expected) < 0.03 * CELL_MM * SCALE
    # 4 mm printed margin, measured in the same profiles
    assert fix.mm_per_px == pytest.approx(1.0 / SCALE, rel=0.04)

    # An aim 5 mm away reads 5 mm.  The scale comes from a 24 px margin, so
    # in this 6 px/mm render it is good to about 10 %; on hardware the fixture
    # regression holds the same estimate to 12 %.
    aim = expected + np.array([1.0, 0.0]) * 5.0 * SCALE
    out = el.aim_offset_mm(gray, aim, lines=lines)
    assert out['ok']
    assert abs(out['distance_mm'] - 5.0) < 0.75, out
    # linearity: twice the offset is twice the reading
    far = el.aim_offset_mm(gray, expected + np.array([2.0, 0.0]) * 5.0 * SCALE,
                           lines=lines)
    assert far['ok']
    assert far['distance_mm'] == pytest.approx(2.0 * out['distance_mm'], rel=0.05)


@pytest.mark.skipif(not (ROOT / 'reports/task50_fixture.png').exists(),
                    reason='fixture frame not committed')
def test_captured_frame_regression():
    """Real 30 mm frame: edge centre must match the marker solve.

    ``reports/task50_fixture.png`` is the rectified wrist view over d4 at
    30.3 mm of tool height with four ArUco tags decoded.  ``centre_px`` and
    ``mm_per_px`` in the sidecar JSON come from Board.solve/Board.grid on that
    frame, i.e. from the markers, not from this module.
    """
    meta = json.loads((ROOT / 'reports/task50_fixture.json').read_text())
    gray = cv2.imread(str(ROOT / 'reports/task50_fixture.png'),
                      cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    fix = el.locate_square(gray, np.array(meta['target_px'], float))
    assert fix is not None, 'detector found no closed lattice on the fixture'
    expected = np.array(meta['centre_px'], float)
    err_px = float(np.linalg.norm(fix.centre_px - expected))
    err_mm = err_px * meta['mm_per_px']
    assert err_mm < 2.0, f'fixture centre off by {err_mm:.2f} mm ({err_px:.2f} px)'
    # the 4 mm margin sets the scale; measured 0.192 against the markers'
    # 0.174 on this frame, so 12 %
    assert fix.mm_per_px == pytest.approx(meta['mm_per_px'], rel=0.12)


def test_no_lattice_returns_none():
    blank = np.full((240, 320), 128, np.uint8)
    assert el.detect_bands(blank) == []
    assert el.locate_square(blank, (160, 120)) is None
    assert el.aim_offset_mm(blank, (160, 120))['ok'] is False
