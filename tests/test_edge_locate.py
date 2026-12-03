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


# ------------------------------------------------------------ four-edge path
def synth_with_piece(scale=SCALE, angle_deg=11.0, size=(900, 900),
                     persp=(6e-5, -4e-5)):
    """The same printed face with a piece and jaws over the target cell.

    The piece sits on light cell (1, 0) and covers the middle of that cell; a
    dark bar covers the middle of its upper edge and two grey bars stand in for
    the jaws.  The four 4 mm margins survive at the corners, which is the case
    the four-edge path exists for.
    """
    gray, H = synth_frame(scale, angle_deg, size, persp)
    colour = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def poly(points, value):
        quad = _warp(H, points)
        cv2.fillPoly(colour, [np.round(quad).astype(np.int32)], value)

    col, rank = 1, 0
    x0, y0 = col * CELL_MM, rank * CELL_MM
    cx, cy = x0 + CELL_MM / 2, y0 + CELL_MM / 2
    # pawn body: a dark disc over the cell centre, off the margins
    centre_px = _warp(H, [(cx, cy)])[0]
    cv2.circle(colour, tuple(np.round(centre_px).astype(int)),
               int(round(11.0 * scale)), (40, 40, 40), -1)
    # a dark bar across the middle of the upper edge (piece leaning over it)
    poly([(cx - 12, cy + 4), (cx + 12, cy + 4),
          (cx + 12, cy + 16), (cx - 12, cy + 16)], (30, 30, 30))
    # jaws: two long grey bars crossing the cell, one over each side
    poly([(cx - 22, cy - 4), (cx + 22, cy - 2),
          (cx + 22, cy + 1), (cx - 22, cy + 3)], (120, 120, 120))
    poly([(cx - 22, cy + 8), (cx + 22, cy + 10),
          (cx + 22, cy + 13), (cx - 22, cy + 11)], (120, 120, 120))
    return cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY), H


def test_synthetic_four_edges_with_piece():
    """Four edges of a known cell are recovered with a piece standing on it."""
    gray, H = synth_with_piece()
    cell_px = CELL_MM * SCALE
    col, rank = 1, 0
    x0, y0 = col * CELL_MM, rank * CELL_MM
    true_centre = _warp(H, [(x0 + CELL_MM / 2, y0 + CELL_MM / 2)])[0]
    # prior 8 px away from truth, as the board frame is in service
    prior = _warp(H, [(x0, y0), (x0 + CELL_MM, y0),
                      (x0 + CELL_MM, y0 + CELL_MM), (x0, y0 + CELL_MM)])
    prior = prior + np.array([8.0, -6.0])
    fix = el.locate_square_edges(gray, prior_corners=prior)
    assert fix is not None, 'no four-edge fix with the piece present'
    err = float(np.linalg.norm(fix.centre_px - true_centre))
    assert err < 0.06 * cell_px, (
        f'centre off by {err:.1f} px ({100 * err / cell_px:.1f} % of a cell)')
    ratio = float(fix.side_px.max() / fix.side_px.min())
    assert ratio < 1.12, f'quad not square: side ratio {ratio:.2f}'
    assert all(e.samples >= 5 for e in fix.edges)
    # Scale: on the real print the refiner locks the margin's cell-side edge
    # (the 28 mm cell, validated against the markers in the fixture below).
    # This render's margin is a symmetric 4 mm ring, so the band centre is the
    # 24 mm margin-centre quad instead; the centre is identical either way, and
    # 28/24 is 17 %, which is the whole tolerance here.
    assert fix.mm_per_px == pytest.approx(1.0 / SCALE, rel=0.22)


def test_gate_holds_and_refuses_a_jump():
    """A consistent fix tracks; a 20 px jump is held, never accepted."""
    class Stub:
        def __init__(self, centre):
            self.centre_px = np.asarray(centre, float)
            self.corners_px = np.asarray(centre, float) + np.array(
                [[-1, -1], [1, -1], [1, 1], [-1, 1]], float)

    gate = el.SquareGate(max_jump_px=6.0)
    first = gate.update(Stub((200.0, 200.0)))
    assert first['state'] == 'locked' and first['accepted']
    assert gate.update(Stub((201.0, 200.5)))['state'] == 'tracked'
    jumped = gate.update(Stub((221.0, 200.0)))
    assert jumped['state'] == 'held' and not jumped['accepted']
    assert jumped['jump_px'] == pytest.approx(20.0, abs=0.6)
    assert np.allclose(jumped['centre_px'], (200.6, 200.3), atol=0.6)
    # a run of misses becomes an explicit loss, never a silent stale answer
    for _ in range(3):
        lost = gate.update(None)
    assert lost['state'] == 'lost'


def test_gate_reports_no_lock_without_a_first_fix():
    gate = el.SquareGate()
    assert gate.update(None)['state'] == 'no-lock'
    assert gate.centre is None


@pytest.mark.skipif(not (ROOT / 'reports/task50_round2_fixture.png').exists(),
                    reason='round-2 fixture frame not committed')
def test_captured_frame_with_piece_regression():
    """Real frame, pawn on e4, 55.2 mm tool height: four edges still lock.

    The expected centre is the median of ten independent fixes on the same
    still arm (the anchor file says so); this is a regression guard, not an
    external ground truth.  Absolute accuracy with the piece is bounded by the
    empty-square marker fixture above it in this file.
    """
    import json as _json
    meta = _json.loads((ROOT / 'reports/task50_round2_fixture.json').read_text())
    gray = cv2.imread(str(ROOT / 'reports/task50_round2_fixture.png'),
                      cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    prior = np.asarray(meta['prior_corners_px'], float)
    fix = el.locate_square_edges(gray, prior_corners=prior)
    assert fix is not None, 'four-edge path lost the square with the piece on it'
    err = float(np.linalg.norm(fix.centre_px - np.asarray(
        meta['expected_centre_px'], float)))
    assert err < 2.0, f'centre moved {err:.2f} px from the stored consensus'
    assert fix.mm_per_px == pytest.approx(meta['expected_mm_per_px'], rel=0.05)
    assert float(fix.side_px.max() / fix.side_px.min()) < 1.12


def test_four_edge_path_returns_none_on_blank():
    prior = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], float)
    blank = np.full((240, 320), 128, np.uint8)
    assert el.locate_square_edges(blank, prior_corners=prior) is None
