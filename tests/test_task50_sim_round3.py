"""Task 50 round 3: the sim bench's geometry and servo law.

The bench itself needs MuJoCo/EGL and is exercised by running it; these tests
pin the parts that decide whether its numbers mean anything:

* the board-frame square geometry (corners, centre, concentricity, axes);
* the image Jacobian contract -- ``J_point`` and ``J_cam`` are negatives;
* the servo law's **sign and frame**: ``step`` comes back in board components,
  a caller holding a world target must map it through the board axes, and the
  negated step diverges (this is the bug round 2 hit on the real arm);
* the one-piece FEN builder, the mid-grey occlusion statistic and the summary.

No rendering, no scene build: this file runs anywhere in the venv.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "live"))

import task50_sim_round3 as t50  # noqa: E402


# --------------------------------------------------------------- fixtures
class StubBoard:
    """The three board fields the geometry helpers read."""

    def __init__(self, origin=(0.05, -0.02), yaw_deg=-165.5, square=0.028,
                 top=0.42):
        self.origin = tuple(float(v) for v in origin)
        self.yaw = math.radians(yaw_deg)
        self.square = float(square)
        self.top = float(top)


class AffineCal:
    """A pinhole stand-in: world x/y in **metres** maps to pixels through a 2x2.

    ``A`` is therefore px per metre; a Jacobian in px per mm is ``A / 1000``.
    """

    def __init__(self, A, t=(320.0, 240.0)):
        self.A = np.asarray(A, float)
        self.t = np.asarray(t, float)

    def project(self, p):
        p = np.asarray(p, float)
        return tuple(self.A @ p[:2] + self.t)


# --------------------------------------------------------------- geometry
def test_board_xy_matches_the_registration_convention():
    board = StubBoard(origin=(0.0, 0.0), yaw_deg=0.0)
    # a1 is file 0, rank 0 -> -3.5 squares from the field centre in both axes
    x, y = t50.board_xy(board, 0.0, 0.0)
    assert x == pytest.approx(-3.5 * 0.028)
    assert y == pytest.approx(-3.5 * 0.028)
    # the centre of the field is the origin
    x, y = t50.board_xy(board, 3.5, 3.5)
    assert (x, y) == pytest.approx((0.0, 0.0))
    # +x is files, +y is ranks
    x, y = t50.board_xy(board, 4.5, 3.5)
    assert x == pytest.approx(0.028)


def test_square_quad_is_a_concentric_28mm_square():
    board = StubBoard()
    quad = t50.square_quad_world(board, "e4", 28.0)
    assert quad.shape == (4, 3)
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    assert np.allclose(sides, 0.028, atol=1e-12)
    centre = quad.mean(axis=0)
    assert centre == pytest.approx(t50.square_centre_world(board, "e4"))
    assert np.allclose(quad[:, 2], board.top)

    small = t50.square_quad_world(board, "e4", 24.0)
    assert small.mean(axis=0) == pytest.approx(centre)          # concentric
    assert np.allclose(np.linalg.norm(np.roll(small, -1, axis=0) - small, axis=1),
                       0.024, atol=1e-12)


def test_square_axes_are_orthonormal_and_agree_with_board_xy():
    board = StubBoard(yaw_deg=-165.5)
    ex, ey = t50.square_axes(board)
    assert float(ex @ ey) == pytest.approx(0.0, abs=1e-12)
    assert float(np.linalg.norm(ex)) == pytest.approx(1.0)
    # stepping one square along +x must land where board_xy says it does
    x0, y0 = t50.board_xy(board, 4.0, 3.0)
    x1, y1 = t50.board_xy(board, 5.0, 3.0)
    assert (x1 - x0, y1 - y0) == pytest.approx((ex[0] * board.square,
                                               ex[1] * board.square))


# ------------------------------------------------------------- jacobians
def test_image_jacobian_is_the_projected_basis():
    A_mm = np.array([[4.0, 0.5], [-0.7, 3.2]])       # px per mm
    cal = AffineCal(A_mm * 1000.0)                   # px per metre
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    J = t50.image_jacobian(cal, np.array([0.1, 0.2, 0.42]), ex, ey)
    assert np.allclose(J, A_mm, atol=1e-9)


def test_point_and_camera_jacobians_are_negatives():
    """Translating the camera by +d is translating the world by -d."""
    A_mm = np.array([[3.3, 0.2], [-0.4, 2.8]])
    A = A_mm * 1000.0
    origin = np.array([0.0, 0.0])
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    point = np.array([0.05, -0.03, 0.42])

    J_point = t50.image_jacobian(AffineCal(A, t=origin), point, ex, ey)
    # camera moved by +d: project the same world point through the moved camera
    d = 0.004
    plus = AffineCal(A, t=origin - A @ np.array([d, 0.0]))
    minus = AffineCal(A, t=origin + A @ np.array([d, 0.0]))
    J_cam = np.column_stack([
        (np.asarray(plus.project(point)) - np.asarray(minus.project(point)))
        / (2 * d * 1000.0),          # px per mm over a 4 mm span either side
        np.zeros(2),                 # not probed here
    ])
    assert np.allclose(J_cam[:, 0], -J_point[:, 0], atol=1e-9)


def test_board_error_mm_inverts_the_jacobian():
    A = np.array([[3.0, 0.4], [-0.5, 2.6]]) * 1000.0
    J = t50.image_jacobian(AffineCal(A), np.zeros(3),
                           np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    err_mm = np.array([1.7, -0.9])
    assert t50.board_error_mm(J, J @ err_mm) == pytest.approx(err_mm)


# ------------------------------------------------------------- servo law
def _servo_scene(yaw_deg=-165.5):
    """A synthetic round trip: a board frame, a camera, a tool 3 mm off."""
    board = StubBoard(yaw_deg=yaw_deg)
    A = np.array([[4.2, 0.3], [-0.2, 3.9]])       # px/mm at the board plane
    ex, ey = t50.square_axes(board)
    J = A @ np.column_stack([ex[:2], ey[:2]])
    return board, A, ex, ey, J

def test_servo_step_recovers_the_offset_in_board_components():
    board, A, ex, ey, J = _servo_scene()
    cal = AffineCal(A)
    centre = t50.square_centre_world(board, "e4")

    for tool in (centre + ex * 0.003, centre - ey * 0.0025,
                 centre + (ex + ey) * 0.0018):
        # The camera rides on the tool, so the aim pixel is invariant and the
        # square's image moves by -J (tool - centre).
        world_delta = (tool - centre) * 1000.0        # mm, world
        delta = np.array([world_delta @ ex, world_delta @ ey])[:2]
        offset_px = -J @ delta
        step = t50.servo_delta_mm(J, offset_px)
        assert step == pytest.approx(-delta, abs=1e-9)
        # the contract: board components -> world
        world = step[0] * ex[:2] + step[1] * ey[:2]
        assert world == pytest.approx((centre[:2] - tool[:2]) * 1000.0, abs=1e-9)


def test_servo_step_is_capped():
    _, _, _, _, J = _servo_scene()
    step = t50.servo_delta_mm(J, np.array([500.0, 400.0]), cap_mm=6.0)
    assert float(np.linalg.norm(step)) == pytest.approx(6.0)


def test_wrong_sign_diverges_and_right_sign_converges():
    """The round-2 failure, reproduced in two lines of arithmetic."""
    _, _, ex, ey, J = _servo_scene()
    start = np.array([3.0, 0.0])                    # mm, board components

    def run(sign):
        delta = start.copy()
        errors = []
        for _ in range(4):
            offset_px = -J @ delta                  # what the detector sees
            step = sign * t50.servo_delta_mm(J, offset_px)
            delta = delta + step
            errors.append(float(np.linalg.norm(delta)))
        return errors

    good = run(+1.0)
    bad = run(-1.0)
    assert good[0] < 1e-9                            # one exact Newton step
    assert all(good[i] <= good[i - 1] + 1e-9 for i in range(1, len(good)))
    assert bad[0] == pytest.approx(6.0, abs=1e-9)     # doubles
    assert all(bad[i] > bad[i - 1] for i in range(1, len(bad)))


# ------------------------------------------------------------------ FEN
def test_fen_with_piece_puts_exactly_one_piece_on_the_square():
    import chess

    for square, letter in (("e4", "P"), ("a1", "R"), ("h8", "Q"),
                           ("b2", "P"), ("g7", "P")):
        fen = t50.fen_with_piece(square, letter)
        board = chess.Board(fen + " b - - 0 1")
        mapping = board.piece_map()
        assert len(mapping) == 1, (square, fen, mapping)
        got = next(iter(mapping))
        assert chess.square_name(got) == square, (square, fen, chess.square_name(got))
        assert mapping[got].symbol() == letter


# -------------------------------------------------------------- statistics
def test_mid_grey_fraction_counts_the_middle_band():
    gray = np.zeros((80, 80), np.uint8)
    quad = np.array([[10, 10], [70, 10], [70, 70], [10, 70]], float)
    assert t50.mid_grey_fraction(gray, quad) == 0.0
    gray[8:73, 8:73] = 128
    assert t50.mid_grey_fraction(gray, quad) == pytest.approx(1.0, abs=1e-6)
    gray[8:73, 8:73] = 20
    assert t50.mid_grey_fraction(gray, quad) == 0.0


def test_summarise_scores_lock_rate_bias_ptp_and_confident_wrong():
    def row(err_mm, vec, centre, conf):
        return {
            "locked": True, "err_mm": err_mm, "err_mm_vec": vec,
            "centre_px": centre,
            "err_px": [centre[0] - 100.0, centre[1] - 100.0],
            "mm_per_px": 0.2, "scale_rel_err": -0.1,
            "confidence": conf, "support": [40, 40, 40, 40],
            "residual_px": [0.2, 0.2, 0.2, 0.2], "side_ratio": 1.0,
            "quad_inside_frame": True, "mid_grey_frac": 0.3,
        }

    rows = [
        row(0.5, [0.1, 0.4], [100.0, 100.0], 0.8),
        row(0.7, [0.3, 0.4], [100.5, 100.2], 0.8),
        row(6.0, [-0.5, 0.2], [130.0, 100.0], 0.9),   # confident wrong
        {"locked": False, "call_ms": 12.0, "mid_grey_frac": 0.5,
         "truth_centre_px": [100.0, 100.0], "truth_mm_per_px": 0.2},
    ]
    out = t50.summarise(rows, height_mm=40.0, piece_height_mm=22.0)
    assert out["frames"] == 4
    assert out["lock_frames"] == 3
    assert out["lock_rate"] == pytest.approx(0.75)
    assert out["confident_wrong"] == 1
    assert out["err_mm_max"] == pytest.approx(6.0)
    assert out["bias_mm"][0] == pytest.approx((-0.5 + 0.1 + 0.3) / 3, abs=1e-3)
    assert out["ptp_px"][0] == pytest.approx(30.0)
    assert out["tip_above_piece_top_mm"] == pytest.approx(18.0)
