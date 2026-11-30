"""tests/test_stage3_1dof_height.py - the Stage 3 height estimators, on a synthetic plane.

Pure geometry: a known camera pose is projected through a known pinhole lens and
the estimators must give the height back.  No simulator, no camera, no frames.

The negative test is the point of the file: a 1-DOF height measurement is only
worth having if a wrong plane normal makes it wrong.  If the estimator shrugged
that off, the sweep's numbers would mean nothing.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import stage3_1dof_height_common as H  # noqa: E402

K = H.camera_matrix(H.RENDER_INTRINSICS)


def board_to_camera(height_mm: float, xy=(0.0, 0.0), tilt_deg: float = 0.0,
                    yaw_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A camera above the board: rotation (board->camera) and translation, mm."""
    base = np.diag([1.0, -1.0, -1.0])          # look straight down, +y board up
    tilt = Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix()
    yaw = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    rotation = tilt @ base @ yaw
    # board z points up out of the printed face, so a camera above the board sits
    # at +height.  PnP's tvec is -R @ centre.
    centre = np.array([xy[0], xy[1], height_mm], float)
    return rotation, -(rotation @ centre)


def project(obj_mm: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    rvec = cv2.Rodrigues(rotation)[0]
    uv, _ = cv2.projectPoints(np.asarray(obj_mm, float).reshape(-1, 3), rvec,
                              np.asarray(translation, float).reshape(3, 1), K, None)
    return uv.reshape(-1, 2)


#: A marker quad near the board centre, and a second one two squares away.
MARKERS = [14, 18]


def scene(height_mm=140.0, xy=(0.0, 0.0)):
    rotation, translation = board_to_camera(height_mm, xy)
    obj, img = [], []
    for marker_id in MARKERS:
        corners = H.marker_corners_mm(marker_id)
        obj.append(corners)
        img.append(project(corners, rotation, translation))
    return np.vstack(obj), np.vstack(img), rotation, translation


def test_plane_pose_recovers_a_known_camera():
    """Two markers, no noise: the fitted pose is the pose that made the image."""
    height, xy = 147.5, (23.0, -18.0)
    obj, img, rotation, translation = scene(height, xy)
    pose = H.solve_plane_pose(obj, img, K)
    assert pose is not None
    assert pose["rms_px"] < 1e-6
    assert H.camera_height_mm(pose) == pytest.approx(height, abs=1e-6)
    assert pose["camera_in_board_mm"][0] == pytest.approx(xy[0], abs=1e-6)
    assert pose["camera_in_board_mm"][1] == pytest.approx(xy[1], abs=1e-6)


@pytest.mark.parametrize("height", [96.0, 110.0, 125.0, 160.0])
def test_height_is_recovered_across_the_working_range(height):
    obj, img, _, _ = scene(height, (5.0, 7.0))
    pose = H.solve_plane_pose(obj, img, K)
    assert H.camera_height_mm(pose) == pytest.approx(height, abs=1e-6)


def test_a_tilted_camera_is_still_measured_vertically():
    """The plane normal, not the optical axis, defines the height."""
    height = 132.0
    rotation, translation = board_to_camera(height, (0.0, 0.0), tilt_deg=12.0, yaw_deg=25.0)
    obj = np.vstack([H.marker_corners_mm(m) for m in MARKERS])
    img = project(obj, rotation, translation)
    pose = H.solve_plane_pose(obj, img, K)
    assert H.camera_height_mm(pose) == pytest.approx(height, abs=1e-6)


def test_single_marker_is_mathematical_but_underdetermined_in_practice():
    """One marker has 4 coplanar corners: solvable, and measurably fragile.

    Noise free it is exact.  A third of a pixel of corner jitter on one marker
    costs about two and a half times what the same jitter costs on two markers -
    the plane's tilt and its distance trade against each other with only four
    points.  (In the simulator a single marker also occasionally picks the mirror
    branch outright, which is what the sweep's method B numbers show.)
    """
    height = 118.0
    rotation, translation = board_to_camera(height, (0.0, 0.0))
    corners = H.marker_corners_mm(14)
    img = project(corners, rotation, translation)
    pose = H.solve_plane_pose(corners, img, K)
    assert H.camera_height_mm(pose) == pytest.approx(height, abs=1e-6)

    rng = np.random.default_rng(7)
    single_errors = []
    for _ in range(50):
        jittered = img + rng.normal(0.0, 0.33, img.shape)
        noisy = H.solve_plane_pose(corners, jittered, K)
        single_errors.append(abs(H.camera_height_mm(noisy) - height))

    # the same jitter on two markers, i.e. what the >= 2 gate buys
    obj2, img2, _, _ = scene(height, (0.0, 0.0))
    two_errors = []
    for _ in range(50):
        jittered = img2 + rng.normal(0.0, 0.33, img2.shape)
        noisy = H.solve_plane_pose(obj2, jittered, K)
        two_errors.append(abs(H.camera_height_mm(noisy) - height))

    assert np.median(single_errors) > 2.0 * np.median(two_errors)


def test_one_dof_height_from_a_single_point_with_a_cached_pose():
    """Method D: cached camera x/y, known orientation, one board point is enough."""
    height = 103.0
    rotation, translation = board_to_camera(height, (-46.0, 21.0))
    corners = H.marker_corners_mm(18)
    img = project(corners, rotation, translation)
    fit = H.solve_plane_translation(rotation, corners, img, K, fixed_xy=(-46.0, 21.0))
    assert fit is not None
    assert fit["camera_height_mm"] == pytest.approx(height, abs=1e-6)


def test_one_dof_without_the_cache_needs_two_points():
    """With x/y unknown there are three unknowns: one point cannot pin the height."""
    height = 103.0
    rotation, translation = board_to_camera(height, (-46.0, 21.0))
    single = H.marker_corners_mm(18)[:1]
    img = project(single, rotation, translation)
    assert H.solve_plane_translation(rotation, single, img, K, fixed_xy=None) is None

    # Two points are mathematically enough (4 residuals, 3 unknowns) and recover
    # the height here; the cached pose is what buys the single-point case.
    two = H.marker_corners_mm(18)[:2]
    fitted = H.solve_plane_translation(rotation, two, project(two, rotation, translation),
                                       K, fixed_xy=None)
    assert fitted is not None
    assert fitted["camera_height_mm"] == pytest.approx(height, abs=1e-6)


def test_negative_a_wrong_normal_gives_a_wrong_height():
    """Three degrees of orientation error is enough to fail the 1 mm gate."""
    height = 120.0
    rotation, translation = board_to_camera(height, (0.0, 0.0))
    corners = np.vstack([H.marker_corners_mm(m) for m in MARKERS])
    img = project(corners, rotation, translation)

    wrong = Rotation.from_euler("x", 3.0, degrees=True).as_matrix() @ rotation
    fit = H.solve_plane_translation(wrong, corners, img, K, fixed_xy=(0.0, 0.0))
    assert fit is not None
    assert abs(fit["camera_height_mm"] - height) > 1.0

    worse = Rotation.from_euler("x", 10.0, degrees=True).as_matrix() @ rotation
    fit = H.solve_plane_translation(worse, corners, img, K, fixed_xy=(0.0, 0.0))
    assert abs(fit["camera_height_mm"] - height) > 5.0


def test_too_few_points_is_refused():
    rotation, translation = board_to_camera(140.0)
    obj = np.array([[0.0, 0.0, 0.0], [28.0, 0.0, 0.0], [0.0, 28.0, 0.0]])
    img = project(obj, rotation, translation)
    assert H.solve_plane_pose(obj, img, K) is None


def test_tip_height_subtracts_the_mount_offset():
    mount = np.eye(4)
    mount[:3, 3] = [0.0, 0.0, -0.020]          # camera 20 mm below the tip
    tool_rotation = np.eye(3)
    assert H.tip_height_mm(200.0, tool_rotation, mount) == pytest.approx(220.0)
    flipped = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    assert H.tip_height_mm(200.0, flipped, mount) == pytest.approx(180.0)


# ----------------------------------------------------------------- board layout
@pytest.mark.parametrize("square,dark", [("a1", True), ("h1", False), ("a8", False),
                                         ("h8", True), ("b1", False), ("a2", False),
                                         ("b2", True), ("d4", True), ("e4", False)])
def test_square_parity_is_computed_not_assumed(square, dark):
    assert (H.parity(square) == "dark") is dark


def test_markers_only_sit_in_the_light_squares():
    for file_index in range(8):
        for rank_index in range(8):
            square = f"{chr(97 + file_index)}{rank_index + 1}"
            assert H.carries_marker(square) is (H.parity(square) == "light")


def test_marker_geometry_is_a_20_mm_square_on_its_square():
    corners = H.marker_corners_mm(14)
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    assert sides.max() - sides.min() < 1e-9
    assert float(sides[0]) == pytest.approx(20.0, abs=1e-9)
    centre = corners[:, :2].mean(axis=0)
    square_centre = np.array(H.square_xy(H.marker_square(14)))
    assert np.allclose(centre, square_centre, atol=1e-6)


def test_grasp_heights_match_the_authoritative_table():
    """docs/hardware.md: the grasp-height column, verbatim."""
    assert H.GRASP_HEIGHT_MM == {"pawn": 22.4, "rook": 10.6, "knight": 18.5,
                                 "bishop": 20.2, "queen": 34.3, "king": 38.3}
    assert H.EMPTY_HEIGHT_MM == 16.0


def test_render_intrinsics_follow_the_47_degree_render():
    fx, fy, cx, cy = H.RENDER_INTRINSICS
    assert fx == pytest.approx(240.0 / math.tan(math.radians(47.0 / 2.0)))
    assert (cx, cy) == (320.0, 240.0)
    assert H.RIG_INTRINSICS[:2] == (831.897, 833.014)


def test_percentiles_ignores_missing_values():
    stats = H.percentiles([0.1, None, -0.2, 3.0])
    assert stats["n"] == 3
    assert stats["max"] == pytest.approx(3.0)
    assert stats["p50"] == pytest.approx(0.2, abs=0.11)
    assert H.percentiles([])["n"] == 0
