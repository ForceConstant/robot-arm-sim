"""Task 35 -- the board-pose authority: one source, one aim frame, no guessing.

These tests are geometry-first: they build a synthetic rig (camera pose + board
pose + lens), project the printed markers through it, and then check that the
authority recovers *that* board -- not a second frame, not a guessed IPPE
branch, not a stale plane presented as fresh.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_LIVE = Path(__file__).resolve().parents[1] / "live"
if str(_LIVE) not in sys.path:
    sys.path.insert(0, str(_LIVE))

from chess_sim import board_authority as BA
from chess_sim.charuco_face import CharucoLayout

INTRINSICS = (831.897, 833.014, 320.0, 240.0)
DISTORTION = (-0.102251, 0.685733, 0.001112, 0.003239, 0.0)


def frame(x_mm, y_mm, z_mm, yaw_deg=0.0):
    yaw = math.radians(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0.0],
                 [math.sin(yaw), math.cos(yaw), 0.0],
                 [0.0, 0.0, 1.0]]
    T[:3, 3] = [x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0]
    return T


def project(T_base_board, T_base_cam, points_mm, intrinsics=INTRINSICS):
    """Board-mm points -> pixels: board -> base -> camera (GL axes)."""
    fx, fy, cx, cy = intrinsics
    pts = np.asarray(points_mm, float)
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(len(pts))])
    pts = pts / 1000.0
    pts = np.column_stack([pts, np.ones(len(pts))]) @ T_base_board.T
    pts = pts @ np.linalg.inv(T_base_cam).T
    cv = pts[:, :3] @ BA.FLIP.T
    depth = cv[:, 2]
    assert (depth > 1e-6).all(), "test geometry put a marker behind the camera"
    u = cx + fx * cv[:, 0] / depth
    v = cy + fy * cv[:, 1] / depth
    return np.column_stack([u, v])


def marker_corners(marker_id):
    return np.asarray(CharucoLayout().corners_mm(int(marker_id)), float)


def observe_truth(authority, T_base_cam, marker_ids, noise_px=0.0, rng=None):
    markers = []
    for mid in marker_ids:
        px = project(TRUE_BOARD, T_base_cam, marker_corners(mid))
        if noise_px and rng is not None:
            px = px + rng.normal(0.0, noise_px, px.shape)
        markers.append((int(mid), px))
    return authority.observe(T_base_cam, markers, ts=100.0)


def make_authority(seed, **kwargs):
    return BA.BoardAuthority(INTRINSICS, DISTORTION, seed, **kwargs)


# ------------------------------------------------------------------- geometry
TRUE_BOARD = frame(0.0, 0.0, 433.2, yaw_deg=180.0)
# camera 60 mm to the side, 240 mm above, pitched 30 deg off vertical
CAM_ROT = np.array([[0.8660, 0.0, 0.5], [0.0, 1.0, 0.0], [-0.5, 0.0, 0.8660]])
TRUE_CAM = np.eye(4)
TRUE_CAM[:3, :3] = CAM_ROT @ np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
TRUE_CAM[:3, 3] = (-0.060, 0.030, 0.666)
SEED_OFFSET = frame(46.0, -31.0, 433.2 - 3.0, yaw_deg=4.0)


def test_multi_marker_recovers_the_true_board():
    authority = make_authority(SEED_OFFSET)
    pose = observe_truth(authority, TRUE_CAM, [6, 11, 13, 18, 19, 23])
    assert pose is not None
    d = np.linalg.norm(pose.origin - TRUE_BOARD[:3, 3]) * 1000.0
    assert d < 1.0, f"board origin off by {d:.2f} mm"
    assert pose.source == "markers"


def test_one_marker_branch_is_disambiguated_not_guessed():
    authority = make_authority(SEED_OFFSET)
    pose = observe_truth(authority, TRUE_CAM, [19], noise_px=0.2,
                         rng=np.random.default_rng(3))
    assert pose is not None, "one marker must still produce a pose"
    assert pose.source == "markers_one"
    d = np.linalg.norm(pose.origin - TRUE_BOARD[:3, 3]) * 1000.0
    assert d < 4.0, f"one-marker branch landed {d:.2f} mm from truth"
    assert abs(pose.quality["rms_px"]) < 2.0


def test_branch_selector_prefers_continuity_and_refuses_a_tie():
    good = {"branch": 0, "rms_px": 0.4, "R_cam_board": np.eye(3),
            "t_cam_board": np.array([0.0, 0.0, -0.3]),
            "T_base_board": TRUE_BOARD.copy()}
    # a second, plausible-but-different branch 55 mm away
    other = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in good.items()}
    other["branch"] = 1
    other["rms_px"] = 0.9
    other["T_base_board"] = TRUE_BOARD.copy()
    other["T_base_board"][:3, 3] += np.array([0.055, 0.0, 0.0])
    previous = BA.BoardPose(transform=TRUE_BOARD.copy(), source="markers",
                            age_s=0.0, ts=0.0, frame_id="pose-ok")

    chosen, decision = BA.select_branch([other, good], previous=previous,
                                        seed_height_mm=433.2)
    assert chosen is good and decision["decision"] == "chosen"

    # Both survive the priors; a residual tie must refuse, never pick.
    tie = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in good.items()}
    tie["branch"] = 2
    tie["rms_px"] = 0.42
    tie["T_base_board"] = TRUE_BOARD.copy()
    chosen, decision = BA.select_branch([good, tie], previous=previous,
                                        seed_height_mm=433.2)
    assert chosen is None and decision["decision"] == "refused"
    assert "ambiguous" in decision["reason"]


def test_camera_below_the_board_branch_is_rejected():
    below = {"branch": 1, "rms_px": 0.1, "R_cam_board": np.eye(3),
             "t_cam_board": np.array([0.0, 0.0, 0.3]),
             "T_base_board": TRUE_BOARD.copy()}
    chosen, decision = BA.select_branch([below], previous=None, seed_height_mm=433.2)
    assert chosen is None and decision["decision"] == "refused"


# ------------------------------------------------------------ plane memory
def test_plane_memory_age_and_staleness():
    authority = make_authority(SEED_OFFSET, memory_max_age_s=8.0)
    observe_truth(authority, TRUE_CAM, [6, 11, 13, 18, 19, 23])
    fresh = authority.pose(now=100.0)
    assert fresh.source == "markers" and fresh.usable and not fresh.stale
    held = authority.pose(now=105.0)
    assert held.source == "plane_memory" and held.usable and not held.stale
    assert held.age_s == pytest.approx(5.0, abs=1e-6)
    stale = authority.pose(now=120.0)
    assert stale.stale and not stale.usable
    assert stale.age_s == pytest.approx(20.0, abs=1e-6)


# --------------------------------------------------------- single authority
def test_seed_cannot_be_read_after_a_measurement():
    authority = make_authority(SEED_OFFSET)
    seed = authority.seed_pose()
    assert seed.source.startswith("seed:")
    observe_truth(authority, TRUE_CAM, [6, 11, 13, 18, 19, 23])
    with pytest.raises(BA.SilentSubstitutionError):
        authority.seed_pose()


def test_a_second_authority_cannot_be_bound():
    BA.unbind()
    a = make_authority(SEED_OFFSET)
    b = make_authority(SEED_OFFSET)
    BA.bind(a)
    with pytest.raises(BA.SecondAuthorityError):
        BA.bind(b)
    # the only permitted replacement is an explicit, recorded session restart
    BA.bind(b, replace=True, why="unit test restart")
    BA.unbind()


def test_a_foreign_pose_is_refused():
    BA.unbind()
    a = make_authority(SEED_OFFSET)
    b = make_authority(SEED_OFFSET)
    pose_a = observe_truth(a, TRUE_CAM, [6, 11, 13, 18, 19, 23])
    observe_truth(b, TRUE_CAM, [6, 11, 13, 18, 19, 23])
    with pytest.raises(BA.ForeignPoseError):
        b.consume(pose_a, consumer="aim")
    # a hand-built pose (a rogue second source) is not issued by anyone
    rogue = BA.BoardPose(transform=TRUE_BOARD.copy(), source="markers",
                         age_s=0.0, ts=0.0, frame_id="pose-rogue")
    with pytest.raises(BA.ForeignPoseError):
        a.consume(rogue, consumer="overlay")
    a.consume(pose_a, consumer="aim")          # the issued one is accepted


def test_deliberate_regression_secretly_swapping_the_source_fails_loudly():
    """If a consumer falls back to the seed frame, the authority must refuse."""
    BA.unbind()
    a = make_authority(SEED_OFFSET)
    BA.bind(a)
    observe_truth(a, TRUE_CAM, [6, 11, 13, 18, 19, 23])
    # A regression that "helpfully" returns the seed when asked again:
    with pytest.raises(BA.SilentSubstitutionError):
        a.seed_pose()
    # and one that binds a parallel board.json reader as a second authority:
    with pytest.raises(BA.SecondAuthorityError):
        BA.bind(make_authority(SEED_OFFSET))
    BA.unbind()


# ------------------------------------------------------- maths / overlay gate
def test_aim_maths_and_overlay_agree_on_one_frame():
    """The ray-plate intersection and the drawn square use the same authority."""
    authority = make_authority(SEED_OFFSET)
    pose = observe_truth(authority, TRUE_CAM, [13, 18, 19, 23])
    assert pose is not None
    # a tool axis straight down, offset 5 mm from e4
    origin = pose.board_point(14.0, -14.0, 150.0)
    world, reason = pose.intersect(origin, np.array([0.0, 0.0, -1.0]))
    assert world is not None, reason
    local = pose.to_board(world)
    # maths: intersection equals the board point by construction
    assert local[0] == pytest.approx(14.0, abs=0.05)
    assert local[1] == pytest.approx(-14.0, abs=0.05)

    # overlay: projecting the aim point and the square centre through the same
    # calibrated mount cannot disagree by more than the aim error in pixels.
    from aim import CameraMount
    cal = {"camera_in_tool": np.array([[-0.819201914, 0.170104732, 0.547697548, 0.063594053],
                                       [-0.122945961, -0.984886562, 0.121994884, 0.011100006],
                                       [0.560171862, 0.032601241, 0.827734646, -0.013148702],
                                       [0.0, 0.0, 0.0, 1.0]]),
           "intrinsics": INTRINSICS}
    mount = CameraMount.from_calibration(cal)
    T_base_gripper = TRUE_CAM @ np.linalg.inv(np.asarray(cal["camera_in_tool"], float))
    u_aim, d1 = mount.project(T_base_gripper, world)
    u_square, d2 = mount.project(T_base_gripper, pose.board_point(14.0, -14.0, 0.0))
    assert d1 > 0 and d2 > 0
    gap = math.hypot(u_aim[0] - u_square[0], u_aim[1] - u_square[1])
    assert gap < 5.0, f"overlay disagreement {gap:.2f} px"
