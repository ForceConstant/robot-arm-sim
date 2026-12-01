"""#48: look_at must aim the lens at the target, not away from it.

The camera's optical axis is -z of its frame (the app flips diag(1,-1,-1) to get an
OpenCV pose), so a look_at goal has to carry +z pointing back along the view ray.
Before the fix every goal was 180 deg wrong in the view axis: the solver returned the
right position with a 58-88 deg approach error.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))

import kinematics as K  # noqa: E402
from chess_sim.wrist_calibration import WristCalibration  # noqa: E402

F, CX, CY, W, H = 800.0, 320.0, 240.0, 640, 480
FLIP = np.diag([1.0, -1.0, -1.0])


def _rig():
    cfg = json.loads(open("live/live_config.json").read())
    cal = WristCalibration.load(cfg["calibration"])
    w = json.loads(open("live/wrist_calibration.json").read())
    limits = {k: tuple(v) for k, v in w["servo"]["limits"].items()}
    b = json.loads(open("live/board.json").read())
    kin = K.ArmKinematics(cal, limits,
                          K.frame_at(b["x_mm"], b["y_mm"], b["z_mm"], b["yaw_deg"]))
    return kin, cal


def _project(kin, camera_pose, board_xyz_mm):
    point = kin.board_point(*board_xyz_mm)
    inv = np.linalg.inv(camera_pose)
    loc = (inv @ np.array([*point, 1.0]))[:3]
    loc = FLIP @ loc
    assert loc[2] > 1e-6, "target is behind the camera"
    return F * loc[0] / loc[2] + CX, F * loc[1] / loc[2] + CY


def test_camera_z_points_away_from_board():
    kin, cal = _rig()
    for distance, pitch in ((180, 0), (200, 0), (180, 20), (220, 35)):
        goal = kin.look_at_target(0.0, 0.0, 0.0, distance, pitch)
        camera = goal @ np.asarray(cal.camera_in_tool)
        z_board = kin.board[:3, :3].T @ camera[:3, 2]
        assert z_board[2] > 0.5, (distance, pitch, z_board)


def test_aim_point_lands_at_image_centre():
    kin, cal = _rig()
    for distance, pitch in ((180, 0), (200, 0), (180, 20), (220, 35)):
        goal = kin.look_at_target(0.0, 0.0, 0.0, distance, pitch)
        camera = goal @ np.asarray(cal.camera_in_tool)
        u, v = _project(kin, camera, (0.0, 0.0, 0.0))
        assert abs(u - CX) < 2.0 and abs(v - CY) < 2.0, (distance, pitch, u, v)


def test_standoff_distance_is_respected():
    kin, cal = _rig()
    goal = kin.look_at_target(0.0, 0.0, 0.0, 200.0, 0.0)
    camera = goal @ np.asarray(cal.camera_in_tool)
    centre = kin.board_point(0.0, 0.0, 0.0)
    dist_mm = float(np.linalg.norm(camera[:3, 3] - centre)) * 1000.0
    assert abs(dist_mm - 200.0) < 1.0, dist_mm
