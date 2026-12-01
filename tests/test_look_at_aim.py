"""#48: look_at must aim the lens at the target with the TOOL perpendicular to the board.

History: the camera's optical axis is -z of its frame (the app flips diag(1,-1,-1)
to get an OpenCV pose), so the original goal - +z along the view ray - aimed the lens
away from the board.  Fixing that alone was not enough: pinning the *camera* on a
sphere demands a tool attitude this arm cannot hold, because the camera sits 34.2 deg
off the tool axis (1-2 mm position, 10-67 deg approach error, no roll value helped).
Brian's rule (2026-12-01): the tool stays perpendicular to the board and the camera's
own tilt is accepted, which makes the aim exact by construction.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))

import kinematics as K  # noqa: E402
from chess_sim.wrist_calibration import WristCalibration  # noqa: E402

F, CX, CY = 800.0, 320.0, 240.0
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
    loc = (np.linalg.inv(camera_pose) @ np.array([*point, 1.0]))[:3]
    loc = FLIP @ loc
    assert loc[2] > 1e-6, "target is behind the camera"
    return F * loc[0] / loc[2] + CX, F * loc[1] / loc[2] + CY


def test_tool_is_perpendicular_to_the_board():
    kin, cal = _rig()
    for distance, azimuth, roll in ((120, 0, 0), (120, 180, 0), (120, 0, 90)):
        goal = kin.look_at_target(0.0, 0.0, 0.0, distance, 0.0, azimuth, roll)
        z_board = kin.board[:3, :3].T @ goal[:3, 2]
        assert abs(z_board[2] - 1.0) < 1e-6, (distance, azimuth, roll, z_board)


def test_aim_point_lands_at_image_centre():
    kin, cal = _rig()
    for distance, azimuth, roll in ((120, 0, 0), (120, 180, 0), (120, 0, 90)):
        goal = kin.look_at_target(0.0, 0.0, 0.0, distance, 0.0, azimuth, roll)
        u, v = _project(kin, goal @ np.asarray(cal.camera_in_tool), (0.0, 0.0, 0.0))
        assert abs(u - CX) < 2.0 and abs(v - CY) < 2.0, (distance, azimuth, roll, u, v)


def test_standoff_distance_is_respected():
    kin, cal = _rig()
    goal = kin.look_at_target(0.0, 0.0, 0.0, 150.0, 0.0)
    camera = goal @ np.asarray(cal.camera_in_tool)
    centre = kin.board_point(0.0, 0.0, 0.0)
    dist_mm = float(np.linalg.norm(camera[:3, 3] - centre)) * 1000.0
    assert abs(dist_mm - 150.0) < 1.0, dist_mm


def test_aim_follows_an_offset_target():
    """A non-centre target must project to the centre too - the goal is not hard-coded."""
    kin, cal = _rig()
    for tx, ty in ((56.0, 56.0), (-56.0, -56.0)):
        goal = kin.look_at_target(tx, ty, 0.0, 120.0, 0.0)
        u, v = _project(kin, goal @ np.asarray(cal.camera_in_tool), (tx, ty, 0.0))
        assert abs(u - CX) < 2.0 and abs(v - CY) < 2.0, (tx, ty, u, v)
