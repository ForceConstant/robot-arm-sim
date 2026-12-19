"""Dual test-finger lasers: detect both spots and their midpoint (step 1).

Brian, 2026-12-19: the test fingers carry one forward-pointing laser each, so
the two spots on the board straddle the real aim point and their midpoint is
the aim point.  The tactical/production fingers have no lasers; the mode is off
by default and is a calibration aid only.
"""
from __future__ import annotations

import math

import cv2
import mujoco
import numpy as np
import pytest

from chess_sim import finger_lasers, gripper, laser_detect
from chess_sim.config import AppearanceConfig, BoardConfig, Camera, EnvConfig
from chess_sim.env import ChessSimEnv
from chess_sim.scene import build_scene

RECOVERY_DEG = (-12.37, -13.02, 4.80, 98.34, 0.00)


def _synth(spots):
    img = np.full((480, 640, 3), 25, dtype=np.uint8)
    for x, y in spots:
        cv2.circle(img, (x, y), 6, (255, 0, 0), -1)
    return img


def test_finger_lasers_are_off_by_default():
    assert AppearanceConfig().finger_lasers is False
    model = build_scene(BoardConfig(), AppearanceConfig()).compile()
    names = {model.geom(i).name for i in range(model.ngeom)}
    assert finger_lasers.LEFT not in names
    assert finger_lasers.RIGHT not in names


def test_flag_adds_two_laser_geoms():
    model = build_scene(
        BoardConfig(), AppearanceConfig(finger_lasers=True)).compile()
    names = {model.geom(i).name for i in range(model.ngeom)}
    assert finger_lasers.LEFT in names
    assert finger_lasers.RIGHT in names


def test_detects_two_spots_and_returns_midpoint():
    image = _synth([(180, 240), (430, 300)])
    det = laser_detect.detect_dual_lasers(image)
    assert det.ok, det.reason
    assert len(det.spots) == 2
    assert det.midpoint_px == pytest.approx((305.0, 270.0), abs=0.6)
    for spot, expected in zip(det.spots, [(180, 240), (430, 300)]):
        assert spot.centroid_px == pytest.approx(expected, abs=0.6)


def test_merges_lobes_of_one_spot_before_counting():
    image = np.full((480, 640, 3), 25, dtype=np.uint8)
    cv2.circle(image, (160, 220), 4, (255, 0, 0), -1)
    cv2.circle(image, (170, 224), 4, (255, 0, 0), -1)   # same spot, 11 px away
    cv2.circle(image, (420, 260), 5, (255, 0, 0), -1)
    cv2.circle(image, (426, 268), 3, (255, 0, 0), -1)   # second spot lobes
    det = laser_detect.detect_dual_lasers(image)
    assert det.ok, det.reason
    assert det.spots[0].lobes == 2
    assert det.spots[1].lobes == 2
    assert det.spots[0].centroid_px[0] < det.spots[1].centroid_px[0]


def test_ignores_warm_background_that_passes_the_plain_colour_test():
    image = np.full((480, 640, 3), 25, dtype=np.uint8)
    cv2.circle(image, (180, 240), 9, (255, 0, 0), -1)
    cv2.circle(image, (430, 300), 9, (255, 0, 0), -1)
    # Sim wood RGB (191,121,32): passes the live R-G test but hue ~33 deg.
    cv2.rectangle(image, (550, 70), (610, 110), (191, 121, 32), -1)
    det = laser_detect.detect_dual_lasers(image)
    assert det.ok, det.reason
    assert det.clusters == 2
    assert det.midpoint_px == pytest.approx((305.0, 270.0), abs=0.6)


@pytest.mark.parametrize("spots", [[], [(200, 240)], [(100, 100), (300, 300), (500, 200)]])
def test_rejects_ambiguous_frames(spots):
    det = laser_detect.detect_dual_lasers(_synth(spots))
    assert not det.ok
    assert det.midpoint_px is None


@pytest.mark.skipif(not gripper.CUSTOM,
                    reason="dual finger lasers use the custom parallel jaws")
def test_sim_render_midpoint_matches_projected_axis():
    env = ChessSimEnv(EnvConfig(appearance=AppearanceConfig(finger_lasers=True)))
    try:
        env.reset()
        m, d = env.model, env.data
        d.qpos[env._joint_qpos[:5]] = np.radians(RECOVERY_DEG)
        d.qpos[env._joint_qpos[5]] = gripper.gap_to_angle(0.038)
        gripper.seed_coupled(m, d, "so101:")
        mujoco.mj_forward(m, d)
        frame = env.render(Camera.WRIST)
        h, w = frame.shape[:2]
        det = laser_detect.detect_dual_lasers(frame)
        assert det.ok, det.reason

        hits = finger_lasers.spot_targets(m, d,
                                          board_z=float(env.board.top))
        assert hits is not None
        cid = m.camera(str(Camera.WRIST)).id
        cam_pos = np.asarray(d.cam_xpos[cid], float)
        cam_R = np.asarray(d.cam_xmat[cid], float).reshape(3, 3)
        fy = (h / 2.0) / math.tan(math.radians(float(m.cam_fovy[cid])) / 2.0)

        def project(point):
            v = np.asarray(point, float) - cam_pos
            z = -float(v @ cam_R[:, 2])
            return (w / 2.0 + fy * float(v @ cam_R[:, 0]) / z,
                    h / 2.0 - fy * float(v @ cam_R[:, 1]) / z)

        gid = m.body("so101:gripper").id
        origin = np.asarray(d.xpos[gid], float)
        axis = -np.asarray(d.xmat[gid], float).reshape(3, 3)[:, 2]
        s = (float(env.board.top) - float(origin[2])) / float(axis[2])
        aim_px = project(origin + s * axis)
        assert det.midpoint_px == pytest.approx(aim_px, abs=1.5)
        gt = [project(p) for p in hits]
        for spot in det.spots:
            assert min(math.hypot(spot.centroid_px[0] - g[0],
                                  spot.centroid_px[1] - g[1]) for g in gt) < 2.0
    finally:
        env.close()
