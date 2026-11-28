#!/usr/bin/env python3
"""Stage 1 read-only: compare FK jaw tip with PnP board plane at the home pose.

The approach-pose offset is measured from rendered detections, never from a
hand-written projection (three manual projections were wrong on 2026-11-28).
This script only reads state and frames; it does not move or actuate anything.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import cv2, numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'live'))
from chess_sim.board_target import Board
from p4_irl_servo_detect import grab_frame
from kinematics import ArmKinematics
from tip_frame import TIP_IN_CHAIN
from chess_sim.wrist_calibration import WristCalibration

BASE = 'http://192.168.1.171:8080'
BRIDGE = 'http://192.168.1.167:8100'
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex',
          'wrist_flex', 'wrist_roll', 'gripper')

import urllib.request

def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode())

bridge_state = get(BRIDGE + '/state')
console_state = get(BASE + '/state')
joints = [float(bridge_state['joints'][j]) for j in JOINTS]
limit_rows = bridge_state['limits']
limits = {n: (float(np.degrees(v[0])), float(np.degrees(v[1])))
          for n, v in zip(JOINTS, limit_rows)} if False else None
# bridge limits are in degrees already; ArmKinematics wants degrees too
limits = {k: [float(v[0]), float(v[1])] for k, v in bridge_state['limits'].items()}
cfg = json.loads((ROOT / 'live/live_config.json').read_text())
cal = WristCalibration.load(str(ROOT / cfg['calibration']))
spec = json.loads((ROOT / 'live/board.json').read_text())
import math
yaw = math.radians(float(spec['yaw_deg']))
frame = np.eye(4)
frame[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0],
                 [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
frame[:3, 3] = [spec['x_mm']/1000, spec['y_mm']/1000, spec['z_mm']/1000]
kin = ArmKinematics(cal, limits, frame)
tip_world = (kin.fk(joints) @ TIP_IN_CHAIN)[:3, 3]
tip_board = kin.to_board(tip_world) * 1000.0
print('bridge joints', {j: round(v, 2) for j, v in zip(JOINTS, joints)})
print('FK tip board mm', np.round(tip_board, 2).tolist())

board = Board(json.loads((ROOT / '.private/phase11d/calibration.json').read_text()))
rows = []
for i in range(5):
    image = grab_frame()
    rect = board.rectify(image)
    sol, dets = board.solve(rect)
    if sol is None:
        print(i, 'no pose', len(dets)); continue
    cam = np.asarray(sol['camera_in_board_mm'], float)[:2]
    # Project the ACTUAL 3-D jaw tip through the PnP solution, then unproject
    # that pixel back onto the board plane.  This is the parallax-aware
    # board-plane proxy of the jaw tip; no hand-written projection is used.
    uv_tip = board.project(sol, tip_board[:2], tip_board[2])
    tip_plane = board.unproject(sol, uv_tip, 0.0)
    parallax = tip_board[:2] - tip_plane
    uv_e5 = board.project(sol, (14.0, 14.0), 0.0)
    rows.append({'i': i, 'ids': sol['ids'], 'rms_px': round(float(sol['rms_px']), 2),
                 'cam_board_mm': cam.round(2).tolist(),
                 'tip_3d_board_mm': np.round(tip_board, 2).tolist(),
                 'tip_projected_px': uv_tip.round(1).tolist(),
                 'tip_plane_board_mm': tip_plane.round(2).tolist(),
                 'parallax_tip_minus_plane_mm': parallax.round(2).tolist(),
                 'e5_px': uv_e5.round(1).tolist(),
                 'calibration_offset_tip_minus_plane_mm': parallax.round(2).tolist()})
    print(i, json.dumps(rows[-1]), flush=True)
    time.sleep(0.25)

out = ROOT / 'reports/stage1_pose_compare.json'
out.write_text(json.dumps({'schema': 'stage1-pose-compare/1',
                           'joints_deg': {j: round(v, 2) for j, v in zip(JOINTS, joints)},
                           'fk_tip_board_mm': np.round(tip_board, 2).tolist(),
                           'rows': rows}, indent=2) + '\n')
print('wrote', out)
