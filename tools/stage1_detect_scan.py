#!/usr/bin/env python3
"""Stage 1 read-only diagnostic: candidate deviation blobs per visible square.

Uses the existing Board/target detector geometry on a live frame; prints only.
No motion, no gripper, no scan POST.
"""
import json, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from chess_sim.board_target import Board, square_table
from p4_irl_servo_detect import grab_frame

CAL = ROOT / '.private/phase11d/calibration.json'
REF = ROOT / 'chess_sim/assets/scene/generated/board_charuco.png'

board = Board(json.loads(CAL.read_text()))
ref = cv2.imread(str(REF), cv2.IMREAD_GRAYSCALE)

frame = grab_frame()
rect_frame = board.rectify(frame)
sol, dets = board.solve(rect_frame)
if sol is None:
    print('NO POSE, markers', len(dets))
    raise SystemExit(2)
print('ids', sol['ids'], 'rms', round(sol['rms_px'], 2),
      'max', round(sol['max_px'], 2), 'cam',
      np.round(sol['camera_in_board_mm'], 1).tolist())
grey = cv2.cvtColor(rect_frame, cv2.COLOR_BGR2GRAY)
rect, valid, n, pxm = board.rectified(grey, sol, 4.0)
expected = cv2.resize(ref, (n, n), interpolation=cv2.INTER_AREA)
rows = square_table(rect_frame, expected, rect, valid, n, pxm,
                    board.layout, board, sol)
diff = cv2.absdiff(rect, expected)
mask = ((diff > 60) & (valid > 0)).astype(np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
count, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
dark_stds = [r['std'] for r in rows if r['parity'] == 'dark']
dark_means = [r['mean'] for r in rows if r['parity'] == 'dark']
floor = float(np.median(dark_stds)) if dark_stds else 0.0
dmean = float(np.median(dark_means)) if dark_means else 0.0
print('dark floor', round(floor, 1), 'dark mean', round(dmean, 1))
for r in rows:
    if r['parity'] == 'light':
        hit = r['ncc'] < 0.55
    else:
        hit = (r['std'] > max(45.0, floor + 30.0)
               or abs(r['mean'] - dmean) > 55.0)
    if not hit:
        continue
    u = int(round((r['centre_mm'][0] + 128.0) * pxm))
    v = int(round((128.0 - r['centre_mm'][1]) * pxm))
    lab = labels[min(v, n - 1), min(u, n - 1)]
    if lab == 0:
        print(r['square'], r['parity'], 'no component')
        continue
    area = stats[lab, cv2.CC_STAT_AREA] / pxm ** 2
    cx, cy = cents[lab]
    xy = board.unproject(sol, tuple(sol_uv), 0.0) if False else np.array([
        cx / pxm - 128.0, 128.0 - cy / pxm])
    print(r['square'], r['parity'], 'ncc', r['ncc'], 'area_mm2', round(float(area), 0),
          'centroid_board_mm', np.round(xy, 1).tolist(),
          'bbox_px', stats[lab, :4].tolist())
cv2.imwrite('/home/brian/robot-arm-sim/reports/stage1_detect_scan_frame.jpg', frame)
