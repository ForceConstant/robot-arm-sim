#!/usr/bin/env python3
"""Stage 1 read-only: compare rectified live face with the raw printed reference.

The p1/p4 detector compares against the face-only reference asset; ChArUco
markers are fused INTO that asset, so live markers should not create deviations.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from chess_sim.board_target import Board, square_table
from p4_irl_servo_detect import grab_frame

board = Board(json.loads((ROOT / '.private/phase11d/calibration.json').read_text()))
frame = grab_frame()
rect_frame = board.rectify(frame)
sol, dets = board.solve(rect_frame)
print('ids', sol['ids'], 'rms', round(sol['rms_px'], 2))
grey = cv2.cvtColor(rect_frame, cv2.COLOR_BGR2GRAY)
rect, valid, n, pxm = board.rectified(grey, sol, 4.0)
assets = {
    'asset_face': cv2.imread(str(ROOT / 'chess_sim/assets/scene/generated/board_charuco.png'), cv2.IMREAD_GRAYSCALE),
    'live_square': None,
}
for name, ref in assets.items():
    if ref is None:
        continue
    expected = cv2.resize(ref, (n, n), interpolation=cv2.INTER_AREA)
    rows = square_table(rect_frame, expected, rect, valid, n, pxm,
                        board.layout, board, sol)
    print(name, [(r['square'], r['parity'], r['ncc'], r['std'])
                 for r in rows])
