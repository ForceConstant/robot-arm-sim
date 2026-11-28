#!/usr/bin/env python3
"""Read-only: long gate-passing offset scan at the current (home) pose."""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'live'))
from stage1_homing_irl import FaceBoard, sense, BASE, get

board = FaceBoard(json.loads(
    (ROOT / '.private/phase11d/calibration.json').read_text()))
rows = []
for i in range(40):
    s = sense(board, retries=1)
    rows.append({'i': i, 'ok': s['ok'],
                 **({k: s[k] for k in ('ids', 'rms_px', 'gaze_board_mm',
                                       'tip_board_mm', 'camera_board_mm')}
                    if s['ok'] else {'reason': s.get('reason')})})
    if s['ok']:
        tip = np.array(s['tip_board_mm'], float)
        gaze = np.array(s['gaze_board_mm'], float)
        print(i, 'OK ids', len(s['ids']), 'rms', s['rms_px'],
              'gaze', s['gaze_board_mm'], 'camera', s['camera_board_mm'],
              'offset', (tip[:2] - gaze).round(2).tolist(), flush=True)
    else:
        print(i, 'FAIL', s.get('reason'), flush=True)
    time.sleep(0.2)
good = [r for r in rows if r['ok']]
offs = np.array([[r['gaze_board_mm'][0], r['gaze_board_mm'][1]] for r in good])
tips = np.array([[r['tip_board_mm'][0], r['tip_board_mm'][1]] for r in good])
offsets = tips - offs
print('PASS', len(good), '/', len(rows))
if len(good):
    print('gaze median', np.median(offs, axis=0).round(2).tolist(),
          'std', offs.std(axis=0).round(2).tolist(),
          'range', (offs.max(0) - offs.min(0)).round(2).tolist())
    print('offset median', np.median(offsets, axis=0).round(2).tolist(),
          'std', offsets.std(axis=0).round(2).tolist(),
          'range', (offsets.max(0) - offsets.min(0)).round(2).tolist())
out = ROOT / 'reports/stage1_offset_scan_20261128.json'
out.write_text(json.dumps({'rows': rows}, indent=2) + '\n')
print('wrote', out)
