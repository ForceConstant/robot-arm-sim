#!/usr/bin/env python3
"""Stage 1 option 1: measure camera-to-jaw offset at several tip heights.

Home first; descend in small branch-safe /move rel dz legs; at each height take
gate-passing PnP frames and compute O(z) = FK jaw tip xy - PnP gaze xy using
rendered-frame detections only (no hand-written projection, no piece, no gripper).
Print every leg, dry-run + clearance-check each one, hold roll branch, stop on
409 / fault / branch change. Leave the arm homed. Read-only w.r.t. calibration.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'live'))

from stage1_homing_irl import (FaceBoard, sense, get, post, bridge_joints,
                               BASE, MAX_RMS_PX, MIN_IDS, ROLL_BRANCH_DEG)
from cartesian_squares import (_irl_preflight, _irl_solver, _path_clearance,
                               _get_json, JOINTS)
from stage1_offset_model import Sample

Z_LEVELS = [120.0, 115.0, 110.0, 105.0, 100.0]
FRAMES_PER_LEVEL = 8


def main() -> int:
    gripper0 = float(bridge_joints()['gripper'])

    def go_home(reason):
        r = post('/recover', {'reason': reason}, timeout=120)
        if 'http_error' in r or 'error' in r:
            raise RuntimeError(f'/recover refused: {r}')
        after = float(bridge_joints()['gripper'])
        if abs(after - gripper0) > 1e-6:
            raise RuntimeError(f'GRIPPER CHANGED: {gripper0} -> {after}')
        return r

    print('HOME:', json.dumps(go_home('stage1 z-offset calibration start'))[:250],
          flush=True)
    time.sleep(1.0)
    roll0 = float(bridge_joints()['wrist_roll'])
    limits = {k: [float(v[0]), float(v[1])] for k, v in
              get(BASE + '/state')['bridge']['limits'].items()}
    kin, jaw, solver, cfg = _irl_solver(ROOT / 'live', limits)
    zone = _get_json(BASE + '/keep-in')
    board = FaceBoard(json.loads(
        (ROOT / '.private/phase11d/calibration.json').read_text()))

    leg_no = 0
    refusals = []
    branch_changes = []

    def leg(label, body):
        nonlocal leg_no
        leg_no += 1
        print(f'LEG {leg_no:02d} [{label}]: {json.dumps(body)}', flush=True)
        dry = post('/move', {**body, 'dry_run': True}, timeout=60)
        if 'http_error' in dry or 'error' in dry:
            refusals.append({'label': label, 'body': body, 'resp': dry})
            raise RuntimeError(f'dry-run refused on {label}: {dry}')
        start = [float(bridge_joints()[n]) for n in JOINTS]
        target = {k: float(v) for k, v in
                  (dry.get('target_joints') or {}).items()}
        q = [target.get(n, start[i]) for i, n in enumerate(JOINTS)]
        clear = _path_clearance(kin, jaw, start, q, zone)
        branch = abs(q[4] - roll0)
        print(f'  dry: perr {dry.get("requested", {}).get("position_error_mm")} '
              f'roll {q[4]:+.2f} branch_d {branch:.2f} clear {clear["clear"]} '
              f'worst {clear["worst"]}', flush=True)
        if not clear['clear'] or branch > ROLL_BRANCH_DEG:
            raise RuntimeError(f'pre-move check failed on {label}: '
                               f'clear={clear["clear"]} branch={branch:.2f}')
        r = post('/move', body, timeout=120)
        if 'http_error' in r or 'error' in r:
            refusals.append({'label': label, 'body': body, 'resp': r})
            raise RuntimeError(f'move refused on {label}: {r}')
        st = get(BASE + '/state', 8)['bridge']
        roll_after = float(st['joints']['wrist_roll'])
        if st['fault'] or abs(roll_after - roll0) > ROLL_BRANCH_DEG:
            branch_changes.append({'label': label, 'roll': roll_after})
            raise RuntimeError(f'fault/branch change on {label}: {st}')
        tip = get(BASE + '/keep-in', 8)['tip_mm']
        print(f'  done: settle {r.get("error_deg")} tip {tip} '
              f'roll {roll_after:+.2f}', flush=True)
        return tip

    samples = []
    for zi, z_target in enumerate(Z_LEVELS):
        cur = get(BASE + '/keep-in', 8)['tip_mm']
        dz = z_target - float(cur[2])
        if abs(dz) > 0.5:
            # Small legs only; a large rel dz hit a 409 in earlier work.
            steps = math.ceil(abs(dz) / 5.0)
            for k in range(steps):
                chunk = dz / steps
                leg(f'z-level {z_target:.0f} step {k + 1}/{steps}',
                    {'mode': 'rel', 'dx_mm': 0.0, 'dy_mm': 0.0,
                     'dz_mm': round(chunk, 2)})
                time.sleep(0.5)
        time.sleep(0.8)
        offs, frames, rejected = [], [], []
        for i in range(FRAMES_PER_LEVEL):
            s = sense(board, retries=2)
            if s['ok']:
                tip = np.array(s['tip_board_mm'], float)
                gaze = np.array(s['gaze_board_mm'], float)
                off = (tip[:2] - gaze).round(3)
                offs.append(off)
                frames.append({'i': i, 'ids': s['ids'], 'rms_px': s['rms_px'],
                               'tip': tip.round(2).tolist(),
                               'gaze': gaze.tolist(), 'offset_mm': off.tolist()})
            else:
                rejected.append({'i': i, 'reason': s.get('reason'),
                                 'rms': s.get('rms'), 'ids': s.get('ids')})
            time.sleep(0.2)
        if not offs:
            raise RuntimeError(f'no gate-passing frames at z {z_target}')
        med = np.median(np.array(offs), axis=0)
        std = np.std(np.array(offs), axis=0)
        tip = np.array(get(BASE + '/keep-in', 8)['tip_mm'], float)
        sample = Sample(float(tip[2]), (float(med[0]), float(med[1])),
                        statistics.median([f['rms_px'] for f in frames]),
                        min(len(f['ids']) for f in frames))
        samples.append(sample)
        print(f'LEVEL z={sample.z_mm:.1f}: O=({med[0]:.2f},{med[1]:.2f}) '
              f'std {std.round(2).tolist()} from {len(offs)}/{FRAMES_PER_LEVEL} '
              f'frames, ids min {sample.ids}, rms median {sample.rms_px:.2f}',
              flush=True)

    print('FINAL HOME:', json.dumps(go_home('stage1 z-offset calibration end'))[:250],
          flush=True)
    out = ROOT / 'reports/stage1_offset_by_z_20261128.json'
    out.write_text(json.dumps({
        'schema': 'stage1-offset-by-z/1',
        'gripper_before': gripper0,
        'gripper_after': float(bridge_joints()['gripper']),
        'rms_gate_px': MAX_RMS_PX, 'min_ids': MIN_IDS,
        'z_levels_requested': Z_LEVELS,
        'samples': [{'z_mm': s.z_mm, 'offset_mm': list(s.offset_mm),
                     'rms_px': s.rms_px, 'ids': s.ids} for s in samples],
        'frames': {str(s.z_mm): frames for s in samples},
        'legs': leg_no, 'refusals': refusals,
        'branch_changes': branch_changes,
    }, indent=2) + '\n')
    print('wrote', out, flush=True)
    print('SAMPLES', [(round(s.z_mm, 1), tuple(round(v, 2) for v in s.offset_mm))
                      for s in samples], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
