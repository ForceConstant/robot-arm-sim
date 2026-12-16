#!/usr/bin/env python3
"""Calibrate Aim Point — repeat height ladder at d5, opposite direction.

Same measurement as the first sweep, d5 only, but going down then back up so
the height dependence can be distinguished from a one-time laser shift.
Jaws never commanded; a leg aborts if the measured gripper changes > 1 deg.
Uses the rectified camera frame (the frame /aim-point's aim_pixel lives in).
"""
from __future__ import annotations
import importlib.util, json, sys, time
from pathlib import Path
import cv2, numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path[:0] = [str(ROOT), str(ROOT / 'live'), str(ROOT / 'tools')]
CONSOLE = 'http://127.0.0.1:8081'
OUT = ROOT / 'reports/task59_aim_repeat_20261216.json'
FRAMES = ROOT / 'reports/task59_aim_repeat_20261216_frames'
_spec = importlib.util.spec_from_file_location('t50', ROOT / 'tools/task50_irl_20261208.py')
t50 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(t50)
t50.CONSOLE = CONSOLE
BOARD = t50.BOARD
from chess_sim import fiducials  # noqa
K = np.array([[float(t50.CAL['intrinsics'][0]), 0, float(t50.CAL['intrinsics'][2])],
              [0, float(t50.CAL['intrinsics'][1]), float(t50.CAL['intrinsics'][3])], [0, 0, 1]], float)
DIST = np.asarray(t50.CAL['distortion'], float)
X, Y = -14.0, 14.0
LABEL = 'd5'


def st():
    s = t50.http_get(CONSOLE + '/state')
    b = s.get('bridge') or {}
    return b, (b.get('joints') or {}), t50.http_get(CONSOLE + '/pose')


def move(body, label, *, min_z=20.0, min_path_z=18.0):
    b, j, _ = st()
    jaw0 = float(j.get('gripper', 0.0))
    if b.get('mode') != 'REMOTE' or not b.get('armed') or b.get('fault'):
        raise RuntimeError(f'bridge not ready {b.get("mode")} {b.get("armed")} {b.get("fault")}')
    leg = t50.move_leg(body, label, min_z=min_z, expect_gripper=None, settle_after=True, min_path_z=min_path_z)
    _, j1, _ = st()
    jaw1 = float(j1.get('gripper', 0.0))
    leg['jaw_before_deg'] = round(jaw0, 3); leg['jaw_after_deg'] = round(jaw1, 3)
    if abs(jaw1 - jaw0) > 1.0:
        raise RuntimeError(f'JAW MOVED {label}: {jaw0:.2f}->{jaw1:.2f}')
    return leg


def red_blobs(rect):
    rgb = cv2.cvtColor(rect, cv2.COLOR_BGR2RGB).astype(np.int16)
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    m = ((R - G) > 45) & (G < 150) & ((B > G * 0.9) | ((R - G) > 60))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        if stats[i][4] >= 4:
            out.append({'area': int(stats[i][4]), 'cx': float(cents[i][0]), 'cy': float(cents[i][1]),
                        'bbox': [int(v) for v in stats[i][:4]]})
    out.sort(key=lambda d: -d['area'])
    return out


def measure(tag):
    rgb, payload = t50.capture()
    raw = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    rect = cv2.undistort(raw, K, DIST)
    dets = fiducials.detect_markers(cv2.cvtColor(rect, cv2.COLOR_BGR2RGB))
    ids = sorted(int(d.marker_id) for d in dets)
    solved, _ = BOARD.solve(rect) if len(dets) >= 2 else (None, None)
    ap = t50.http_get(CONSOLE + '/aim-point')
    b, joints, pose = st()
    out = {'tag': tag, 'ts': time.strftime('%H:%M:%S'), 'ids': ids,
           'aim_point': {k: ap.get(k) for k in ('ok', 'reason', 'aim_pixel', 'aim_board_mm', 'aim_world_mm',
                                                'square', 'seed_source', 'prior_measured', 'frame_source',
                                                'frame_age_s', 'frame_meas_age_s', 'offset_px')},
           'joints': {k: round(float(v), 3) for k, v in joints.items()},
           'tip_mm': pose.get('tip_mm'), 'pose': pose,
           'blobs': red_blobs(rect),
           'solve': None if solved is None else {'rms_px': round(float(solved['rms_px']), 3), 'ids': solved['ids'],
                                                 'rvec': [float(v) for v in solved['rvec']],
                                                 'tvec': [float(v) for v in solved['tvec']]}}
    FRAMES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FRAMES / f'{tag}.png'), rect)
    print(f"[{tag}] ids={ids} src={out['aim_point'].get('seed_source')} aim={out['aim_point'].get('aim_pixel')} tip={out['tip_mm']} blobs={[(x['area'], round(x['cx'], 1), round(x['cy'], 1)) for x in out['blobs'][:3]]}", flush=True)
    return out


def append(e):
    data = json.loads(OUT.read_text()) if OUT.exists() else {'schema': 'task59-aim-repeat/1', 'entries': [], 'legs': []}
    data['entries'].append(e); OUT.write_text(json.dumps(data, indent=1) + '\n')


def save_leg(leg):
    data = json.loads(OUT.read_text()) if OUT.exists() else {'schema': 'task59-aim-repeat/1', 'entries': [], 'legs': []}
    data.setdefault('legs', []).append(leg); OUT.write_text(json.dumps(data, indent=1) + '\n')


def rel(target_z, label, floor=20.0):
    _, _, pp = st()
    dz = round(float(target_z) - float(pp['tip_mm'][2]), 2)
    body = {'mode': 'rel', 'dx_mm': 0.0, 'dy_mm': 0.0, 'dz_mm': dz, 'tolerance_mm': 1.5,
            'max_dz_frac': 1.8, 'min_tip_z_mm': float(floor)}
    return body, label


def main():
    if OUT.exists(): OUT.unlink()
    FRAMES.mkdir(parents=True, exist_ok=True)
    b, j, p = st()
    jaw0 = float(j.get('gripper', 0))
    print('[start]', b.get('mode'), b.get('armed'), b.get('fault'), 'jaw', jaw0, 'tip', p.get('tip_mm'), flush=True)
    import subprocess
    proc = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/home_arm.py'), '--reason', 'task59 repeat'],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print((proc.stdout + proc.stderr).strip()[-400:], flush=True)
    if proc.returncode != 0: print('[abort] home'); return 1
    try:
        body = {'mode': 'xyz', 'x_mm': X, 'y_mm': Y, 'z_mm': 60.0, 'tolerance_mm': 4.0, 'min_tip_z_mm': 35.0}
        leg = move(body, 'd5 from home z60', min_z=35.0, min_path_z=30.0); save_leg(leg)
        append(measure('z60_a'))
        # down to 45 then 22.4, then back up the ladder
        for z, fl in ((45.0, 40.0), (22.4, 20.0)):
            body, lab = rel(z, f'd5 to {z:g}', fl)
            leg = move(body, lab, min_z=fl, min_path_z=fl - 2.0); save_leg(leg)
            append(measure(f'z{z:g}'.replace('.', 'p')))
        for z in (28.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0):
            body, lab = rel(z, f'd5 up to {z:g}', 20.0)
            leg = move(body, lab, min_z=20.0, min_path_z=18.0); save_leg(leg)
            append(measure(f'z{z:g}'.replace('.', 'p')))
        body, lab = rel(60.0, 'd5 up to 60', 20.0)
        leg = move(body, lab, min_z=20.0, min_path_z=18.0); save_leg(leg)
        append(measure('z60_b'))
        # back down again to 22.4 to check repeatability after the whole trip
        for z, fl in ((45.0, 40.0), (22.4, 20.0)):
            body, lab = rel(z, f'd5 re-down to {z:g}', fl)
            leg = move(body, lab, min_z=fl, min_path_z=fl - 2.0); save_leg(leg)
            append(measure(f'z{z:g}b'.replace('.', 'p')))
    except BaseException as exc:
        print('[EXCEPTION]', type(exc).__name__, exc, flush=True)
    finally:
        try:
            proc = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/home_arm.py'), '--reason', 'task59 repeat end'],
                                  cwd=str(ROOT), capture_output=True, text=True, timeout=180)
            print('home:', (proc.stdout + proc.stderr).strip()[-300:], flush=True)
        except Exception as exc: print('home failed', exc)
        try:
            _, j2, _ = st(); print('jaw end', j2.get('gripper'), 'start', jaw0)
        except Exception as exc: print('state', exc)
    return 0


if __name__ == '__main__':
    sys.exit(main())
