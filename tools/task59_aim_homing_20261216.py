#!/usr/bin/env python3
"""Task59: calibrated aim point homed onto a square centre, recorded from /stream.

Start 12,8 mm off the d5 centre at z60, then POST /move mode=aim_point to the
centre and record the app's annotated stream (yellow aim point etc.).
"""
import importlib.util, json, sys, time, threading, subprocess
from pathlib import Path
import cv2, numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path[:0] = [str(ROOT), str(ROOT / 'live'), str(ROOT / 'tools')]
CONSOLE = 'http://127.0.0.1:8081'
OUT = ROOT / 'reports/task59_aim_homing_20261216.json'
FRAMES = ROOT / 'reports/task59_aim_homing_20261216_frames'

spec = importlib.util.spec_from_file_location('t50', ROOT / 'tools/task50_irl_20261208.py')
t50 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t50); t50.CONSOLE = CONSOLE
from chess_sim import fiducials

K = np.array([[float(t50.CAL['intrinsics'][0]), 0, float(t50.CAL['intrinsics'][2])],
              [0, float(t50.CAL['intrinsics'][1]), float(t50.CAL['intrinsics'][3])], [0, 0, 1]], float)
DIST = np.asarray(t50.CAL['distortion'], float)


def st():
    s = t50.http_get(CONSOLE + '/state'); b = s.get('bridge') or {}
    return b, (b.get('joints') or {}), t50.http_get(CONSOLE + '/pose')


def move(body, label, minz=20.0, minp=18.0):
    b, j, _ = st(); j0 = float(j.get('gripper', 0.0))
    if b.get('mode') != 'REMOTE' or not b.get('armed') or b.get('fault'):
        raise RuntimeError('bridge not ready')
    leg = t50.move_leg(body, label, min_z=minz, expect_gripper=None, settle_after=True, min_path_z=minp)
    _, j1, _ = st(); j1v = float(j1.get('gripper', 0.0))
    leg['jaw_before_deg'] = round(j0, 3); leg['jaw_after_deg'] = round(j1v, 3)
    if abs(j1v - j0) > 1.0:
        raise RuntimeError(f'JAW MOVED {j0}->{j1v}')
    return leg


def laser_check():
    rgb, _ = t50.capture()
    rect = cv2.undistort(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), K, DIST)
    dets = fiducials.detect_markers(cv2.cvtColor(rect, cv2.COLOR_BGR2RGB))
    obj, img = [], []
    for d in dets:
        obj.append(np.asarray(t50.BOARD.layout.corners_mm(d.marker_id), float))
        img.append(np.asarray(d.corners, float))
    out = {'markers': sorted(int(d.marker_id) for d in dets)}
    if len(obj) < 1:
        return out
    H = cv2.findHomography(np.vstack(obj).astype(float), np.vstack(img).astype(float), 0)[0]
    def p2b(px):
        v = np.linalg.inv(H) @ np.array([px[0], px[1], 1.0]); return v[:2] / v[2]
    c = cv2.cvtColor(rect, cv2.COLOR_BGR2RGB).astype(np.int16)
    R, G, B = c[:, :, 0], c[:, :, 1], c[:, :, 2]
    m = ((R - G) > 45) & (G < 150) & ((B > G * 0.9) | ((R - G) > 60))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    bl = [(int(stats[i][4]), float(cents[i][0]), float(cents[i][1]), i) for i in range(1, n) if stats[i][4] >= 4]
    if not bl:
        return out
    # merge lobes within 55 px, biggest cluster
    par = list(range(len(bl)))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(len(bl)):
        for k in range(i + 1, len(bl)):
            if (bl[i][1] - bl[k][1]) ** 2 + (bl[i][2] - bl[k][2]) ** 2 < 55 ** 2:
                par[f(i)] = f(k)
    g = {}
    for i, b in enumerate(bl): g.setdefault(f(i), []).append(b)
    best = None
    for gg in g.values():
        sel = np.isin(lab, [b[3] for b in gg]); ys, xs = np.where(sel)
        if best is None or sel.sum() > best[0]: best = (int(sel.sum()), float(xs.mean()), float(ys.mean()))
    lb = p2b((best[1], best[2]))
    out.update({'laser_area': best[0], 'laser_px': [best[1], best[2]], 'laser_board_mm': [float(lb[0]), float(lb[1])]})
    cv2.imwrite('/tmp/homing_final_frame.png', rect)
    return out


def main():
    target = (-14.0, 14.0)          # d5 centre
    start = (target[0] - 10.0, target[1] + 0.0, 60.0)   # 10 mm -x off centre (reachable; (12,8) is not)
    if OUT.exists(): OUT.unlink()
    b, j, p = st()
    print('[start]', b.get('mode'), b.get('armed'), b.get('fault'), 'jaw', j.get('gripper'), 'tip', p.get('tip_mm'), flush=True)
    proc = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/home_arm.py'), '--reason', 'task59 homing'],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print((proc.stdout + proc.stderr).strip()[-300:], flush=True)
    if proc.returncode != 0: print('[abort] home'); return 1
    res = {'target': list(target), 'start': list(start), 'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    try:
        leg = move({'mode': 'xyz', 'x_mm': start[0], 'y_mm': start[1], 'z_mm': start[2],
                    'tolerance_mm': 4.0, 'min_tip_z_mm': 35.0}, 'start offset z60', minz=35.0, minp=30.0)
        res['start_leg'] = {'tip_mm': leg.get('tip_mm')}
        time.sleep(0.5)
        res['aim_start'] = {k: t50.http_get(CONSOLE + '/aim-point').get(k) for k in
                            ('aim_pixel', 'aim_board_mm', 'seed_source', 'aim_ray', 'square', 'ok')}
        print('[start aim]', json.dumps(res['aim_start']), flush=True)

        cap = cv2.VideoCapture(CONSOLE + '/stream')
        frames = []; stop = [False]
        def rec():
            while not stop[0]:
                ok, f = cap.read()
                if ok:
                    frames.append((time.time(), f.copy()))
        th = threading.Thread(target=rec, daemon=True); th.start()
        time.sleep(2.5)

        dry = t50.http_post(CONSOLE + '/move', {'mode': 'aim_point', 'x_mm': target[0], 'y_mm': target[1],
                                                'tolerance_mm': 1.5, 'iterations': 5, 'dry_run': True}, timeout=120)
        res['dry'] = {k: dry.get(k) for k in ('mode', 'dry_run', 'target_mm', 'tolerance_mm', 'start_aim_mm', 'steps', 'reason')} if isinstance(dry, dict) else dry
        print('[dry]', json.dumps(dry)[:500], flush=True)

        t0 = time.time()
        mv = t50.http_post(CONSOLE + '/move', {'mode': 'aim_point', 'x_mm': target[0], 'y_mm': target[1],
                                               'tolerance_mm': 1.5, 'iterations': 5}, timeout=240)
        t1 = time.time()
        res['move'] = {k: mv.get(k) for k in ('mode', 'target_mm', 'tolerance_mm', 'start_aim_mm', 'final_aim_mm',
                                              'final_error_mm', 'square', 'aim_pixel', 'offset_px', 'iterations', 'stalled')} if isinstance(mv, dict) else mv
        res['move_steps'] = mv.get('steps') if isinstance(mv, dict) else None
        res['move_seconds'] = round(t1 - t0, 2)
        print('[move]', json.dumps(res['move']), flush=True)
        for s in (mv.get('steps') or []):
            print('   step', s.get('iteration'), 'aim', s.get('aim_board_mm'), 'err', s.get('error_mm'), 'aim_px', s.get('aim_pixel'), flush=True)
        time.sleep(2.0)
        stop[0] = True; th.join(timeout=3); cap.release()
        res['frames'] = len(frames)

        ap = t50.http_get(CONSOLE + '/aim-point')
        res['aim_end'] = {k: ap.get(k) for k in ('aim_pixel', 'aim_board_mm', 'seed_source', 'aim_ray', 'square', 'ok', 'frame_age_s')}
        res['laser_end'] = laser_check()
        if res['laser_end'].get('laser_board_mm'):
            lb = res['laser_end']['laser_board_mm']
            res['laser_to_centre_mm'] = [round(lb[0] - target[0], 2), round(lb[1] - target[1], 2)]
        print('[end]', json.dumps({k: res[k] for k in ('aim_end', 'laser_end', 'laser_to_centre_mm') if k in res}), flush=True)

        FRAMES.mkdir(parents=True, exist_ok=True)
        for i, (ts, f) in enumerate(frames):
            cv2.imwrite(str(FRAMES / f'f{i:03d}.jpg'), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
        res['frame_times'] = [round(t - frames[0][0], 2) for t, _ in frames][:5]
        res['frame_shape'] = list(frames[0][1].shape) if frames else None
    except BaseException as exc:
        print('[EXCEPTION]', type(exc).__name__, str(exc)[:500], flush=True)
        res['exception'] = f'{type(exc).__name__}: {str(exc)[:300]}'
    finally:
        try:
            proc = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/home_arm.py'), '--reason', 'task59 homing end'],
                                  cwd=str(ROOT), capture_output=True, text=True, timeout=180)
            print('home:', (proc.stdout + proc.stderr).strip()[-300:], flush=True)
        except Exception as exc: print('home failed', exc)
        try:
            _, j2, _ = st(); print('jaw end', j2.get('gripper'))
        except Exception as exc: print('state', exc)
        OUT.write_text(json.dumps(res, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
