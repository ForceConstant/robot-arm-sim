#!/usr/bin/env python3
"""Task59 final laser check before removing the fixture: aim-vs-laser error across
squares and heights (calibrated aim ray, current aim readout code)."""
import importlib.util, json, sys, time, subprocess
from pathlib import Path
import cv2, numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path[:0] = [str(ROOT), str(ROOT / 'live'), str(ROOT / 'tools')]
CONSOLE = 'http://127.0.0.1:8081'
OUT = ROOT / 'reports/task59_aim_squares_20261216.json'
FRAMES = ROOT / 'reports/task59_aim_squares_20261216_frames'
spec = importlib.util.spec_from_file_location('t50', ROOT / 'tools/task50_irl_20261208.py')
t50 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t50); t50.CONSOLE = CONSOLE
from chess_sim import fiducials
from kinematics import square_xy
K = np.array([[float(t50.CAL['intrinsics'][0]), 0, float(t50.CAL['intrinsics'][2])],
              [0, float(t50.CAL['intrinsics'][1]), float(t50.CAL['intrinsics'][3])], [0, 0, 1]], float)
DIST = np.asarray(t50.CAL['distortion'], float)
SQUARES = ['d5', 'c4', 'd3', 'f3', 'f5', 'e2']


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


def home():
    try:
        p = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/home_arm.py'), '--reason', 'task59 squares'],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        return p.returncode
    except Exception:
        return 1


def cluster(rect):
    c = cv2.cvtColor(rect, cv2.COLOR_BGR2RGB).astype(np.int16); R, G, B = c[:, :, 0], c[:, :, 1], c[:, :, 2]
    m = ((R - G) > 45) & (G < 150) & ((B > G * 0.9) | ((R - G) > 60))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    bl = [(int(stats[i][4]), float(cents[i][0]), float(cents[i][1]), i) for i in range(1, n) if stats[i][4] >= 4]
    if not bl: return None
    par = list(range(len(bl)))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(len(bl)):
        for k in range(i + 1, len(bl)):
            if (bl[i][1] - bl[k][1]) ** 2 + (bl[i][2] - bl[k][2]) ** 2 < 55 ** 2: par[f(i)] = f(k)
    g = {}
    for i, b in enumerate(bl): g.setdefault(f(i), []).append(b)
    best = None
    for gg in g.values():
        sel = np.isin(lab, [b[3] for b in gg]); ys, xs = np.where(sel)
        if best is None or sel.sum() > best[0]: best = (int(sel.sum()), float(xs.mean()), float(ys.mean()))
    return best


def measure(sq, tag):
    rgb, _ = t50.capture()
    rect = cv2.undistort(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), K, DIST)
    dets = fiducials.detect_markers(cv2.cvtColor(rect, cv2.COLOR_BGR2RGB))
    H = None; obj = []; img = []
    for d in dets:
        obj.append(np.asarray(t50.BOARD.layout.corners_mm(d.marker_id), float)); img.append(np.asarray(d.corners, float))
    if obj:
        H = cv2.findHomography(np.vstack(obj).astype(float), np.vstack(img).astype(float), 0)[0]
    def p2b(px):
        v = np.linalg.inv(H) @ np.array([px[0], px[1], 1.0]); return v[:2] / v[2]
    time.sleep(0.5)
    ap = t50.http_get(CONSOLE + '/aim-point')
    b, j, pose = st()
    cl = cluster(rect)
    e = {'tag': tag, 'square': sq, 'ts': time.strftime('%H:%M:%S'), 'ids': sorted(int(d.marker_id) for d in dets),
         'pose': pose, 'tip_mm': pose.get('tip_mm'),
         'aim': {k: ap.get(k) for k in ('ok', 'aim_pixel', 'aim_board_mm', 'aim_ray', 'seed_source', 'frame_age_s', 'square')},
         'laser': None if cl is None else {'area': cl[0], 'px': [cl[1], cl[2]]}}
    if cl and H is not None and ap.get('aim_pixel'):
        lb = p2b((cl[1], cl[2])); ab = p2b(ap['aim_pixel']); err = ab - lb
        e['laser']['board_mm'] = [float(lb[0]), float(lb[1])]
        e['aim_px_board_mm'] = [float(ab[0]), float(ab[1])]
        e['err_mm'] = [float(err[0]), float(err[1])]; e['err_norm'] = float(np.linalg.norm(err))
    FRAMES.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(FRAMES / f'{tag}.png'), rect)
    d = json.loads(OUT.read_text()) if OUT.exists() else {'schema': 'task59-aim-squares/1', 'entries': []}
    d['entries'].append(e); OUT.write_text(json.dumps(d, indent=1) + '\n')
    print(f"[{tag}] ids={e['ids']} tip={e['tip_mm']} aim={ap.get('aim_pixel')} src={ap.get('seed_source')} laser={e['laser'] and [round(v,1) for v in e['laser']['px']]} err={e.get('err_mm')} |{e.get('err_norm',0):.2f}|mm", flush=True)
    return e


def main():
    if OUT.exists(): OUT.unlink()
    b, j, p = st()
    print('[start]', b.get('mode'), b.get('armed'), b.get('fault'), 'jaw', j.get('gripper'), 'tip', p.get('tip_mm'), flush=True)
    home()
    for sq in SQUARES:
        cx, cy = square_xy(sq)
        print('=== square', sq, (round(cx, 1), round(cy, 1)), flush=True)
        try:
            home()
            leg = move({'mode': 'xyz', 'x_mm': cx, 'y_mm': cy, 'z_mm': 60.0, 'tolerance_mm': 4.0, 'min_tip_z_mm': 35.0},
                       f'{sq} z60', minz=35.0, minp=30.0)
            measure(sq, f'{sq}_z60')
        except BaseException as exc:
            print(f'  [{sq} z60 REFUSED]', type(exc).__name__, str(exc)[:200], flush=True)
            try: home()
            except Exception: pass
            continue
        # descend: 45, 35, 22.4
        try:
            for z, fl in ((45.0, 40.0), (35.0, 30.0), (22.4, 20.0)):
                _, _, pp = st()
                dz = round(z - float(pp['tip_mm'][2]), 2)
                leg = move({'mode': 'rel', 'dx_mm': 0.0, 'dy_mm': 0.0, 'dz_mm': dz, 'tolerance_mm': 1.5,
                            'max_dz_frac': 1.8, 'min_tip_z_mm': fl}, f'{sq} z{z:g}', minz=fl, minp=fl - 2.0)
                measure(sq, f'{sq}_z{z:g}'.replace('.', 'p'))
        except BaseException as exc:
            print(f'  [{sq} descend REFUSED]', type(exc).__name__, str(exc)[:200], flush=True)
        try: home()
        except Exception: pass
    print('done', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
