#!/usr/bin/env python3
"""Stage 1 physical qualification: fixed-pose square-centre homing.

The target is the NOMINAL square centre in board millimetres (e.g. e5 = 14,14),
located in the wrist image through marker PnP -- no piece detection, no gripper
actuation, no /scan.  At one fixed approach pose the camera-to-jaw offset is a
single measured constant O (jaw tip board xy - PnP camera-gaze board xy).  The
loop drives the gaze to (square - O) with bounded /move rel steps, re-detects
each iteration, and stops on the pre-declared 3.0 mm gate.

Safety: home first, print every leg, dry-run + local clearance check before each
move, hold the wrist-roll branch, abort on 409 / fault / branch change / z drift.
Leave the arm homed at the end.
"""
from __future__ import annotations

import argparse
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

import cv2
from chess_sim import fiducials
from chess_sim.projection import FLIP, pnp_tool_frame
from chess_sim.board_target import Board, fiducials_marker_corners
from p4_irl_servo_detect import grab_frame


class FaceBoard(Board):
    """Board.solve with one-per-id detection restricted to ChArUco face ids.

    The wrist camera can see a mat tag (id 1) at some poses; Board.solve()
    assumes every detection is on the printed face and raises ValueError.
    Filtering to the face id range is the same evidence rule phase 0 already
    uses (FIRST..LAST), and keeps the PnP math untouched.
    """

    def solve(self, frame):
        detections = fiducials.detect_markers(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        detections = [d for d in detections if 5 <= int(d.marker_id) <= 36]
        if len(detections) < MIN_IDS:
            return None, detections
        object_points, image_points = [], []
        for detection in detections:
            object_points.append(fiducials_marker_corners(
                self.layout, detection.marker_id))
            image_points.append(np.asarray(detection.corners, float))
        object_points = np.vstack(object_points)
        image_points = np.vstack(image_points)
        solved = pnp_tool_frame(object_points, image_points,
                                {'intrinsics': (self.fx, self.fy,
                                                self.cx, self.cy),
                                 'distortion': (0.0,) * 5})
        if solved is None:
            return None, detections
        transform = solved[0]
        rotation = FLIP @ transform[:3, :3]
        tvec = (FLIP @ transform[:3, 3]).reshape(3, 1)
        rvec, _ = cv2.Rodrigues(rotation)
        projected, _ = cv2.projectPoints(object_points, rvec, tvec,
                                         self.K, None)
        residuals = np.linalg.norm(projected.reshape(-1, 2) - image_points,
                                   axis=1)
        return {
            'rvec': rvec.ravel(), 'tvec': tvec.ravel(), 'R': rotation,
            'rms_px': float(np.sqrt((residuals ** 2).mean())),
            'max_px': float(residuals.max()),
            'n_corners': int(residuals.size),
            'ids': [int(d.marker_id) for d in detections],
            'camera_in_board_mm': (-rotation.T @ tvec).ravel() * 1000.0,
            'range_mm': float(np.linalg.norm(tvec)) * 1000.0,
        }, detections
from cartesian_squares import (_irl_preflight, _irl_solver, _path_clearance,
                               _get_json, JOINTS)

BASE = 'http://127.0.0.1:8080'
BRIDGE_BASE = 'http://192.168.1.167:8100'
SQUARE_MM = 28.0
MAX_RMS_PX = 6.0
MIN_IDS = 2
PRINCIPAL_PX = (320.0, 240.0)
FINAL_GATE_MM = 3.0          # declared before evaluation
MAX_ITERATIONS = 6
GAIN = 0.7
MAX_STEP_MM = 25.0
DEADBAND_MM = 4.0
OVERSHOOT_MM = 6.0
ROLL_BRANCH_DEG = 5.0
Z_DRIFT_MM = 15.0


def get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode() or '{}')


def post(path: str, body: dict, timeout: float = 90.0) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(), method='POST',
        headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or '{}')
    except urllib.error.HTTPError as exc:
        return {'http_error': exc.code, 'detail': exc.read().decode()[:300]}
    except Exception as exc:                                  # noqa: BLE001
        return {'error': f'{type(exc).__name__}: {exc}'}


def bridge_joints() -> dict:
    return get(BRIDGE_BASE + '/state', 8)['joints']


def square_centre(square: str) -> np.ndarray:
    col = ord(square[0]) - 97
    rank = int(square[1]) - 1
    return np.array([(col + 0.5) * SQUARE_MM - 4 * SQUARE_MM,
                     (rank + 0.5) * SQUARE_MM - 4 * SQUARE_MM], float)


def sense(board: Board, retries: int = 4, *,
          max_rms_px: float = MAX_RMS_PX,
          min_ids: int = MIN_IDS) -> dict:
    """One gate-passing marker PnP solve; no piece detection."""
    last = {'ok': False, 'reason': 'no frame'}
    for _ in range(retries):
        try:
            frame = grab_frame(timeout=6.0)
        except Exception as exc:                              # noqa: BLE001
            last = {'ok': False, 'reason': f'grab: {type(exc).__name__}: {exc}'}
            continue
        rect = board.rectify(frame)
        sol, dets = board.solve(rect)
        if sol is None:
            last = {'ok': False, 'reason': f'{len(dets)} markers, no pose'}
            continue
        rms = float(sol['rms_px'])
        ids = [int(v) for v in sol['ids']]
        if rms > max_rms_px or len(ids) < min_ids:
            last = {'ok': False, 'reason': f'gate: rms {rms:.2f} > {max_rms_px} '
                                          f'or ids {len(ids)} < {min_ids}',
                    'rms': round(rms, 2), 'ids': ids}
            continue
        gaze = board.unproject(sol, PRINCIPAL_PX, 0.0)
        tip = np.array(get(BASE + '/keep-in', 8)['tip_mm'], float)
        return {'ok': True, 'ids': ids, 'rms_px': round(rms, 2),
                'gaze_board_mm': np.round(gaze, 2).tolist(),
                'tip_board_mm': np.round(tip, 2).tolist(),
                'camera_board_mm': np.round(np.asarray(
                    sol['camera_in_board_mm'], float)[:2], 2).tolist()}
    return last


class Runner:
    def __init__(self, dry: bool, out: dict):
        self.dry = dry
        self.out = out
        self.kinematics, self.jaw, self.solver, self.config = _irl_solver(
            ROOT / 'live', self.limits)
        self.zone = _get_json(BASE + '/keep-in')
        self.console_bridge, _ = _irl_preflight(BASE)
        self.roll0 = float(bridge_joints()['wrist_roll'])
        self.legs = 0
        self.refusals = []
        self.branch_changes = []

    @property
    def limits(self) -> dict:
        state = get(BASE + '/state')['bridge']
        return {k: [float(v[0]), float(v[1])]
                for k, v in state['limits'].items()}

    def leg(self, label: str, body: dict) -> dict:
        """Print, dry-run, clearance-check, then execute one move leg."""
        self.legs += 1
        print(f'LEG {self.legs:02d} [{label}]: {json.dumps(body)}', flush=True)
        dry = post('/move', {**body, 'dry_run': True}, timeout=60)
        if 'http_error' in dry or 'error' in dry:
            info = {'label': label, 'body': body, 'refused': dry}
            self.refusals.append(info)
            print(f'  REFUSED dry-run: {json.dumps(dry)[:200]}', flush=True)
            raise RuntimeError(f'dry-run refused on {label}: {dry}')
        target = {k: float(v) for k, v in (dry.get('target_joints') or {}).items()}
        start = [float(bridge_joints()[n]) for n in JOINTS]
        q = [target.get(n, start[i]) for i, n in enumerate(JOINTS)]
        clear = _path_clearance(self.kinematics, self.jaw, start, q, self.zone)
        roll_target = q[4]
        branch_delta = abs(roll_target - self.roll0)
        print(f'  dry: perr {dry.get("requested", {}).get("position_error_mm")} mm '
              f'appr {dry.get("requested", {}).get("approach_error_deg")} deg '
              f'roll {roll_target:+.2f} (branch {branch_delta:.2f}) '
              f'clearance {clear["clear"]} worst {clear["worst"]}', flush=True)
        if not clear['clear'] or branch_delta > ROLL_BRANCH_DEG:
            raise RuntimeError(f'pre-move check failed on {label}: '
                               f'clear={clear["clear"]} branch={branch_delta:.2f}')
        if self.dry:
            print('  DRY RUN: not sent', flush=True)
            return {'label': label, 'dry': True, 'clearance': clear}
        result = post('/move', body, timeout=120)
        if 'http_error' in result or 'error' in result:
            info = {'label': label, 'body': body, 'refused': result}
            self.refusals.append(info)
            print(f'  HTTP REFUSAL: {json.dumps(result)[:200]}', flush=True)
            raise RuntimeError(f'move refused on {label}: {result}')
        st = bridge_joints()
        roll_after = float(st['wrist_roll'])
        if abs(roll_after - self.roll0) > ROLL_BRANCH_DEG or st.get('fault'):
            self.branch_changes.append({'label': label, 'from': self.roll0,
                                        'to': roll_after})
            raise RuntimeError(f'branch change / fault on {label}: '
                               f'{self.roll0:+.2f} -> {roll_after:+.2f}')
        tip = get(BASE + '/keep-in', 8)['tip_mm']
        print(f'  done: settle {result.get("error_deg")} deg | tip {tip} '
              f'| roll {roll_after:+.2f}', flush=True)
        return {'label': label, 'body': body, 'clearance': clear,
                'settle_deg': result.get('error_deg'), 'tip_mm': tip,
                'roll_after': roll_after}


def last_fk_tip(history: list[dict]) -> np.ndarray:
    """Last measured true-FK tip from a target history; never PnP/derived.

    Used when detection is lost at the final measurement so the receipt still
    reports an honest, FK-sourced error instead of crashing or inventing data.
    """
    for row in reversed(history):
        if 'tip_board_mm' in row:
            return np.array(row['tip_board_mm'], float)
    return np.zeros(3)


def correction(error: np.ndarray, last: bool, gain: float = GAIN,
               deadband_mm: float = DEADBAND_MM,
               overshoot_mm: float = OVERSHOOT_MM,
               max_step_mm: float = MAX_STEP_MM) -> np.ndarray:
    dist = float(np.linalg.norm(error))
    if dist <= 1e-9:
        return np.zeros(2)
    scale = min(gain * dist, max_step_mm) / dist
    out = error * scale
    if last and deadband_mm > 0 and dist <= deadband_mm:
        out = out + error * (min(overshoot_mm, max_step_mm) / dist)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--z', type=float, default=60.0,
                    help='approach height if --approach xyz is selected')
    ap.add_argument('--approach', choices=['home', 'xyz'], default='home',
                    help='home: use the stored home pose as the fixed approach '
                         'pose (many face markers, stable offset); '
                         'xyz: drive to (0,0,z) first')
    ap.add_argument('--targets', default='e5,d5,f5,e4,e6')
    ap.add_argument('--cal-frames', type=int, default=10)
    ap.add_argument('--gate-mm', type=float, default=FINAL_GATE_MM)
    ap.add_argument('--gain', type=float, default=GAIN)
    ap.add_argument('--deadband-mm', type=float, default=DEADBAND_MM,
                    help='errors below this use overshoot-then-return; '
                         '0 disables overshoot'
    )
    ap.add_argument('--overshoot-mm', type=float, default=OVERSHOOT_MM)
    ap.add_argument('--z-drift-mm', type=float, default=0.0,
                    help='stop when |tip z - calibrated z| exceeds this; '
                         '0 disables the stop')
    ap.add_argument('--offset-by-z', default=None,
                    help='JSON receipt from stage1_measure_offset_by_z.py; '
                         'if set, use the height-dependent O(z) model')
    ap.add_argument('--max-iterations', type=int, default=MAX_ITERATIONS)
    ap.add_argument('--max-step-mm', type=float, default=MAX_STEP_MM,
                    help='bounded per-leg lateral step cap (default 25 mm)')
    ap.add_argument('--sag-comp-mm', type=float, default=0.0,
                    help='small positive board-z nudge per lateral correction '
                         'to counter measured ~4-5 mm settle sag; 0 disables')
    ap.add_argument('--dz-every-legs', type=int, default=1,
                    help='apply sag compensation once per N correction legs')
    ap.add_argument('--drive-fk', action='store_true',
                    help='command the true-FK residual (tip_board - square) '
                         'instead of the PnP gaze residual; still requires a '
                         'gate-passing marker solve for measurement')
    ap.add_argument('--min-ids', type=int, default=MIN_IDS,
                    help='minimum face-marker ids for a measurement to drive '
                         'a correction (default 2)')
    ap.add_argument('--rms-gate-px', type=float, default=MAX_RMS_PX,
                    help='max per-component reprojection RMS px to drive a '
                         'correction (default 6.0)')
    ap.add_argument('--sense-retries', type=int, default=4,
                    help='frame-grab retries per sense call (default 4)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--declare', default='',
                    help='pre-run declaration of gate, cap, sag rule and '
                         'stop condition, written verbatim into the receipt')
    ap.add_argument('--out', default='reports/stage1_homing_irl_20261128.json')
    args = ap.parse_args()

    targets = [s.strip() for s in args.targets.split(',') if s.strip()]
    runner = Runner(args.dry_run, {})
    gripper0 = float(bridge_joints()['gripper'])

    def go_home(reason: str) -> dict:
        """Home with no gripper change; print the reply and verify the gripper."""
        resp = post('/recover', {'reason': reason}, timeout=120)
        if 'http_error' in resp or 'error' in resp:
            raise RuntimeError(f'/recover refused ({reason}): {resp}')
        after = float(bridge_joints()['gripper'])
        if abs(after - gripper0) > 1e-6:
            raise RuntimeError(f'GRIPPER CHANGED during home: {gripper0} -> {after}')
        return resp

    receipt = {
        'schema': 'stage1-square-centre-homing/1',
        'declared_gate_mm': args.gate_mm,
        'max_iterations': args.max_iterations,
        'gain': args.gain, 'z_drift_stop_mm': args.z_drift_mm,
        'max_step_mm': args.max_step_mm,
        'sag_comp_mm': args.sag_comp_mm,
        'dz_every_legs': args.dz_every_legs,
        'deadband_mm': args.deadband_mm, 'overshoot_mm': args.overshoot_mm,
        'rms_gate_px': args.rms_gate_px, 'min_ids': args.min_ids,
        'drive_fk': args.drive_fk,
        'approach': args.approach, 'approach_z_mm': args.z,
        'dry_run': args.dry_run,
        'pre_run_declaration': args.declare,
        'roll_branch_deg': runner.roll0,
        'targets': targets,
    }

    # Home first (read-only check then the stored pose if needed).
    print('HOME:', json.dumps(get(BASE + '/keep-in', 8)), flush=True)
    home_check = go_home('stage1 homing preflight') if not args.dry_run \
        else {'dry_run': True}
    print('home reply:', json.dumps(home_check)[:250], flush=True)
    tip_home = np.array(get(BASE + '/keep-in', 8)['tip_mm'], float)
    print(f'home tip {tip_home.round(1).tolist()} lateral '
          f'{float(np.linalg.norm(tip_home[:2])):.1f} mm', flush=True)

    offset_model = None
    if args.offset_by_z:
        from stage1_offset_model import HeightOffsetModel, Sample
        zrep = json.loads((ROOT / args.offset_by_z).read_text())
        samples = [Sample(s['z_mm'], tuple(s['offset_mm']),
                          s['rms_px'], s['ids']) for s in zrep['samples']]
        offset_model = HeightOffsetModel(samples)
        receipt['offset_model'] = {
            'source': args.offset_by_z,
            'samples': [{'z_mm': s.z_mm, 'offset_mm': list(s.offset_mm),
                         'rms_px': s.rms_px, 'ids': s.ids}
                        for s in offset_model.samples],
            'corridor_mm': list(offset_model.corridor()),
        }
        print('OFFSET MODEL O(z):', [(round(s.z_mm, 1),
                                      tuple(round(v, 2) for v in s.offset_mm))
                                     for s in offset_model.samples], flush=True)

    board = FaceBoard(json.loads(
        (ROOT / '.private/phase11d/calibration.json').read_text()))

    # --- fixed approach pose -------------------------------------------------
    # The stored home pose is the accepted fixed approach pose: within the
    # 50 mm gate, repeatable, and the only pose known to see the board.
    approach = {'mode': 'xyz', 'x_mm': 0.0, 'y_mm': 0.0, 'z_mm': args.z}
    if args.approach == 'xyz':
        runner.leg('approach pose', approach)
        time.sleep(0.8)
    else:
        print('approach: stored home pose (one repeatable pose)', flush=True)

    # --- offset calibration at that pose -----------------------------------
    samples = []
    for i in range(args.cal_frames):
        s = sense(board, max_rms_px=args.rms_gate_px,
                  min_ids=args.min_ids, retries=args.sense_retries)
        print(f'CAL {i}: {json.dumps(s)}', flush=True)
        if s['ok']:
            tip = np.array(s['tip_board_mm'], float)
            gaze = np.array(s['gaze_board_mm'], float)
            samples.append({'i': i, 'ids': s['ids'], 'rms_px': s['rms_px'],
                            'tip_xy': tip[:2].tolist(),
                            'gaze_xy': gaze.tolist(),
                            'offset_mm': (tip[:2] - gaze).round(3).tolist(),
                            'tip_z': float(tip[2])})
        time.sleep(0.25)
    if len(samples) < 2:
        raise RuntimeError(f'only {len(samples)} gate-passing offset frames; '
                           'need >= 2')
    offsets = np.array([s['offset_mm'] for s in samples], float)
    offset = np.median(offsets, axis=0)
    spread = offsets.std(axis=0)
    rng = offsets.max(axis=0) - offsets.min(axis=0)
    receipt['offset'] = {
        'method': 'median of gate-passing PnP frames: FK jaw-tip board xy '
                  'minus board.unproject((320,240), z=0), at fixed approach pose',
        'frames_total': args.cal_frames,
        'frames_passing_gate': len(samples),
        'rejected': args.cal_frames - len(samples),
        'median_offset_mm': offset.round(3).tolist(),
        'std_mm': spread.round(3).tolist(),
        'range_mm': rng.round(3).tolist(),
        'samples': samples,
    }
    print(f'OFFSET median {offset.round(2).tolist()} mm, std '
          f'{spread.round(2).tolist()}, range {rng.round(2).tolist()} '
          f'({len(samples)}/{args.cal_frames} frames)', flush=True)

    z_approach = float(samples[0]['tip_z'])

    # --- per-target convergence --------------------------------------------
    results = []
    for square in targets:
        S = square_centre(square)
        print(f'\nTARGET {square} square centre {S.round(1).tolist()} mm', flush=True)
        if args.approach == 'xyz':
            runner.leg(f'{square} back to approach', approach)
            time.sleep(0.7)
        else:
            # Return to the fixed approach pose: the offset is calibrated there.
            print('LEG [home before target]: /recover to stored home', flush=True)
            rec = go_home(f'{square} pre-target home')
            print('  home legs:', json.dumps(rec.get('legs')), flush=True)
            time.sleep(0.7)
        first = {'ok': False}
        for attempt in range(3):
            first = sense(board, max_rms_px=args.rms_gate_px,
                          min_ids=args.min_ids, retries=args.sense_retries)
            if first['ok']:
                break
            print(f'  {square}: initial sense attempt {attempt + 1}/3 failed: '
                  f'{first}', flush=True)
            time.sleep(0.8)
        if not first['ok']:
            raise RuntimeError(f'{square}: initial sense failed after 3 tries: '
                               f'{first}')
        tip0 = np.array(first['tip_board_mm'], float)
        gaze0 = np.array(first['gaze_board_mm'], float)
        before_fk = float(np.linalg.norm(tip0[:2] - S))
        history = []
        desired_gaze = S - offset
        status = 'cap'
        for index in range(args.max_iterations + 1):
            s = first if index == 0 else sense(
                board, max_rms_px=args.rms_gate_px, min_ids=args.min_ids,
                retries=args.sense_retries)
            if not s['ok']:
                # Transient bad frames are common at low standoff. Retry the
                # measurement without moving the arm before declaring loss.
                for retry in range(2):
                    print(f'  it {index}: sense failed ({s["reason"]}), '
                          f'retry {retry + 1}/2', flush=True)
                    time.sleep(0.6)
                    s = sense(board, max_rms_px=args.rms_gate_px,
                              min_ids=args.min_ids,
                              retries=args.sense_retries)
                    if s['ok']:
                        break
            if not s['ok']:
                status = 'lost'
                print(f'  it {index}: LOST after retries: {s}', flush=True)
                # Preserve the last FK tip so the final measurement has an
                # honest fallback instead of crashing the receipt writer.
                history.append({'iteration': index, 'sense': s,
                                'tip_board_mm': history[-1]['tip_board_mm']
                                if history else [0.0, 0.0, 0.0]})
                break
            # s may have been replaced by a successful retry: recompute.
            tip = np.array(s['tip_board_mm'], float)
            gaze = np.array(s['gaze_board_mm'], float)
            err = desired_gaze - gaze
            dist_pnp = float(np.linalg.norm(err))
            dist_fk = float(np.linalg.norm(tip[:2] - S))
            if args.drive_fk:
                # Drive the true-FK residual. PnP is still required for a
                # gate-passing measurement, but the command comes from FK so
                # edge-square PnP/FK disagreement cannot mis-steer the arm.
                err = S - tip[:2]
                history_note = 'fk_driven'
            else:
                history_note = ''
            print(f'  it {index}: ids {s["ids"]} rms {s["rms_px"]} '
                  f'gaze {gaze.tolist()} tip {tip.round(2).tolist()} '
                  f'err_pnp {dist_pnp:.2f} err_fk {dist_fk:.2f} mm z {tip[2]:.1f}',
                  flush=True)
            history.append({'iteration': index, 'ids': s['ids'],
                            'rms_px': s['rms_px'],
                            'gaze_board_mm': gaze.tolist(),
                            'tip_board_mm': tip.round(2).tolist(),
                            'err_pnp_mm': round(dist_pnp, 2),
                            'err_fk_mm': round(dist_fk, 2),
                            'drive_mode': history_note})
            drift = float(tip[2]) - z_approach
            history[-1]['z_drift_mm'] = round(drift, 2)
            if args.z_drift_mm and abs(drift) > args.z_drift_mm:
                status = 'z_drift'
                break
            if dist_fk <= args.gate_mm:
                status = 'converged'
                break
            if index == args.max_iterations:
                status = 'cap'
                break
            last = (args.deadband_mm > 0 and
                    (dist_fk if args.drive_fk else dist_pnp)
                    <= args.deadband_mm)
            if offset_model is not None:
                # Height-dependent O(z): recompute the desired gaze at the
                # CURRENT tip height instead of using the single O0 constant.
                o_z = offset_model.at(float(tip[2]))
                desired_gaze_z = S - np.array(o_z)
                err = desired_gaze_z - gaze
                dist_pnp = float(np.linalg.norm(err))
                last = (args.deadband_mm > 0
                        and dist_pnp <= args.deadband_mm)
                history[-1]['err_pnp_mm'] = round(dist_pnp, 2)
                history[-1]['offset_at_z_mm'] = [round(v, 3) for v in o_z]
                print(f'    O(z={tip[2]:.1f}) = {tuple(round(v, 2) for v in o_z)}',
                      flush=True)
            step = correction(err, last, args.gain,
                              args.deadband_mm, args.overshoot_mm,
                              max_step_mm=args.max_step_mm)
            # The rel primitive is branch-safe (verified across five targets).
            # dz is exactly 0 unless a small, explicitly declared sag
            # compensation is enabled: an absolute xyz solve flipped the roll
            # branch, and a large rel dz (8 mm) hit a 409.
            dz = (args.sag_comp_mm
                  if args.sag_comp_mm and (index + 1) % args.dz_every_legs == 0
                  else 0.0)
            history[-1]['command_mm'] = step.round(3).tolist()
            history[-1]['dz_mm'] = round(float(dz), 2)
            history[-1]['overshoot'] = bool(last)
            runner.leg(f'{square} correction {index}',
                       {'mode': 'rel', 'dx_mm': round(float(step[0]), 2),
                        'dy_mm': round(float(step[1]), 2),
                        'dz_mm': round(float(dz), 2)})
            time.sleep(0.8)
        final = sense(board, max_rms_px=args.rms_gate_px,
                      min_ids=args.min_ids, retries=args.sense_retries)
        if final['ok']:
            final_tip = np.array(final['tip_board_mm'], float)
        else:
            # Last measured FK tip from the loop; never a PnP-only number.
            final_tip = last_fk_tip(history)
            print(f'  FINAL SENSE FAILED: {final}; using last FK tip '
                  f'{final_tip.round(2).tolist()}', flush=True)
        after_fk = float(np.linalg.norm(final_tip[:2] - S))
        row = {
            'square': square, 'target_mm': S.round(2).tolist(),
            'before_fk_mm': round(before_fk, 2),
            'after_fk_mm': round(after_fk, 2),
            'status': status,
            'iterations': sum(1 for h in history if 'command_mm' in h),
            'pass': bool(after_fk <= args.gate_mm),
            'final_tip_board_mm': final_tip.round(2).tolist(),
            'final_sense': final, 'history': history,
        }
        print(f'  RESULT {square}: before {before_fk:.2f} -> after {after_fk:.2f} '
              f'mm, {row["iterations"]} iterations, {status}, '
              f'pass={row["pass"]}', flush=True)
        results.append(row)

    # Leave the arm homed.
    if not args.dry_run:
        print('FINAL HOME:', json.dumps(go_home('stage1 homing end')), flush=True)
    receipt['qualification'] = results
    receipt['legs'] = runner.legs
    receipt['http_refusals'] = runner.refusals
    receipt['branch_changes'] = runner.branch_changes
    receipt['summary'] = {
        'targets': len(results),
        'passed': sum(1 for r in results if r['pass']),
        'before_mm': [r['before_fk_mm'] for r in results],
        'after_mm': [r['after_fk_mm'] for r in results],
        'iterations': [r['iterations'] for r in results],
        'http_409': sum(1 for r in runner.refusals
                        if (r.get('refused') or {}).get('http_error') == 409),
        'branch_changes': len(runner.branch_changes),
    }
    out = ROOT / args.out
    out.write_text(json.dumps(receipt, indent=2) + '\n')
    print('wrote', out, flush=True)
    print('SUMMARY', json.dumps(receipt['summary']), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
