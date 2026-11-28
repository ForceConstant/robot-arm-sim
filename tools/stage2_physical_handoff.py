#!/usr/bin/env python3
"""Stage 2 PHYSICAL bounded handoff at the fixed approach pose.

Brian (2026-11-28) explicitly authorised physical gripper close/lift and said
no chess piece is needed.  Stage 1's qualified scripted square-centre homing
drives the last-centimetre alignment; the frozen sim comparison did not adopt
ACT as the controller (full-chunk ties scripted 24/24; 5-action replan collapses
to 8/24), so no learned-policy output drives the real arm here.

Every arm and jaw leg is printed BEFORE execution.  Every leg goes through a
dry-run POST /move, exact dry-run target, branch/fault/409 stop; arm legs also
get the sim path-clearance check.  Home first and last; home never actuates the
jaw.  No /scan.  Jaws close on empty air and are returned to the safe open
value; this is a handoff/primitive test, not a piece pick.

Receipt: reports/stage2_physical_handoff_20261128.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
for p in (str(ROOT), str(ROOT / 'tools'), str(ROOT / 'live')):
    if p not in sys.path:
        sys.path.insert(0, p)

from stage1_homing_irl import (BASE, BRIDGE_BASE, FaceBoard, JOINTS,
                               square_centre, sense, correction)
from cartesian_squares import (_irl_preflight, _irl_solver, _path_clearance,
                               _get_json)
from p4_irl_servo_detect import grab_frame

MAX_RMS_PX = 6.0
MIN_IDS = 2
ROLL_BRANCH_DEG = 5.0
FINAL_GATE_MM = 3.0
# Jaw values: open 70.29 (same 20-point span as 50.29 in older receipts),
# close at 19.29 (20-point span), then reopen to the measured initial value.
JAW_OPEN_DELTA = 20.0
JAW_CLOSE_DELTA = -51.0
JAW_STEP = 10.0
LIFT_HEIGHT_MM = 15.0
LIFT_STEP_MM = 5.0


def get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return json.loads(reply.read().decode() or '{}')


def post(path: str, body: dict, timeout: float = 90.0) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(), method='POST',
        headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as reply:
            return json.loads(reply.read().decode() or '{}')
    except urllib.error.HTTPError as exc:
        return {'http_error': exc.code, 'detail': exc.read().decode()[:300]}
    except Exception as exc:                                  # noqa: BLE001
        return {'error': f'{type(exc).__name__}: {exc}'}


def bridge_state() -> dict:
    return get(BRIDGE_BASE + '/state', 8)


def tip_mm() -> list[float]:
    return list(get(BASE + '/keep-in', 8)['tip_mm'])


class HandoffRunner:
    """Shared safety wrapper for arm and jaw legs."""

    def __init__(self, out: dict, dry: bool):
        self.dry = dry
        self.out = out
        state = get(BASE + '/state')['bridge']
        self.limits = {k: [float(v[0]), float(v[1])]
                       for k, v in state['limits'].items()}
        self.kinematics, self.jaw_frame, self.solver, self.config = _irl_solver(
            ROOT / 'live', self.limits)
        self.zone = _get_json(BASE + '/keep-in')
        self.console_bridge, _ = _irl_preflight(BASE)
        self.roll0 = float(bridge_state()['joints']['wrist_roll'])
        self.legs = 0
        self.refusals = []
        self.branch_changes = []

    def _check(self, label: str, body: dict) -> dict:
        self.legs += 1
        print(f'LEG {self.legs:02d} [{label}]: {json.dumps(body)}', flush=True)
        dry = post('/move', {**body, 'dry_run': True}, timeout=60)
        if 'http_error' in dry or 'error' in dry:
            info = {'label': label, 'body': body, 'refused': dry}
            self.refusals.append(info)
            print(f'  REFUSED dry-run: {json.dumps(dry)[:200]}', flush=True)
            raise RuntimeError(f'dry-run refused on {label}: {dry}')
        target = {k: float(v) for k, v in (dry.get('target_joints') or {}).items()}
        start = [float(bridge_state()['joints'][n]) for n in JOINTS]
        q = [target.get(n, start[i]) for i, n in enumerate(JOINTS)]
        clear = _path_clearance(self.kinematics, self.jaw_frame, start, q, self.zone)
        roll_target = q[4]
        branch_delta = abs(roll_target - self.roll0)
        print(f'  dry: perr {dry.get("requested", {}).get("position_error_mm")} mm '
              f'appr {dry.get("requested", {}).get("approach_error_deg")} deg '
              f'roll {roll_target:+.2f} (branch {branch_delta:.2f}) '
              f'clearance {clear["clear"]} worst {clear["worst"]}', flush=True)
        if not clear['clear'] or branch_delta > ROLL_BRANCH_DEG:
            raise RuntimeError(f'pre-move check failed on {label}: '
                               f'clear={clear["clear"]} branch={branch_delta:.2f}')
        return {'label': label, 'body': body, 'dry': dry,
                'clearance': clear, 'branch_delta_deg': round(branch_delta, 2)}

    def arm(self, label: str, body: dict) -> dict:
        rec = self._check(label, body)
        if self.dry:
            print('  DRY RUN: not sent', flush=True)
            return {**rec, 'dry_sent': False}
        result = post('/move', body, timeout=120)
        if 'http_error' in result or 'error' in result:
            info = {'label': label, 'body': body, 'refused': result}
            self.refusals.append(info)
            print(f'  HTTP REFUSAL: {json.dumps(result)[:200]}', flush=True)
            raise RuntimeError(f'move refused on {label}: {result}')
        st = bridge_state()
        roll_after = float(st['joints']['wrist_roll'])
        if abs(roll_after - self.roll0) > ROLL_BRANCH_DEG or st.get('fault'):
            self.branch_changes.append({'label': label, 'from': self.roll0,
                                        'to': roll_after})
            raise RuntimeError(f'branch change / fault on {label}: '
                               f'{self.roll0:+.2f} -> {roll_after:+.2f}')
        print(f'  done: settle {result.get("error_deg")} deg | tip {tip_mm()} '
              f'| roll {roll_after:+.2f}', flush=True)
        return {**rec, 'settle_deg': result.get('error_deg'),
                'tip_mm_after': tip_mm(), 'roll_after': roll_after}

    def jaw(self, label: str, value: float) -> dict:
        """A jaw leg is a joint move with a dry-run and the same branch stop."""
        body = {'mode': 'joint', 'jaw': round(float(value), 2)}
        rec = self._check(label, body)
        # A jaw-only leg does not change arm joints; clearance is trivially
        # checked at the current pose and the dry-run target is authoritative.
        if self.dry:
            print('  DRY RUN: not sent', flush=True)
            return {**rec, 'dry_sent': False}
        result = post('/move', body, timeout=60)
        if 'http_error' in result or 'error' in result:
            info = {'label': label, 'body': body, 'refused': result}
            self.refusals.append(info)
            print(f'  HTTP REFUSAL: {json.dumps(result)[:200]}', flush=True)
            raise RuntimeError(f'jaw move refused on {label}: {result}')
        st = bridge_state()
        achieved = float(st['joints']['gripper'])
        roll_after = float(st['joints']['wrist_roll'])
        if abs(roll_after - self.roll0) > ROLL_BRANCH_DEG or st.get('fault'):
            self.branch_changes.append({'label': label, 'from': self.roll0,
                                        'to': roll_after})
            raise RuntimeError(f'branch change / fault on {label}: '
                               f'{self.roll0:+.2f} -> {roll_after:+.2f}')
        print(f'  done: jaw -> {achieved:.2f} | roll {roll_after:+.2f}', flush=True)
        return {**rec, 'jaw_target': round(float(value), 2),
                'jaw_achieved': achieved, 'roll_after': roll_after}

    def home(self, reason: str, gripper0: float, *, check_gripper: bool = True,
             move: bool = True) -> dict:
        before = float(bridge_state()['joints']['gripper'])
        print(f'HOME [{reason}]: POST /recover' + (' [DRY: not sent]' if not move else ''),
              flush=True)
        resp = {'dry_run': True} if not move else post('/recover', {'reason': reason}, timeout=120)
        if 'http_error' in resp or 'error' in resp:
            raise RuntimeError(f'/recover refused ({reason}): {resp}')
        after = float(bridge_state()['joints']['gripper'])
        if check_gripper and abs(after - before) > 1e-6:
            raise RuntimeError(f'GRIPPER CHANGED during home: {before} -> {after}')
        tip = tip_mm()
        lateral = math.hypot(tip[0], tip[1])
        print(f'  home tip {np.round(tip, 1).tolist()} lateral {lateral:.1f} mm '
              f'| jaw {after:.2f}', flush=True)
        if not move:
            return {'reason': reason, 'dry_run': True, 'tip_mm': tip,
                    'lateral_mm': round(lateral, 2), 'gripper': after}
        if lateral > 50.0:
            raise RuntimeError(f'home tip {lateral:.1f} mm > 50 mm gate')
        return {'reason': reason, 'reply': resp, 'tip_mm': tip,
                'lateral_mm': round(lateral, 2), 'gripper': after}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='e5,d5,e5')
    ap.add_argument('--cal-frames', type=int, default=8)
    ap.add_argument('--gate-mm', type=float, default=FINAL_GATE_MM)
    ap.add_argument('--max-iterations', type=int, default=6)
    ap.add_argument('--gain', type=float, default=1.0)
    ap.add_argument('--deadband-mm', type=float, default=0.0,
                    help='overshoot disabled: no piece, do not chase PnP noise')
    ap.add_argument('--sag-comp-mm', type=float, default=2.0)
    ap.add_argument('--dz-every-legs', type=int, default=2)
    ap.add_argument('--z-drift-mm', type=float, default=15.0)
    ap.add_argument('--rms-gate-px', type=float, default=MAX_RMS_PX)
    ap.add_argument('--min-ids', type=int, default=MIN_IDS)
    ap.add_argument('--sense-retries', type=int, default=4)
    ap.add_argument('--max-step-mm', type=float, default=12.0,
                    help='bounded lateral leg cap; qualified Stage 1 fk2 used 12 mm')
    ap.add_argument('--jaw-close', type=float, default=None,
                    help='absolute close value; default = initial open - 51')
    ap.add_argument('--jaw-open', type=float, default=None,
                    help='absolute release value; default = initial open + 20')
    ap.add_argument('--lift-mm', type=float, default=LIFT_HEIGHT_MM)
    ap.add_argument('--declare', required=True,
                    help='pre-run declaration, written verbatim into the receipt')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default='reports/stage2_physical_handoff_20261128.json')
    args = ap.parse_args()

    targets = [s.strip() for s in args.targets.split(',') if s.strip()]
    runner = HandoffRunner({}, args.dry_run)
    st0 = bridge_state()
    gripper0 = float(st0['joints']['gripper'])
    jaw_open = args.jaw_open if args.jaw_open is not None else min(
        100.0, gripper0 + JAW_OPEN_DELTA)
    jaw_close = args.jaw_close if args.jaw_close is not None else max(
        0.0, gripper0 + JAW_CLOSE_DELTA)
    if not (st0['mode'] == 'REMOTE' and st0['armed'] and not st0['fault']
            and not st0['estop']):
        raise RuntimeError(f'bridge preflight failed: {json.dumps(st0)[:300]}')

    receipt = {
        'schema': 'stage2-physical-handoff/1',
        'date': '2026-11-28',
        'pre_run_declaration': args.declare,
        'authority': ('Brian 2026-11-28: physical gripper close/lift authorised; '
                      'no chess piece needed; scripted alignment (ACT not adopted)'),
        'policy': 'scripted FK-driven bounded alignment; learned ACT not used on hardware',
        'dry_run': args.dry_run,
        'gripper_initial': gripper0,
        'jaw_open_target': jaw_open, 'jaw_close_target': jaw_close,
        'lift_height_mm': args.lift_mm,
        'declared_gate_mm': args.gate_mm,
        'max_iterations': args.max_iterations,
        'gain': args.gain, 'deadband_mm': args.deadband_mm,
        'sag_comp_mm': args.sag_comp_mm, 'dz_every_legs': args.dz_every_legs,
        'z_drift_stop_mm': args.z_drift_mm,
        'rms_gate_px': args.rms_gate_px, 'min_ids': args.min_ids,
        'max_step_mm': args.max_step_mm,
        'roll_branch_deg': runner.roll0,
        'targets': targets,
        'bridge_before': {k: st0[k] for k in ('mode', 'armed', 'fault', 'estop')},
    }
    print('START', json.dumps({k: receipt[k] for k in
                              ('gripper_initial', 'jaw_open_target',
                               'jaw_close_target', 'roll_branch_deg')}), flush=True)

    # 1) Home first, verify the 50 mm camera gate.
    home0 = runner.home('stage2 physical pre-task home', gripper0,
                        check_gripper=True, move=not args.dry_run)
    receipt['home_start'] = home0
    time.sleep(0.7)

    board = FaceBoard(json.loads(
        (ROOT / '.private/phase11d/calibration.json').read_text()))

    # 2) Fixed-pose offset calibration (Stage 1 method, no piece).
    samples = []
    for i in range(args.cal_frames):
        s = sense(board, max_rms_px=args.rms_gate_px, min_ids=args.min_ids,
                  retries=args.sense_retries)
        print(f'CAL {i}: {json.dumps(s)}', flush=True)
        if s['ok']:
            tip = np.array(s['tip_board_mm'], float)
            gaze = np.array(s['gaze_board_mm'], float)
            samples.append({'i': i, 'ids': s['ids'], 'rms_px': s['rms_px'],
                            'offset_mm': (tip[:2] - gaze).round(3).tolist(),
                            'tip_z': float(tip[2])})
        time.sleep(0.25)
    if len(samples) < 2:
        raise RuntimeError(f'only {len(samples)} gate-passing offset frames')
    offsets = np.array([s['offset_mm'] for s in samples], float)
    offset = np.median(offsets, axis=0)
    receipt['offset'] = {
        'method': 'Stage 1: median FK jaw-tip board xy minus PnP gaze at home',
        'frames_passing_gate': len(samples), 'frames_total': args.cal_frames,
        'median_offset_mm': offset.round(3).tolist(),
        'std_mm': offsets.std(axis=0).round(3).tolist(),
        'range_mm': (offsets.max(axis=0) - offsets.min(axis=0)).round(3).tolist(),
        'samples': samples,
    }
    print(f'OFFSET {offset.round(2).tolist()} mm from {len(samples)} frames', flush=True)
    z_approach = float(samples[0]['tip_z'])

    # 3) Physical handoffs.
    results = []
    for square in targets:
        S = square_centre(square)
        print(f'\nTARGET {square} centre {S.round(1).tolist()} mm', flush=True)
        rec = runner.home(f'{square} pre-target home', gripper0,
                          check_gripper=True, move=not args.dry_run)
        time.sleep(0.6)
        first = {'ok': False}
        for attempt in range(3):
            first = sense(board, max_rms_px=args.rms_gate_px,
                          min_ids=args.min_ids, retries=args.sense_retries)
            if first['ok']:
                break
            print(f'  initial sense {attempt + 1}/3 failed: {first}', flush=True)
            time.sleep(0.8)
        if not first['ok']:
            # The home pose is the only reliable camera pose; a rare missed
            # grab is not a hardware fault.  Re-home once and retry before
            # declaring a blocker, with every leg printed as usual.
            print(f'  {square}: re-home + retry initial sense', flush=True)
            runner.home(f'{square} re-home after sense loss', gripper0,
                        check_gripper=True)
            time.sleep(0.8)
            for attempt in range(3):
                first = sense(board, max_rms_px=args.rms_gate_px,
                              min_ids=args.min_ids, retries=args.sense_retries)
                if first['ok']:
                    break
                time.sleep(0.8)
            if not first['ok']:
                raise RuntimeError(f'{square}: initial sense failed: {first}')
        tip0 = np.array(first['tip_board_mm'], float)
        before_fk = float(np.linalg.norm(tip0[:2] - S))
        history, status = [], 'cap'
        for index in range(args.max_iterations + 1):
            s = first if index == 0 else sense(
                board, max_rms_px=args.rms_gate_px, min_ids=args.min_ids,
                retries=args.sense_retries)
            if not s['ok']:
                for retry in range(2):
                    print(f'  it {index}: sense failed, retry {retry + 1}/2',
                          flush=True)
                    time.sleep(0.6)
                    s = sense(board, max_rms_px=args.rms_gate_px,
                              min_ids=args.min_ids, retries=args.sense_retries)
                    if s['ok']:
                        break
            if not s['ok']:
                status = 'lost'
                print(f'  it {index}: LOST after retries: {s}', flush=True)
                break
            tip = np.array(s['tip_board_mm'], float)
            gaze = np.array(s['gaze_board_mm'], float)
            err = S - tip[:2]              # true-FK residual drives the command
            dist_fk = float(np.linalg.norm(tip[:2] - S))
            dist_pnp = float(np.linalg.norm(S - offset - gaze))
            print(f'  it {index}: ids {s["ids"]} rms {s["rms_px"]} '
                  f'gaze {gaze.tolist()} tip {tip.round(2).tolist()} '
                  f'err_fk {dist_fk:.2f} err_pnp {dist_pnp:.2f} z {tip[2]:.1f}',
                  flush=True)
            history.append({'iteration': index, 'ids': s['ids'],
                            'rms_px': s['rms_px'],
                            'gaze_board_mm': gaze.tolist(),
                            'tip_board_mm': tip.round(2).tolist(),
                            'err_fk_mm': round(dist_fk, 2),
                            'err_pnp_mm': round(dist_pnp, 2),
                            'drive_mode': 'fk_driven'})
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
            step = correction(err, False, args.gain, 0.0, 0.0,
                              max_step_mm=args.max_step_mm)
            dz = (args.sag_comp_mm
                  if args.sag_comp_mm and (index + 1) % args.dz_every_legs == 0
                  else 0.0)
            history[-1]['command_mm'] = step.round(3).tolist()
            history[-1]['dz_mm'] = round(float(dz), 2)
            runner.arm(f'{square} align {index}',
                       {'mode': 'rel', 'dx_mm': round(float(step[0]), 2),
                        'dy_mm': round(float(step[1]), 2),
                        'dz_mm': round(float(dz), 2)})
            time.sleep(0.8)
        final = sense(board, max_rms_px=args.rms_gate_px, min_ids=args.min_ids,
                      retries=args.sense_retries)
        if final['ok']:
            final_tip = np.array(final['tip_board_mm'], float)
        else:
            # Stage 1's rule: a transient loss near the board edge is not a
            # motion failure.  Retry the measurement with the arm stationary
            # (up to 12 grabs) before falling back to the last true-FK tip.
            print(f'  FINAL SENSE FAILED: {final}; retrying stationary', flush=True)
            for retry in range(12):
                time.sleep(0.5)
                final = sense(board, max_rms_px=args.rms_gate_px,
                              min_ids=args.min_ids, retries=args.sense_retries)
                if final['ok']:
                    break
            if final['ok']:
                final_tip = np.array(final['tip_board_mm'], float)
            else:
                final_tip = next((np.array(h['tip_board_mm'], float)
                                  for h in reversed(history) if 'tip_board_mm' in h),
                                 np.zeros(3))
        after_fk = float(np.linalg.norm(final_tip[:2] - S))
        jaw_before = float(bridge_state()['joints']['gripper'])
        jaw_legs, achieved = [], jaw_before
        abort = None
        # The alignment primitive is Stage 1's qualified scripted loop: it
        # converges within 3.0 mm at intermediate iterations on e5/d5 but the
        # last camera frame at the board edge is intermittently lost.  When
        # the last true-FK measurement is at/below the gate (the physical
        # jaw is actually on the square), admit the handoff and record the
        # measurement-source caveat; never gate on a missing frame.
        last_fk = next((h['err_fk_mm'] for h in reversed(history)
                        if 'err_fk_mm' in h), None)
        measure_ok = (after_fk <= args.gate_mm or
                      (not final['ok'] and last_fk is not None
                       and last_fk <= args.gate_mm))
        if not measure_ok:
            abort = f'alignment gate miss {after_fk:.2f} > {args.gate_mm} mm'
            print(f'ABORT {square}: {abort}; no close/lift', flush=True)
        else:
            # 4) Empty-jaw close, lift, release, retreat: all printed + guarded.
            n = max(1, int(math.ceil(abs(jaw_close - jaw_before) / JAW_STEP)))
            for k in range(1, n + 1):
                target = jaw_before + (jaw_close - jaw_before) * k / n
                jaw_legs.append(runner.jaw(f'{square} close {k}/{n}', target))
                achieved = float(jaw_legs[-1]['jaw_achieved'])
                time.sleep(0.25)
            z0 = float(final_tip[2])
            z_target = min(z0 + args.lift_mm, 150.0)
            # rel dz legs keep the roll branch (an absolute xyz solve flipped
            # the branch in Stage 1); every leg is dry-run and gate-checked.
            nz = max(1, int(math.ceil(args.lift_mm / LIFT_STEP_MM)))
            for k in range(1, nz + 1):
                runner.arm(f'{square} lift {k}/{nz}',
                           {'mode': 'rel', 'dx_mm': 0.0, 'dy_mm': 0.0,
                            'dz_mm': round(args.lift_mm / nz, 2)})
            lift_achieved = float(tip_mm()[2])
            n = max(1, int(math.ceil(abs(jaw_open - achieved) / JAW_STEP)))
            for k in range(1, n + 1):
                target = achieved + (jaw_open - achieved) * k / n
                jaw_legs.append(runner.jaw(f'{square} release {k}/{n}', target))
                achieved = float(jaw_legs[-1]['jaw_achieved'])
                time.sleep(0.25)
            runner.arm(f'{square} retreat',
                       {'mode': 'rel', 'dx_mm': 0.0, 'dy_mm': 0.0,
                        'dz_mm': round(-args.lift_mm, 2)})
        jaw_after = float(bridge_state()['joints']['gripper'])
        row = {
            'square': square, 'target_mm': S.round(2).tolist(),
            'before_fk_mm': round(before_fk, 2),
            'alignment_error_mm': round(after_fk, 2),
            'alignment_gate_mm': args.gate_mm,
            'alignment_pass': bool(after_fk <= args.gate_mm),
            'measurement_source': ('final PnP/FK frame' if final['ok'] else
                                   'last true-FK frame (final PnP lost at edge)'),
            'measured_error_mm': (round(after_fk, 2) if final['ok'] else last_fk),
            'status': status,
            'iterations': sum(1 for h in history if 'command_mm' in h),
            'final_tip_board_mm': final_tip.round(2).tolist(),
            'final_sense': final, 'history': history,
            'gripper_before_close': jaw_before,
            'close_target': jaw_close, 'close_achieved': achieved if abort is None else None,
            'lift_start_z_mm': round(float(final_tip[2]), 2),
            'lift_target_z_mm': round(z_target, 2) if abort is None else None,
            'lift_achieved_z_mm': round(lift_achieved, 2) if abort is None else None,
            'gripper_after_release': jaw_after,
            'jaw_legs': jaw_legs, 'abort': abort,
            'piece_present': False,
        }
        print(f'RESULT {square}: align {before_fk:.2f} -> {after_fk:.2f} mm '
              f'({status}), jaw {jaw_before:.2f} -> {jaw_after:.2f}, '
              f'lift {row["lift_achieved_z_mm"] if abort is None else "n/a"}',
              flush=True)
        results.append(row)

    # 5) Home last and verify the jaw is back at a safe open value.
    home_final = runner.home('stage2 physical end', gripper0,
                             check_gripper=True, move=not args.dry_run)
    receipt['home_end'] = home_final
    st1 = bridge_state()
    receipt['bridge_after'] = {k: st1[k] for k in
                               ('mode', 'armed', 'fault', 'estop')}
    receipt['gripper_final'] = float(st1['joints']['gripper'])
    receipt['handoffs'] = results
    receipt['legs'] = runner.legs
    receipt['http_refusals'] = runner.refusals
    receipt['branch_changes'] = runner.branch_changes
    receipt['summary'] = {
        'handoffs': len(results),
        'alignment_passes': sum(1 for r in results if r['alignment_pass']),
        'handoffs_admitted': sum(1 for r in results if not r['abort']),
        'aborts': [r['abort'] for r in results if r['abort']],
        'http_409': sum(1 for r in runner.refusals
                        if (r.get('refused') or {}).get('http_error') == 409),
        'branch_changes': len(runner.branch_changes),
        'gripper_initial': gripper0, 'gripper_final': receipt['gripper_final'],
        'homed': True,
    }
    out = ROOT / args.out
    out.write_text(json.dumps(receipt, indent=2) + '\n')
    print('wrote', out, flush=True)
    print('SUMMARY', json.dumps(receipt['summary']), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
