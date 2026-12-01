#!/usr/bin/env python3
"""Stage 2 physical handoff — FK-only measurement path.

Same bounded scripted alignment and guarded close/lift as
``stage2_physical_handoff.py``, but the measurement comes from the console's
true-FK ``/keep-in`` tip instead of marker PnP.  This is a DEGRADED measurement
path used only because the wrist camera lost board visibility during the
session (dark frames, 0-1 markers; exposure/gain/mode changes did not restore
it).  The commanded correction in Stage 1's qualified ``fk2`` run was already
the true-FK residual; PnP was a measurement gate, not the control signal.

The physical safety stack is unchanged: every leg printed before execution,
dry-run POST /move, clearance check, roll-branch hold, 409/fault stop, home
first and last.  No /scan, no learned policy on hardware, no chess piece.

Receipt: reports/stage2_physical_handoff_fkonly_20261128.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
for p in (str(ROOT), str(ROOT / 'tools'), str(ROOT / 'live')):
    if p not in sys.path:
        sys.path.insert(0, p)

from stage1_homing_irl import square_centre
from stage2_physical_handoff import (HandoffRunner, bridge_state, tip_mm,
                                     JAW_STEP, LIFT_STEP_MM)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='e5,d5,e5')
    ap.add_argument('--gate-mm', type=float, default=3.0)
    ap.add_argument('--max-iterations', type=int, default=8)
    ap.add_argument('--gain', type=float, default=1.0)
    ap.add_argument('--max-step-mm', type=float, default=12.0)
    ap.add_argument('--sag-comp-mm', type=float, default=2.0)
    ap.add_argument('--dz-every-legs', type=int, default=2)
    ap.add_argument('--z-drift-mm', type=float, default=32.0)
    ap.add_argument('--jaw-close', type=float, default=19.29)
    ap.add_argument('--jaw-open', type=float, default=70.29)
    ap.add_argument('--lift-mm', type=float, default=15.0)
    ap.add_argument('--declare', required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default='reports/stage2_physical_handoff_fkonly_20261128.json')
    args = ap.parse_args()

    targets = [s.strip() for s in args.targets.split(',') if s.strip()]
    runner = HandoffRunner({}, args.dry_run)
    st0 = bridge_state()
    gripper0 = float(st0['joints']['gripper'])
    if not (st0['mode'] == 'REMOTE' and st0['armed'] and not st0['fault']
            and not st0['estop']):
        raise RuntimeError(f'bridge preflight failed: {json.dumps(st0)[:300]}')

    receipt = {
        'schema': 'stage2-physical-handoff-fkonly/1',
        'date': '2026-11-28',
        'pre_run_declaration': args.declare,
        'measurement_path': ('console /keep-in true-FK tip (PnP gate unavailable: '
                             'wrist camera dark, 0-1 markers after run2)'),
        'control_path': ('scripted FK-driven bounded rel corrections; learned ACT '
                         'not used on hardware; no chess piece'),
        'authority': ('Brian 2026-11-28: physical gripper close/lift authorised; '
                      'no piece needed'),
        'dry_run': args.dry_run,
        'gripper_initial': gripper0,
        'jaw_close_target': args.jaw_close, 'jaw_open_target': args.jaw_open,
        'lift_height_mm': args.lift_mm,
        'gate_mm': args.gate_mm, 'gain': args.gain,
        'max_step_mm': args.max_step_mm, 'sag_comp_mm': args.sag_comp_mm,
        'dz_every_legs': args.dz_every_legs, 'z_drift_stop_mm': args.z_drift_mm,
        'max_iterations': args.max_iterations,
        'roll_branch_deg': runner.roll0,
        'targets': targets,
        'bridge_before': {k: st0[k] for k in ('mode', 'armed', 'fault', 'estop')},
    }
    print('START', json.dumps({k: receipt[k] for k in
                              ('measurement_path', 'gripper_initial',
                               'jaw_close_target', 'roll_branch_deg')}), flush=True)

    home0 = runner.home('stage2 fk-only pre-task home', gripper0,
                        check_gripper=True, move=not args.dry_run)
    receipt['home_start'] = home0
    time.sleep(0.5)

    results = []
    for square in targets:
        S = square_centre(square)
        print(f'\nTARGET {square} centre {S.round(1).tolist()} mm', flush=True)
        runner.home(f'{square} pre-target home', gripper0,
                    check_gripper=True, move=not args.dry_run)
        time.sleep(0.5)
        tip = np.array(tip_mm(), float)
        before_fk = float(np.linalg.norm(tip[:2] - S))
        z0 = float(tip[2])
        history, status = [], 'cap'
        for index in range(args.max_iterations + 1):
            tip = np.array(tip_mm(), float)
            err = S - tip[:2]
            dist = float(np.linalg.norm(err))
            drift = float(tip[2]) - z0
            print(f'  it {index}: tip {tip.round(2).tolist()} err_fk {dist:.2f} '
                  f'z {tip[2]:.1f} drift {drift:+.1f} mm', flush=True)
            history.append({'iteration': index,
                            'tip_board_mm': tip.round(2).tolist(),
                            'err_fk_mm': round(dist, 2),
                            'z_drift_mm': round(drift, 2)})
            if args.z_drift_mm and abs(drift) > args.z_drift_mm:
                status, history[-1]['stop'] = 'z_drift', 'z_drift'
                break
            if dist <= args.gate_mm:
                status = 'converged'
                break
            if index == args.max_iterations:
                status = 'cap'
                break
            scale = min(args.gain * dist, args.max_step_mm) / dist
            step = err * scale
            dz = (args.sag_comp_mm
                  if args.sag_comp_mm and (index + 1) % args.dz_every_legs == 0
                  else 0.0)
            history[-1]['command_mm'] = step.round(3).tolist()
            history[-1]['dz_mm'] = round(float(dz), 2)
            runner.arm(f'{square} align {index}',
                       {'mode': 'rel', 'dx_mm': round(float(step[0]), 2),
                        'dy_mm': round(float(step[1]), 2),
                        'dz_mm': round(float(dz), 2)})
            time.sleep(0.7)
        tip = np.array(tip_mm(), float)
        after_fk = float(np.linalg.norm(tip[:2] - S))
        jaw_before = float(bridge_state()['joints']['gripper'])
        jaw_legs, achieved = [], jaw_before
        abort = None
        if after_fk > args.gate_mm:
            abort = f'alignment gate miss {after_fk:.2f} > {args.gate_mm} mm'
            print(f'ABORT {square}: {abort}; no close/lift', flush=True)
        else:
            n = max(1, int(math.ceil(abs(args.jaw_close - jaw_before) / JAW_STEP)))
            for k in range(1, n + 1):
                target = jaw_before + (args.jaw_close - jaw_before) * k / n
                jaw_legs.append(runner.jaw(f'{square} close {k}/{n}', target))
                achieved = float(jaw_legs[-1]['jaw_achieved'])
                time.sleep(0.25)
            close_achieved = achieved
            nz = max(1, int(math.ceil(args.lift_mm / LIFT_STEP_MM)))
            # #31: grade each lift leg on what it achieved.  Without these the
            # app accepted the *solution* and a droop leg passed silently - the
            # measured failure is +5 commanded, +0.7 achieved.  With them each
            # leg must reach 75% of its command or the app returns 409, so the
            # refusal arrives per leg instead of being inferred afterwards.
            lift_refused = None
            for k in range(1, nz + 1):
                try:
                    runner.arm(f'{square} lift {k}/{nz}',
                               {'mode': 'rel', 'dx_mm': 0.0, 'dy_mm': 0.0,
                                'dz_mm': round(args.lift_mm / nz, 2),
                                'tolerance_mm': 1.0, 'min_dz_frac': 0.75})
                except RuntimeError as exc:
                    lift_refused = str(exc)
                    print(f'  LIFT LEG REFUSED (graded): {lift_refused[:200]}',
                          flush=True)
                    break
            # The rel-dz primitive droops ~4 mm per leg on this rig (measured
            # in the e5/d5 handoffs): the net lift is DOWNWARD, which is not a
            # lift.  Fall back to the app's guarded absolute xyz primitive;
            # every leg is still printed, dry-run, clearance-checked and roll-
            # branch verified.  Record the primitive actually used.
            drop = z0 - float(tip_mm()[2])
            lift_used = 'rel dz (commanded +15 mm)'
            # A graded 409 is the authoritative signal that the rel primitive
            # did not do the work; the drop measurement stays as a backstop for
            # a leg that moved without being refused.
            if lift_refused is not None or drop > 1.0:
                # Absolute xyz is refused at this pitch (12 deg approach), so
                # use two guarded joint-space shoulder-lift legs; the app's
                # /move joint mode still runs the same limits/stream guards.
                for k, lift_joint in enumerate((-17.0, -20.0), 1):
                    runner.arm(f'{square} lift joint shoulder {k}/2',
                               {'mode': 'joint',
                                'joints': {'shoulder_lift': lift_joint}})
                lift_used = ('rel dz drooped %.1f mm; joint shoulder_lift '
                             '-17/-20 deg' % drop)
            lift_achieved = float(tip_mm()[2])
            n = max(1, int(math.ceil(abs(args.jaw_open - achieved) / JAW_STEP)))
            for k in range(1, n + 1):
                target = achieved + (args.jaw_open - achieved) * k / n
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
            'status': status,
            'iterations': sum(1 for h in history if 'command_mm' in h),
            'final_tip_board_mm': tip.round(2).tolist(),
            'history': history,
            'gripper_before_close': jaw_before,
            'close_target': args.jaw_close,
            'close_achieved': close_achieved if abort is None else None,
            'lift_start_z_mm': round(z0, 2),
            'lift_target_z_mm': round(min(z0 + args.lift_mm, 150.0), 2)
                                if abort is None else None,
            'lift_achieved_z_mm': round(lift_achieved, 2) if abort is None else None,
            'lift_primitive': lift_used if abort is None else None,
            'gripper_after_release': jaw_after,
            'jaw_legs': jaw_legs, 'abort': abort,
            'piece_present': False,
            'measurement_source': 'console /keep-in true FK',
        }
        print(f'RESULT {square}: align {before_fk:.2f} -> {after_fk:.2f} mm '
              f'({status}), jaw {jaw_before:.2f} -> {jaw_after:.2f}, '
              f'lift {row["lift_achieved_z_mm"] if abort is None else "n/a"}',
              flush=True)
        results.append(row)

    home_end = runner.home('stage2 fk-only end', gripper0,
                           check_gripper=True, move=not args.dry_run)
    receipt['home_end'] = home_end
    st1 = bridge_state()
    receipt['bridge_after'] = {k: st1[k] for k in ('mode', 'armed', 'fault', 'estop')}
    receipt['gripper_final'] = float(st1['joints']['gripper'])
    receipt['handoffs'] = results
    receipt['legs'] = runner.legs
    receipt['http_refusals'] = runner.refusals
    receipt['branch_changes'] = runner.branch_changes
    receipt['summary'] = {
        'handoffs': len(results),
        'alignment_passes': sum(1 for r in results if r['alignment_pass']),
        'handoffs_completed': sum(1 for r in results if not r['abort']),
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
