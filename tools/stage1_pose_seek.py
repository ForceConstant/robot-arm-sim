#!/usr/bin/env python3
"""Stage 1 pose search: read-only solve of candidate approach poses.

Solves the same tip target from home through the app's own solver, prints each
leg and clearance, and writes a receipt. NO MOTION.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/brian/robot-arm-sim')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'live'))
from cartesian_squares import (_irl_preflight, _irl_solver, _path_clearance,
                               _margins, _get_json, JOINTS)

BASE = 'http://192.168.1.171:8080'
BRIDGE = 'http://192.168.1.167:8100'
bridge, zone = _irl_preflight(BASE)
limits = {k: [float(v) for v in vals] for k, vals in bridge['limits'].items()}
kinematics, jaw, solver, config = _irl_solver(ROOT / 'live', limits)
start = [float(bridge['joints'][j]) for j in JOINTS]
print('start joints', {j: round(v, 2) for j, v in zip(JOINTS, start)})

# Approach: tip hovering over e5 centred square at increasing standoff, roll
# kept on the current branch (~0 deg) or deliberately near -16.4 deg.
rows = []
for label, x, y, z in [
    ('e5-hover60', 14.0, 14.0, 60.0),
    ('e5-hover45', 14.0, 14.0, 45.0),
    ('e5-hover80', 14.0, 14.0, 80.0),
    ('centre-hover60', 0.0, 0.0, 60.0),
]:
    point = kinematics.board_point(x, y, z)
    for freeze in (True, False):
        try:
            solved, goal = solver.solve_tip(point, start, jaw, 0.0,
                                            freeze_roll=freeze) if freeze else solver.solve_tip(point, start, jaw, 0.0)
        except Exception as exc:
            print(label, 'freeze', freeze, 'ERROR', type(exc).__name__, str(exc)[:120])
            continue
        q = [float(solved['j'][j]) if False else float(solved['joints_deg'][j]) for j in JOINTS]
        clear = _path_clearance(kinematics, jaw, start, q, zone)
        margins = _margins(kinematics, q)
        print(f"{label} roll {'freeze' if freeze else 'free'}: perr "
              f"{solved['position_error_mm']:.2f} appr {solved['approach_error_deg']:.1f} "
              f"roll {q[4]:+.2f} clear {clear['clear']} worst {clear['worst']} "
              f"tight {min(margins.items(), key=lambda kv: kv[1])}")
        rows.append({'label': label, 'freeze_roll': freeze,
                     'target_mm': [x, y, z],
                     'position_error_mm': solved['position_error_mm'],
                     'approach_error_deg': solved['approach_error_deg'],
                     'joints_deg': {j: round(v, 2) for j, v in zip(JOINTS, q)},
                     'clearance': clear, 'margins': margins})

out = ROOT / 'reports/stage1_pose_seek.json'
out.write_text(json.dumps({'schema': 'stage1-pose-seek/1', 'rows': rows}, indent=2) + '\n')
print('wrote', out)
