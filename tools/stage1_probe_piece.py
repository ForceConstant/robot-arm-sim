#!/usr/bin/env python3
"""Stage 1 read-only probe: run p4_piece_fixed.one() on live frames."""
import json, sys, time
sys.path.insert(0, '/home/brian/robot-arm-sim')
sys.path.insert(0, '/home/brian/robot-arm-sim/tools')
from p4_piece_fixed import one
from p4_irl_servo_detect import grab_frame

for i in range(4):
    try:
        frame = grab_frame()
        _, out = one(frame)
        print(i, json.dumps(out), flush=True)
    except Exception as exc:
        print(i, 'ERROR', type(exc).__name__, str(exc)[:200], flush=True)
    time.sleep(0.3)
