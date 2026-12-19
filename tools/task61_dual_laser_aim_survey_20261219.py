#!/usr/bin/env python3
"""Extra z85 dual-laser calibration poses across the board (task 61)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/brian/robot-arm-sim")
spec = importlib.util.spec_from_file_location(
    "cal", ROOT / "tools/task61_dual_laser_aim_calib_20261219.py")
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

TARGETS = [
    ("c4_z85", -42.0, -14.0),
    ("d3_z85", -14.0, -42.0),
    ("f3_z85", 42.0, -42.0),
    ("f5_z85", 42.0, 14.0),
    ("e2_z85", 14.0, -70.0),
    ("c6_z85", -42.0, 42.0),
    ("g5_z85", 70.0, 14.0),
]


def main():
    b, j, _ = cal.joint_state()
    if b.get("mode") != "REMOTE" or not b.get("armed") or b.get("fault"):
        print("bridge not ready", b.get("mode"), b.get("armed"), b.get("fault"))
        return 1
    jaw0 = float(j.get("gripper", 0.0))
    legs = []
    try:
        for label, x, y in TARGETS:
            print(f"\n[leg] {label}: xyz ({x}, {y}, 85)", flush=True)
            try:
                leg = cal.move_leg({"mode": "xyz", "x_mm": x, "y_mm": y,
                                    "z_mm": 85.0, "tolerance_mm": 4.0,
                                    "min_tip_z_mm": 35.0},
                                   label, min_z=35.0, min_path_z=30.0)
                legs.append(leg)
                print("  tip", leg.get("tip_mm"), "jaw",
                      leg.get("jaw_before_deg"), "->", leg.get("jaw_after_deg"),
                      flush=True)
                cal.append(cal.measure(label, label.split("_")[0], 85.0))
            except (Exception, SystemExit) as exc:
                print("  REFUSED", str(exc)[:300], flush=True)
                legs.append({"label": label, "refused": str(exc)[:300]})
    finally:
        proc = subprocess.run(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "tools/home_arm.py"),
             "--reason", "task61 extra calibration poses"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        print((proc.stdout + proc.stderr).strip()[-500:], flush=True)
        _, j1, _ = cal.joint_state()
        print("jaw end", j1.get("gripper"), "start", jaw0, flush=True)
        try:
            d = json.loads(cal.OUT.read_text())
            d.setdefault("legs", []).extend(legs)
            cal.OUT.write_text(json.dumps(d, indent=2) + "\n")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
