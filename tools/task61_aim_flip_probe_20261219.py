#!/usr/bin/env python3
"""Reproduce the aim readout jump after the lower descent, with timing data.

Descends to z60, servos the aim to cmd with the same rel move as the approach
tool, then descends to z40 and samples /aim-point + /state target at ~10 Hz
without moving.  Logs the readout's frame age/source/marker fields so a jump
can be tied to the cause.  Homes in finally.  No close.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tools")]
_s = importlib.util.spec_from_file_location(
    "A", ROOT / "tools/task61_approach_annotated_20261219.py")
A = importlib.util.module_from_spec(_s)
_s.loader.exec_module(A)
g = A.g
OUT = ROOT / "reports/task61_aim_flip_probe_20261219"


def sample(tag: str, rows: list) -> None:
    ap = g.get("/aim-point")
    st = g.get("/state")
    tg = st.get("target") or {}
    bd = tg.get("board") or {}
    pose = g.get("/pose")
    row = {
        "tag": tag, "t": round(time.time(), 3),
        "aim_board_mm": ap.get("aim_board_mm"),
        "aim_pixel": ap.get("aim_pixel"),
        "ok": ap.get("ok"), "reason": ap.get("reason"),
        "seed_source": ap.get("seed_source"),
        "prior_measured": ap.get("prior_measured"),
        "frame_source": ap.get("frame_source"),
        "frame_age_s": ap.get("frame_age_s"),
        "frame_meas_age_s": ap.get("frame_meas_age_s"),
        "square": ap.get("square"),
        "pose_source": bd.get("pose_source"),
        "n_in_view": bd.get("n_in_view"),
        "ids": bd.get("ids"),
        "rms_px": bd.get("rms_px"),
        "target_age_s": tg.get("age_s"),
        "status": tg.get("status"),
        "tip": pose.get("tip_mm"),
    }
    rows.append(row)
    print("S", json.dumps(row), flush=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = g.bridge()
    print("START", b.get("mode"), b.get("fault"), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        return 1
    g.post("/aim", {"x_mm": 14.0, "y_mm": 14.0, "z_mm": 15.0,
                    "label": "pawn@e5"})
    g.jaw(100.0, "open jaws")
    rows: list = []
    try:
        # approach as in the tool
        for z, floor in ((80.0, 35.0), (60.0, 35.0)):
            g.move_leg({"mode": "xyz", "x_mm": 14.0, "y_mm": 14.0, "z_mm": z,
                        "tolerance_mm": 3.0, "min_tip_z_mm": floor},
                       f"approach z{z:g}", min_path_z=floor - 2.0)
        # only servo if not already on target (same as tool)
        print("[servo z60]", A.servo_aim(60.0, 35.0), flush=True)
        pose = g.pose()
        hx, hy = round(float(pose["tip_mm"][0]), 2), round(float(pose["tip_mm"][1]), 2)
        print("hold after z60 servo", hx, hy, pose["tip_mm"], flush=True)
        g.move_leg({"mode": "xyz", "x_mm": hx, "y_mm": hy, "z_mm": 40.0,
                    "tolerance_mm": 3.0, "min_tip_z_mm": 28.0},
                   "descend z40", min_path_z=26.0)
        print("AT z40", g.pose()["tip_mm"], flush=True)
        t_end = time.time() + 10.0
        while time.time() < t_end:
            sample("z40", rows)
            time.sleep(0.12)
        print("servo check", A.servo_aim(40.0, 28.0), flush=True)
        t_end = time.time() + 3.0
        while time.time() < t_end:
            sample("z40-after-servo", rows)
            time.sleep(0.12)
    finally:
        (OUT / "samples.json").write_text(json.dumps(rows, indent=2) + "\n")
        try:
            p = subprocess.run([str(ROOT / ".venv/bin/python"),
                                str(ROOT / "tools/home_arm.py"),
                                "--reason", "task61 aim flip probe"],
                               cwd=str(ROOT), capture_output=True, text=True,
                               timeout=180)
            print((p.stdout + p.stderr).strip()[-300:], flush=True)
        except Exception as exc:
            print("home failed", exc, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
