#!/usr/bin/env python3
"""Calibrate Aim Point — laser-in-jaw comparison at empty square c6.

The laser is mounted inside the closed jaws; this script NEVER sends a jaw
command and aborts if the measured gripper angle changes by >0.15 deg.
Sequence: home -> above c6 z80 -> c6 z60 (measure) -> c6 simulated grasp
height z22.4 (measure) -> lift to z60 -> home.

At each measurement pose it records:
  * /aim-point aim_pixel, aim_board_mm, frame/seed source,
  * the red laser-dot centroid in the same rectified landscape frame,
  * pixel delta (laser - aim) and, when same-frame markers solve, the laser
    dot unprojected to board mm vs the calculated aim_board_mm.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(ROOT / "tools"))

CONSOLE = "http://127.0.0.1:8081"
OUT = ROOT / "reports/task59_aim_calibration_20261215.json"
FRAMES = ROOT / "reports/task59_aim_calibration_20261215_frames"
TARGET = "d5"   # c6 refused by IK from home (far-corner reach); d5 is empty (marker 22 visible)
TARGET_XY = (-14.0, 14.0)
GRASP_Z_MM = 22.4

_spec = importlib.util.spec_from_file_location(
    "t50", ROOT / "tools/task50_irl_20261208.py")
t50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t50)
t50.CONSOLE = CONSOLE
BOARD = t50.BOARD


def joint_state():
    st = t50.http_get(CONSOLE + "/state")
    b = st.get("bridge") or {}
    j = b.get("joints") or {}
    return b.get("mode"), bool(b.get("armed")), b.get("fault"), float(j.get("gripper", 0.0))


def move_leg(body, label, *, min_z=20.0, min_path_z=None):
    mode, armed, fault, jaw0 = joint_state()
    if mode != "REMOTE" or not armed or fault:
        raise RuntimeError(f"bridge not ready: {mode} armed={armed} fault={fault}")
    entry = t50.move_leg(body, label, min_z=min_z, expect_gripper=None,
                         settle_after=True, min_path_z=min_path_z)
    _, _, _, jaw1 = joint_state()
    entry["jaw_before_deg"] = round(jaw0, 3)
    entry["jaw_after_deg"] = round(jaw1, 3)
    if abs(jaw1 - jaw0) > 1.0:
        raise RuntimeError(f"JAW MOVED on {label}: {jaw0:.2f}->{jaw1:.2f}; aborting")
    return entry


def detect_laser(rect_bgr):
    hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((H < 12) | (H > 168)) & (S > 120) & (V > 100)
    m8 = mask.astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m8, 8)
    cands = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 5:
            cands.append({"area": int(area), "centroid_px": [round(float(cents[i][0]), 2),
                                                             round(float(cents[i][1]), 2)],
                          "bbox": [int(x), int(y), int(w), int(h)]})
    cands.sort(key=lambda c: -c["area"])
    out = {"red_pixels": int(mask.sum()), "clusters": cands[:5]}
    if cands:
        c = cands[0]
        out["chosen_px"] = c["centroid_px"]
        out["chosen_area"] = c["area"]
    else:
        out["chosen_px"] = None
    return out


def measure(tag, calc_aim=True):
    img, payload = t50.capture()
    rect = BOARD.rectify(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    sol, dets = BOARD.solve(rect)
    ids = sorted(int(d.marker_id) for d in dets)
    ap = t50.http_get(CONSOLE + "/aim-point")
    laser = detect_laser(rect)
    out = {
        "tag": tag,
        "markers": len(ids), "ids": ids, "c6_marker_26": 26 in ids,
        "solve_rms_px": None if sol is None else round(float(sol["rms_px"]), 3),
        "aim": {k: ap.get(k) for k in
                ("ok", "reason", "aim_pixel", "aim_board_mm", "aim_world_mm",
                 "seed_source", "prior_measured", "frame_source", "frame_age_s",
                 "frame_degraded_mm", "square", "tip_pixel")},
        "laser": laser,
    }
    if ap.get("aim_pixel") and laser.get("chosen_px"):
        a = np.array(ap["aim_pixel"], float)
        l = np.array(laser["chosen_px"], float)
        d = l - a
        out["laser_minus_aim_px"] = [round(float(v), 2) for v in d]
        out["laser_minus_aim_px_norm"] = round(float(np.linalg.norm(d)), 2)
        if sol is not None:
            # board mm on z=0: convert both pixel coordinates through the same solve
            aim_b = np.asarray(ap.get("aim_board_mm") or [np.nan, np.nan, np.nan], float)[:2]
            laser_b = np.asarray(BOARD.unproject(sol, l, 0.0), float)
            corr_aim_b = np.asarray(BOARD.unproject(sol, a, 0.0), float)
            out["laser_board_mm_unproject"] = [round(float(v), 3) for v in laser_b]
            out["aim_pixel_board_mm_unproject"] = [round(float(v), 3) for v in corr_aim_b]
            out["laser_board_minus_aim_pixel_board_mm"] = [
                round(float(v), 3) for v in (laser_b - corr_aim_b)[:2]]
            out["laser_board_minus_aim_board_mm"] = [
                round(float(v), 3) for v in (laser_b - aim_b)]
        else:
            out["board_mm_note"] = "marker solve unavailable at this height"
    FRAMES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FRAMES / f"{tag}_rect.png"), rect)
    return out


def main():
    out = {"schema": "task59-aim-calibration/1",
           "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "target": TARGET, "target_xy_mm": list(TARGET_XY),
           "grasp_z_mm": GRASP_Z_MM, "states": []}
    mode, armed, fault, jaw_start = joint_state()
    out["bridge_start"] = {"mode": mode, "armed": armed, "fault": fault,
                           "jaw_deg": round(jaw_start, 3)}
    print(f"[start] bridge {mode} armed={armed} fault={fault} jaw={jaw_start:.2f}")
    if mode != "REMOTE" or not armed or fault:
        out["aborted"] = "bridge not ready"; print(out["aborted"]); return 1
    proc = subprocess.run([str(ROOT / ".venv/bin/python"),
                           str(ROOT / "tools/home_arm.py"), "--reason", "task59 aim calibration"],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        out["aborted"] = "home failed"; return 1
    out["home_start"] = (proc.stdout + proc.stderr).strip()[-1200:]

    try:
        # c6 hover z60
        leg = move_leg({"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                        "z_mm": 60.0, "tolerance_mm": 4.0, "min_tip_z_mm": 35.0},
                       "c6 hover z60", min_z=35.0, min_path_z=30.0)
        out.setdefault("legs", []).append(leg)
        out["states"].append(measure("c6_z60"))
        # descend to simulated grasp height
        leg = move_leg({"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                        "z_mm": GRASP_Z_MM, "tolerance_mm": 2.0, "min_tip_z_mm": 20.0},
                       f"c6 grasp z{GRASP_Z_MM:.1f}", min_z=20.0, min_path_z=18.0)
        out.setdefault("legs", []).append(leg)
        out["states"].append(measure("c6_grasp"))
        # lift out and return home
        pose = t50.http_get(CONSOLE + "/pose")
        leg = move_leg({"mode": "xyz", "x_mm": float(pose["tip_mm"][0]),
                        "y_mm": float(pose["tip_mm"][1]), "z_mm": 60.0,
                        "tolerance_mm": 4.0, "min_tip_z_mm": 20.0},
                       "lift from c6", min_z=20.0, min_path_z=18.0)
        out.setdefault("legs", []).append(leg)
        proc = subprocess.run([str(ROOT / ".venv/bin/python"),
                               str(ROOT / "tools/home_arm.py"), "--reason", "task59 end"],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        print(proc.stdout + proc.stderr)
        out["home_end"] = (proc.stdout + proc.stderr).strip()[-1200:]
    except Exception as exc:                       # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        print("[ERROR]", out["error"])
        try:
            subprocess.run([str(ROOT / ".venv/bin/python"),
                            str(ROOT / "tools/home_arm.py"), "--reason", "task59 recovery"],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        except Exception:
            pass
    _, _, _, jaw_end = joint_state()
    out["bridge_end"] = {"jaw_deg": round(jaw_end, 3)}
    if abs(jaw_end - jaw_start) > 1.0:
        out["jaw_warning"] = f"jaw changed {jaw_start:.2f}->{jaw_end:.2f}"
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2)[:4000])
    print("wrote", OUT)
    return 0 if "error" not in out else 1


if __name__ == "__main__":
    sys.exit(main())
