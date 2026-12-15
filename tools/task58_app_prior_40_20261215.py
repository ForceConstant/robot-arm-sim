#!/usr/bin/env python3
"""Task 58 acceptance check: #50 detector at e4, 40 mm, app /prior seed.

Homes, descends over e4 with the pawn present, then for 10 settled frames:
  * fetch the app's own prior (GET /prior?square=e4; must be measured,
    seed_source=marker_solve, >=3 markers),
  * solve markers on the rectified frame for truth,
  * run edge_locate from the app prior alone and report locks/error.
No gripper command; every motion leg is dry-run, clearance-checked and printed.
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

OUT = ROOT / "reports/task58_app_prior_40_20261215.json"
FRAMES = ROOT / "reports/task58_app_prior_40_20261215_frames"
CONSOLE = "http://127.0.0.1:8081"
TARGET = "e4"

_spec = importlib.util.spec_from_file_location(
    "t50", ROOT / "tools/task50_irl_20261208.py")
t50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t50)
t50.CONSOLE = CONSOLE
t50.BRIDGE = "http://192.168.1.167:8100"

BOARD = t50.BOARD
fiducials = t50.fiducials
JOINTS = t50.JOINTS
edge_locate = t50.el


def get_prior(square=TARGET):
    return t50.http_get(CONSOLE + "/prior?square=" + square)


def rect_bgr(image_rgb):
    return BOARD.rectify(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def measure_once():
    image, payload = t50.capture()
    joints = t50.state_joints(payload)
    rect = rect_bgr(image)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    solved, dets = BOARD.solve(rect)
    ids = sorted(int(d.marker_id) for d in dets)
    out = {"ids": ids, "markers": len(ids), "marker19_present": 19 in ids}
    # wait briefly for an overlay frame at this pose if the last prior is stale
    prior = None
    for _ in range(8):
        prior = get_prior()
        if prior.get("ok") and prior.get("measured") and prior.get("age_s") is not None \
                and float(prior["age_s"]) <= 0.8:
            break
        time.sleep(0.25)
    out["prior"] = {k: prior.get(k) for k in
                    ("ok", "measured", "seed_source", "snapshot_source", "square",
                     "markers", "ids", "age_s", "rms_px", "centre_px",
                     "quad_px", "reason")}
    if solved is None:
        out["reason"] = f"{len(ids)} markers: no marker solve"
        return out, image
    grid = BOARD.grid(solved)
    truth = None
    for c in grid["centres"]:
        if c["name"] == TARGET:
            truth = np.asarray(c["uv"], float)
            break
    out["truth_px"] = [round(float(v), 2) for v in truth]
    out["solve_rms_px"] = round(float(solved["rms_px"]), 3)
    if prior.get("measured") and prior.get("quad_px"):
        quad = np.asarray(prior["quad_px"], float)
        pcentre = np.asarray(prior["centre_px"], float)
        out["prior_centre_minus_truth_px"] = [
            round(float(v), 2) for v in (pcentre - truth)]
        out["prior_centre_err_px"] = round(float(np.linalg.norm(pcentre - truth)), 2)
        fix = edge_locate.locate_square_edges(gray, prior_corners=quad)
        if fix is None:
            out["locked"] = False
            out["reason"] = "edge detector returned no lock from app prior"
        else:
            err_px = np.asarray(fix.centre_px, float) - truth
            out.update({
                "locked": True,
                "fix_centre_px": [round(float(v), 2) for v in fix.centre_px],
                "err_px": [round(float(v), 2) for v in err_px],
                "err_px_norm": round(float(np.linalg.norm(err_px)), 2),
                "mm_per_px": round(float(fix.mm_per_px), 5),
                "err_mm": round(float(np.linalg.norm(err_px) * fix.mm_per_px), 3),
                "confidence": round(float(fix.confidence), 3),
                "residual_px": [round(float(v), 2) for v in fix.residual_px],
            })
    else:
        out["locked"] = False
        out["reason"] = "app prior is not measured/marker_solve"
    return out, image


def main():
    out = {"schema": "task58-app-prior-40/1",
           "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows": []}
    proc = subprocess.run([str(ROOT / ".venv/bin/python"),
                           str(ROOT / "tools/home_arm.py")],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print(proc.stdout + proc.stderr)
    out["home_start"] = (proc.stdout + proc.stderr).strip()[-1500:]
    if proc.returncode != 0:
        OUT.write_text(json.dumps(out, indent=2) + "\n")
        return 1
    start = t50.state_joints()
    gripper0 = start[JOINTS.index("gripper")]
    for z in (80.0, 60.0, 40.0):
        leg = t50.move_leg({"mode": "xyz", "x_mm": 14.0, "y_mm": -14.0,
                            "z_mm": z, "tolerance_mm": 4.0,
                            "min_tip_z_mm": 35.0},
                           f"e4 z{z:.0f}", min_z=35.0,
                           expect_gripper=gripper0, settle_after=True)
        out.setdefault("legs", []).append(leg)
    time.sleep(2.5)   # let the app stream take fresh frames at the 40 mm pose
    FRAMES.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        if i:
            time.sleep(0.25)
        row, image = measure_once()
        row["index"] = i
        out["rows"].append(row)
        if i == 0:
            ok, buf = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if ok:
                (FRAMES / "e4_z40_app_prior.png").write_bytes(buf.tobytes())
        print(json.dumps({k: row.get(k) for k in
                          ("index", "markers", "ids", "locked", "prior_centre_err_px",
                           "err_px_norm", "err_mm", "confidence", "reason")}))
    locked = [r for r in out["rows"] if r.get("locked")]
    out["locks"] = len(locked)
    out["frames"] = len(out["rows"])
    if locked:
        out["median_mm"] = round(float(np.median([r["err_mm"] for r in locked])), 3)
        out["max_mm"] = round(float(max(r["err_mm"] for r in locked)), 3)
        out["median_px"] = round(float(np.median([r["err_px_norm"] for r in locked])), 2)
        out["max_px"] = round(float(max(r["err_px_norm"] for r in locked)), 2)
        out["prior_max_offset_px"] = round(float(max(
            r.get("prior_centre_err_px", 0.0) for r in out["rows"])), 2)
        out["seed_sources"] = sorted(set(
            r.get("prior", {}).get("seed_source") for r in out["rows"]))
        out["confident_wrong"] = [
            {"index": r["index"], "confidence": r.get("confidence"),
             "err_mm": r.get("err_mm")}
            for r in locked if r.get("confidence", 0) >= 0.7 and r.get("err_mm", 0) > 4.0]
    proc = subprocess.run([str(ROOT / ".venv/bin/python"),
                           str(ROOT / "tools/home_arm.py")],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print(proc.stdout + proc.stderr)
    out["home_end"] = (proc.stdout + proc.stderr).strip()[-1500:]
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("SUMMARY", json.dumps({k: out.get(k) for k in
                                 ("locks", "frames", "median_mm", "max_mm",
                                  "median_px", "max_px", "prior_max_offset_px",
                                  "seed_sources", "confident_wrong")}))
    return 0 if out.get("locks", 0) == 10 else 1


if __name__ == "__main__":
    sys.exit(main())
