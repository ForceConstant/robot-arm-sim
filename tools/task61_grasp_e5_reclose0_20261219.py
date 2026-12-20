#!/usr/bin/env python3
"""Re-close attempt from the recorded e5 grasp pose, jaws closing to 0 deg.

The first e5 servo attempt stopped its close at 13 deg (servo deadband, jaw
measured 13.29 = visibly not shut) and missed.  This drives the arm straight
to that same recorded z15 grasp joint pose (clearance-checked from the current
pose), slowly commands the jaws from open to 0, lifts and records /stream.
Homes in finally.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tools")]
_s = importlib.util.spec_from_file_location(
    "A", ROOT / "tools/task61_approach_annotated_20261219.py")
A = importlib.util.module_from_spec(_s)
_s.loader.exec_module(A)
g = A.g
OUT = ROOT / "reports/task61_grasp_e5_reclose0_20261219"
TARGET = A.TARGET
GRASP_JOINTS = {"shoulder_pan": -11.6, "shoulder_lift": -6.9,
                "elbow_flex": 38.29, "wrist_flex": 64.57,
                "wrist_roll": 0.18}
JAW_OPEN, JAW_CLOSE = 100.0, 0.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = g.bridge()
    print("START", b.get("mode"), b.get("fault"), b.get("joints"), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        print("ABORT bridge not ready")
        return 1
    log = {"target_mm": [float(v) for v in TARGET],
           "grasp_joints": GRASP_JOINTS, "jaw_open": JAW_OPEN,
           "jaw_close": JAW_CLOSE, "events": []}

    def save():
        (OUT / "grasp_log.json").write_text(json.dumps(log, indent=2) + "\n")

    st = g.get("/state")
    log["piece_before"] = (st.get("target") or {}).get("piece")
    print("piece before", log["piece_before"], flush=True)
    g.post("/aim", {"x_mm": float(TARGET[0]), "y_mm": float(TARGET[1]),
                    "z_mm": 15.0, "label": "pawn@e5"})
    g.jaw(JAW_OPEN, "open jaws")
    rec = g.Recorder(OUT)
    rec.start()
    time.sleep(0.8)
    try:
        print("\n[leg] to recorded z15 grasp pose", flush=True)
        target = dict(GRASP_JOINTS, gripper=JAW_OPEN)
        g.move_leg({"mode": "joint", "joints": target}, "to grasp pose",
                   min_path_z=12.0)
        # trim the joint deadband the same way: over-ask the residual
        for attempt in range(5):
            cur = g.pose()["joints_deg"]
            err = max(abs(float(cur[k]) - float(GRASP_JOINTS[k]))
                      for k in GRASP_JOINTS)
            print(f"  pose trim {attempt}: max_err {err:.3f} deg tip",
                  g.pose()["tip_mm"], flush=True)
            if err <= 0.20:
                break
            tgt = {k: round(float(w) + max(-1.5, min(1.5, float(w) - float(cur[k]))), 3)
                   for k, w in GRASP_JOINTS.items()}
            tgt["gripper"] = JAW_OPEN
            g.move_leg({"mode": "joint", "joints": tgt},
                       f"pose trim {attempt}", min_path_z=12.0)
        p = g.pose()
        ap, info = A.stable_aim()
        log["at_grasp"] = {"tip": p["tip_mm"], "joints": p["joints_deg"],
                           "aim": None if ap is None else ap.get("aim_board_mm"),
                           "aim_read": info}
        print("AT GRASP", log["at_grasp"], flush=True)
        save()

        print("\nSLOW CLOSE to 0", flush=True)
        for jv in np.linspace(JAW_OPEN, JAW_CLOSE, 13):
            g.jaw(float(jv), f"close {jv:.1f}", check=False)
        time.sleep(0.9)
        ja = float(g.bridge()["joints"]["gripper"])
        log["jaw_after_close"] = ja
        print("jaw after close", round(ja, 2), flush=True)
        save()

        tip = g.pose()["tip_mm"]
        hx, hy = round(float(tip[0]), 2), round(float(tip[1]), 2)
        for z in (30.0, 45.0, 60.0):
            print(f"\n[leg] lift z{z:g} holding ({hx},{hy})", flush=True)
            g.move_leg({"mode": "xyz", "x_mm": hx, "y_mm": hy, "z_mm": z,
                        "tolerance_mm": 3.0, "min_tip_z_mm": 10.0},
                       f"lift z{z:g}", min_path_z=9.0)
            log.setdefault("lift", []).append(
                {"z": z, "tip": g.pose()["tip_mm"],
                 "jaw": g.bridge()["joints"]["gripper"]})
            save()
        time.sleep(0.8)
        log["lifted"] = {"tip": g.pose()["tip_mm"],
                         "joints": g.pose()["joints_deg"],
                         "jaw": g.bridge()["joints"]["gripper"]}
        print("LIFTED", log["lifted"], flush=True)
        save()
    except Exception as exc:                      # noqa: BLE001
        log["error"] = f"{type(exc).__name__}: {exc}"
        print("ABORT:", log["error"], flush=True)
        save()
    finally:
        mp4 = OUT / "grasp_e5.mp4"
        info_rec = rec.stop_rec(mp4)
        log["recording"] = info_rec
        print("RECORDING", info_rec, flush=True)
        save()
        st = g.get("/state")
        log["piece_after"] = (st.get("target") or {}).get("piece")
        save()
        try:
            p = subprocess.run([str(ROOT / ".venv/bin/python"),
                                str(ROOT / "tools/home_arm.py"),
                                "--reason", "task61 e5 reclose attempt"],
                               cwd=str(ROOT), capture_output=True, text=True,
                               timeout=180)
            print((p.stdout + p.stderr).strip()[-300:], flush=True)
        except Exception as exc:
            print("home failed", exc, flush=True)
        log["final"] = {"tip": g.pose().get("tip_mm"),
                        "jaw": g.bridge().get("joints", {}).get("gripper"),
                        "mode": g.bridge().get("mode"),
                        "fault": g.bridge().get("fault"),
                        "piece": (g.get("/state").get("target") or {}).get("piece")}
        save()
        print("FINAL", log["final"], flush=True)
    return 0 if not log.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
