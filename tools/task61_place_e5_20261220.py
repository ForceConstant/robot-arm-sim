#!/usr/bin/env python3
"""Put the held pawn back on e5 and release it, recorded from /stream.

The pawn was picked up from the recorded z15 joint pose (jaws closed to 0.48
deg) and the arm was homed still holding it.  This drives back to the same
joint pose with the jaws closed, slowly opens the jaws to release the pawn on
e5, lifts away, stops the recording and homes.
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
OUT = ROOT / "reports/task61_place_e5_20261220"
GRASP_JOINTS = {"shoulder_pan": -11.6, "shoulder_lift": -6.9,
                "elbow_flex": 38.29, "wrist_flex": 64.57,
                "wrist_roll": 0.18}
JAW_HELD, JAW_OPEN = 0.0, 100.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = g.bridge()
    print("START", b.get("mode"), b.get("fault"), b.get("joints"), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        print("ABORT bridge not ready")
        return 1
    log = {"grasp_joints": GRASP_JOINTS, "jaw_open": JAW_OPEN, "events": []}

    def save():
        (OUT / "place_log.json").write_text(json.dumps(log, indent=2) + "\n")

    p0 = g.pose()
    log["start"] = {"tip": p0["tip_mm"], "joints": p0["joints_deg"],
                    "jaw": g.bridge()["joints"]["gripper"]}
    print("start", log["start"], flush=True)
    rec = g.Recorder(OUT)
    rec.start()
    time.sleep(0.8)
    try:
        print("\n[leg] to e5 z15 pose (jaws held shut)", flush=True)
        tgt0 = dict(GRASP_JOINTS, gripper=JAW_HELD)
        g.move_leg({"mode": "joint", "joints": tgt0}, "to place pose",
                   min_path_z=12.0)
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
            tgt["gripper"] = JAW_HELD
            g.move_leg({"mode": "joint", "joints": tgt},
                       f"place trim {attempt}", min_path_z=12.0)
        p = g.pose()
        log["at_place"] = {"tip": p["tip_mm"], "joints": p["joints_deg"],
                           "jaw": g.bridge()["joints"]["gripper"]}
        print("AT PLACE", log["at_place"], flush=True)
        save()
        time.sleep(0.5)

        print("\nSLOW OPEN to release", flush=True)
        for jv in np.linspace(float(g.bridge()["joints"]["gripper"]),
                              JAW_OPEN, 13):
            g.jaw(float(jv), f"open {jv:.1f}", check=False)
        time.sleep(0.9)
        ja = float(g.bridge()["joints"]["gripper"])
        log["jaw_after_open"] = ja
        st = g.get("/state")
        log["piece_after_release"] = (st.get("target") or {}).get("piece")
        print("jaw after open", round(ja, 2), "piece",
              log["piece_after_release"], flush=True)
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
                         "joints": g.pose()["joints_deg"]}
        print("LIFTED", log["lifted"], flush=True)
        save()
    except Exception as exc:                      # noqa: BLE001
        log["error"] = f"{type(exc).__name__}: {exc}"
        print("ABORT:", log["error"], flush=True)
        save()
    finally:
        mp4 = OUT / "place_e5.mp4"
        info = rec.stop_rec(mp4)
        log["recording"] = info
        print("RECORDING", info, flush=True)
        st = g.get("/state")
        log["piece_after"] = (st.get("target") or {}).get("piece")
        save()
        try:
            p = subprocess.run([str(ROOT / ".venv/bin/python"),
                                str(ROOT / "tools/home_arm.py"),
                                "--reason", "task61 place e5"],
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
