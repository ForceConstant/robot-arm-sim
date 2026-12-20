#!/usr/bin/env python3
"""Grasp attempt on e5 with the stable aim servo, recorded from /stream.

Approach as in the tested tool (z80, then descents with aim->cmd rel servo and
fresh-agreeing reads), slowly closes the open jaws at z15, lifts to z60 while
recording, then stops the recording and homes.  Brian asked for this attempt
and its video (2026-12-19).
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
OUT = ROOT / "reports/task61_grasp_e5_close0f_20261219"
TARGET = A.TARGET
JAW_OPEN, JAW_CLOSE, Z_GRASP = 100.0, 0.0, 15.0
APPROACH_JOINTS = {"shoulder_pan": -9.32, "shoulder_lift": -16.04,
                   "elbow_flex": 19.21, "wrist_flex": 93.85,
                   "wrist_roll": 0.18, "gripper": 100.0}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = g.bridge()
    print("START", b.get("mode"), b.get("fault"), b.get("joints"), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        print("ABORT bridge not ready")
        return 1
    log = {"target_mm": [float(v) for v in TARGET], "z_grasp": Z_GRASP,
           "jaw_open": JAW_OPEN, "jaw_close": JAW_CLOSE, "events": []}

    def save():
        (OUT / "grasp_log.json").write_text(json.dumps(log, indent=2) + "\n")

    print("POST /aim", TARGET, flush=True)
    g.post("/aim", {"x_mm": float(TARGET[0]), "y_mm": float(TARGET[1]),
                    "z_mm": Z_GRASP, "label": "pawn@e5"})
    g.jaw(JAW_OPEN, "open jaws")
    rec = g.Recorder(OUT)
    rec.start()
    time.sleep(0.8)
    try:
        print("\n[leg] approach e5 z80", flush=True)
        # Drive to the joint posture that the stable-approach run used at z80
        # (tip 13.1,14.0,79.3; wrist_flex 93.85).  Seeding an xyz solve from
        # the home posture alternates between a local-minimum refusal (off
        # 3.4 mm) and a different tool pitch branch (aim 25 mm off in y).
        print("\n[leg] approach pose (joints, z80 posture)", flush=True)
        g.move_leg({"mode": "joint", "joints": APPROACH_JOINTS},
                   "approach pose z80", min_path_z=75.0)
        # The joint stream also stops inside the servo deadband (measured 1.05
        # deg of shoulder_lift left -> tip 7 mm off, 2026-12-19).  Trim each
        # joint by over-asking the residual (bounded lead) until within 0.2 deg.
        for attempt in range(5):
            cur = g.pose()["joints_deg"]
            err = max(abs(float(cur[k]) - float(APPROACH_JOINTS[k]))
                      for k in APPROACH_JOINTS)
            print(f"  approach trim {attempt}: max_err {err:.3f} deg tip",
                  g.pose()["tip_mm"], flush=True)
            if err <= 0.20:
                break
            tgt = {}
            for k, w in APPROACH_JOINTS.items():
                lead = max(-1.5, min(1.5, float(w) - float(cur[k])))
                tgt[k] = round(float(w) + lead, 3)
            tgt["gripper"] = 100.0
            g.move_leg({"mode": "joint", "joints": tgt},
                       f"approach trim {attempt}", min_path_z=75.0)
        p0 = g.pose()
        print("approach tip", p0["tip_mm"], "joints", p0["joints_deg"], flush=True)
        for z, floor in ((60.0, 35.0), (40.0, 28.0), (25.0, 18.0),
                         (Z_GRASP, 10.0)):
            tip = g.pose()["tip_mm"]
            hx, hy = round(float(tip[0]), 2), round(float(tip[1]), 2)
            print(f"\n[leg] descend z{z:g} holding ({hx},{hy})", flush=True)
            g.move_leg({"mode": "xyz", "x_mm": hx, "y_mm": hy, "z_mm": z,
                        "tolerance_mm": 3.0,
                        "min_tip_z_mm": max(10.0, floor)},
                       f"descend z{z:g}", min_path_z=floor - 3.0)
            print(f"[servo] aim -> cmd at z{z:g}", flush=True)
            ok, rows = A.servo_aim(z, floor)
            log.setdefault("servo", []).append(
                {"z": z, "converged": ok, "rows": rows})
            save()
            print(f"[servo] z{z:g} converged={ok}", flush=True)
            if not ok:
                raise RuntimeError(f"aim servo did not converge at z{z:g}")
        ap, info = A.stable_aim()
        if ap is None:
            raise RuntimeError(f"no stable aim before grasp: {info}")
        ab = ap["aim_board_mm"]
        err = float(np.hypot(float(ab[0]) - TARGET[0],
                             float(ab[1]) - TARGET[1]))
        log["at_grasp"] = {"tip": g.pose()["tip_mm"],
                           "joints": g.pose()["joints_deg"],
                           "aim_board_mm": ab, "aim_err_mm": round(err, 2),
                           "read": info}
        print("AT GRASP", log["at_grasp"], flush=True)
        save()
        if err > 3.0:
            raise RuntimeError(f"aim off target {err:.2f} mm before close")

        print("\nSLOW CLOSE", flush=True)
        # 13 deg was not closed: the joint loop's 3.5 deg settle band let the
        # gripper stop at 13.29 deg, still ~13 deg of deadband short.  Command
        # 0 so the stream keeps pushing across the band (limit is 0..100).
        for jv in np.linspace(JAW_OPEN, JAW_CLOSE, 13):
            g.jaw(float(jv), f"close {jv:.1f}", check=False)
        time.sleep(0.8)
        ja = float(g.bridge()["joints"]["gripper"])
        log["jaw_after_close"] = ja
        log["event"] = "close"
        print("jaw after close", round(ja, 2), flush=True)
        save()

        tip = g.pose()["tip_mm"]
        hx, hy = round(float(tip[0]), 2), round(float(tip[1]), 2)
        for z in (30.0, 45.0, 60.0):
            print(f"\n[leg] lift z{z:g} holding ({hx},{hy})", flush=True)
            g.move_leg({"mode": "xyz", "x_mm": hx, "y_mm": hy, "z_mm": z,
                        "tolerance_mm": 3.0, "min_tip_z_mm": 10.0},
                       f"lift z{z:g}", min_path_z=10.0)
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
        info = rec.stop_rec(mp4)
        log["recording"] = info
        print("RECORDING", info, flush=True)
        save()
        log["final_before_home"] = {
            "tip": g.pose().get("tip_mm"),
            "joints": g.pose().get("joints_deg"),
            "mode": g.bridge().get("mode"),
            "fault": g.bridge().get("fault")}
        save()
        try:
            p = subprocess.run([str(ROOT / ".venv/bin/python"),
                                str(ROOT / "tools/home_arm.py"),
                                "--reason", "task61 grasp e5 servo attempt"],
                               cwd=str(ROOT), capture_output=True, text=True,
                               timeout=180)
            print((p.stdout + p.stderr).strip()[-300:], flush=True)
        except Exception as exc:
            print("home failed", exc, flush=True)
        log["final"] = {"tip": g.pose().get("tip_mm"),
                        "jaw": g.bridge().get("joints", {}).get("gripper"),
                        "mode": g.bridge().get("mode"),
                        "fault": g.bridge().get("fault")}
        save()
    return 0 if not log.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
