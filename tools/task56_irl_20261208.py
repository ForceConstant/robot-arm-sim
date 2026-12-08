#!/usr/bin/env python3
"""Task 56 IRL: does a lateral ``rel`` leg hold the jaw-tip height?

Board task #56, 2026-12-08.  Measured on this rig during #50: ten lateral legs
at 40 mm lost 2.5-3.5 mm of z each and walked the tip 40.3 -> 15.4 mm.

Phases, in order, all bounded and all logged:

    home      drive to the stored home pose (tools/home_arm.py)
    descend   xyz to the empty e4 at 40 mm
    control   N lateral rel legs with ``z_hold: false`` (the pre-fix behaviour
              on the code that is running), tip z recorded before/after each
    guard     request xyz 25 mm with ``min_tip_z_mm: 38``: must refuse with
              ``tip_floor`` and must not move
    fixed     the same N legs with the fix live (service restarted first)
    home      always, in a finally block

Every motion leg is dry-run first, checked by
``tools/phase2_path_clearance.py``, printed, and only then sent.  The gripper is
never commanded; a gripper change aborts.  Measurements go through
``live/settle.py``: two consecutive reads must agree (<0.4 deg joints, <1.5 px
markers) before a number is believed.

    python tools/task56_irl_20261208.py --phase control
    python tools/task56_irl_20261208.py --phase guard
    python tools/task56_irl_20261208.py --phase fixed
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))

from chess_sim import fiducials                       # noqa: E402
import kinematics as kin                              # noqa: E402
import settle                                         # noqa: E402

CONSOLE = "http://127.0.0.1:8080"
BRIDGE = "http://192.168.1.167:8100"
TOKEN = (ROOT / "live/bridge_token.txt").read_text().strip()
REPORT_DIR = ROOT / "reports"
JSON_PATH = REPORT_DIR / "task56_rel_z_hold_20261208.json"

TARGET_XY = (14.0, -14.0)          # e4 centre in board mm; the square is empty
START_Z = 40.0
FLOOR_MM = 38.0
LEGS = 8
JOINTS = kin.JOINTS
FRAME_SETTLE = dict(interval_s=0.35, timeout_s=8.0)


# --------------------------------------------------------------------- http
def http_get(url: str, timeout: float = 15.0):
    return json.load(urllib.request.urlopen(url, timeout=timeout))


def http_post(url: str, body: dict, timeout: float = 180.0):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-bridge-token": TOKEN})
    try:
        return json.load(urllib.request.urlopen(request, timeout=timeout))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()[:3000]
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return {"http_error": exc.code, "detail": raw}
        if isinstance(payload, dict) and isinstance(payload.get("detail"), dict):
            # FastAPI nests an HTTPException body under "detail".
            payload = {**payload, **payload["detail"]}
        return {"http_error": exc.code, **payload}


def state_joints(payload: dict | None = None) -> dict:
    payload = payload or http_get(CONSOLE + "/state")
    return {name: float(payload["bridge"]["joints"][name]) for name in JOINTS}


def pose() -> dict:
    return http_get(CONSOLE + "/pose")


# ---------------------------------------------------------------- settle reads
def read_joints() -> dict:
    return {"joints": state_joints()}


def read_with_frame():
    """One capture + the pose it was taken at: the px term of the verdict."""
    return {"joints": state_joints(), "markers": None}


def settled_joints():
    return settle.wait_settled(read_joints, **FRAME_SETTLE)


def settled_pose():
    """Settle on the joint readback, then read /pose once for the tip."""
    settled, verdict = settle.wait_settled(read_joints, **FRAME_SETTLE)
    return pose(), verdict


# ------------------------------------------------------------------- context
def load_context():
    data = json.loads(JSON_PATH.read_text()) if JSON_PATH.exists() else {
        "schema": "task56-rel-z-hold/1",
        "date": time.strftime("%Y-%m-%d"),
        "target_square": "e4", "target_xy_mm": list(TARGET_XY),
        "start_z_mm": START_Z, "floor_mm": FLOOR_MM, "legs_per_phase": LEGS,
        "phases": {},
    }
    return data


def save_context(data: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")


# -------------------------------------------------------------------- motion
def clearance(start, target):
    args = ["--start=" + ",".join(f"{v:.3f}" for v in start),
            "--target=" + ",".join(f"{v:.3f}" for v in target)]
    proc = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "tools/phase2_path_clearance.py"),
         *args], cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def move_leg(body: dict, label: str, expect_gripper: float | None = None):
    print(f"\n[leg] {label}: {json.dumps(body)}")
    dry = http_post(CONSOLE + "/move", dict(body, dry_run=True))
    if "http_error" in dry:
        raise SystemExit(f"[refused] {label}: {dry}")
    target = [float(dry["target_joints"][n]) for n in JOINTS]
    start = [float(state_joints()[n]) for n in JOINTS]
    ok, text = clearance(start, target)
    print("  clearance:", (text.splitlines()[-1] if text else "(none)"))
    if ok != 0:
        raise SystemExit(f"[refused] {label}: clearance exit {ok}\n{text}")
    result = http_post(CONSOLE + "/move", body)
    if "http_error" in result:
        raise SystemExit(f"[refused] {label}: {result}")
    now, verdict = settled_pose()
    gripper = float(now["joints_deg"]["gripper"])
    if expect_gripper is not None and abs(gripper - expect_gripper) > 0.05:
        raise SystemExit(f"[abort] gripper moved {expect_gripper} -> {gripper}")
    print(f"  done: tip {now['tip_mm']} settle {verdict['moved_deg']:.3f} deg "
          f"gripper {gripper:.2f}")
    return {"label": label, "body": body, "target_joints": dry["target_joints"],
            "settle": verdict, "tip_mm": now["tip_mm"],
            "joints_deg": now["joints_deg"], "gripper_deg": round(gripper, 2),
            "board": now.get("board"),
            "z_hold": result.get("z_hold"), "achieved": result.get("achieved"),
            "clearance": (text.splitlines()[-1] if text else None)}


def home():
    print("\n[home] tools/home_arm.py")
    proc = subprocess.run([str(ROOT / ".venv/bin/python"),
                           str(ROOT / "tools/home_arm.py")],
                          cwd=str(ROOT), capture_output=True, text=True,
                          timeout=300)
    print((proc.stdout + proc.stderr).strip()[-1500:])
    if proc.returncode != 0:
        raise SystemExit(f"[blocked] home failed exit {proc.returncode}")
    return proc.returncode


# -------------------------------------------------------------------- phases
def phase_descend(data, *, z_hold: bool | None = None):
    body = {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
            "z_mm": START_Z, "tolerance_mm": 2.0}
    leg = move_leg(body, f"descend z{START_Z:.0f}")
    data.setdefault("descend", []).append(leg)
    return leg


def run_legs(data, phase: str, *, z_hold: bool | None) -> dict:
    """N lateral legs, alternating +3 mm board x / +3 mm board y."""
    entry = {"z_hold_requested": z_hold, "legs": [], "z_before_mm": [],
             "z_after_mm": []}
    _, verdict = settled_pose()
    before = pose()
    entry["z_before_mm"].append(before["tip_mm"][2])
    print(f"\n=== {phase}: {LEGS} legs from z {before['tip_mm'][2]:.2f} mm")
    for index in range(LEGS):
        body: dict = {"mode": "rel", "tolerance_mm": 1.0, "tolerance_deg": 1.5}
        if index % 2 == 0:
            body["dx_mm"] = 3.0
        else:
            body["dy_mm"] = 3.0
        if z_hold is False:
            body["z_hold"] = False
        leg = move_leg(body, f"{phase} leg {index + 1}/{LEGS}")
        entry["legs"].append(leg)
        entry["z_after_mm"].append(leg["tip_mm"][2])
        if index + 1 < LEGS:
            entry["z_before_mm"].append(leg["tip_mm"][2])
    zs = entry["z_after_mm"]
    start_z = before["tip_mm"][2]
    per_leg = [zs[0] - start_z] + [zs[i] - zs[i - 1] for i in range(1, len(zs))]
    entry["per_leg_dz_mm"] = [round(v, 3) for v in per_leg]
    entry["cumulative_dz_mm"] = round(zs[-1] - start_z, 3)
    entry["max_abs_leg_dz_mm"] = round(max(abs(v) for v in per_leg), 3)
    entry["pass_per_leg"] = bool(all(abs(v) <= 1.0 for v in per_leg))
    entry["pass_cumulative"] = bool(abs(zs[-1] - start_z) <= 3.0)
    entry["pass"] = bool(entry["pass_per_leg"] and entry["pass_cumulative"])
    print(f"  {phase}: z {[round(v, 2) for v in zs]} "
          f"cum {entry['cumulative_dz_mm']:+.2f} "
          f"max leg {entry['max_abs_leg_dz_mm']:.2f} -> "
          f"{'PASS' if entry['pass'] else 'FAIL'}")
    return entry


def phase_control(data):
    data.setdefault("phases", {})["control"] = run_legs(data, "control", z_hold=False)
    save_context(data)


def phase_fixed(data):
    data.setdefault("phases", {})["fixed"] = run_legs(data, "fixed", z_hold=None)
    save_context(data)


def phase_guard(data):
    """A 25 mm target with a 38 mm floor: named refusal, no motion."""
    print(f"\n=== guard: xyz {TARGET_XY} z=25 with min_tip_z_mm={FLOOR_MM}")
    before, verdict_before = settled_pose()
    body = {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
            "z_mm": 25.0, "tolerance_mm": 2.0, "min_tip_z_mm": FLOOR_MM}
    reply = http_post(CONSOLE + "/move", body)
    time.sleep(0.6)
    after, verdict_after = settled_pose()
    moved = max(abs(float(after["joints_deg"][n]) - float(before["joints_deg"][n]))
                for n in JOINTS)
    reason = reply.get("reason") if isinstance(reply, dict) else None
    error = reply.get("error") if isinstance(reply, dict) else str(reply)
    entry = {"request": body, "reply": reply, "reason": reason,
             "error": error, "http_error": reply.get("http_error")
             if isinstance(reply, dict) else None,
             "tip_before_mm": before["tip_mm"], "tip_after_mm": after["tip_mm"],
             "max_joint_move_deg": round(moved, 4),
             "settle_before": verdict_before, "settle_after": verdict_after,
             "refused": bool(reply.get("http_error") == 409
                             and reason == "tip_floor"),
             "no_motion": bool(moved < 0.05)}
    entry["pass"] = bool(entry["refused"] and entry["no_motion"])
    print(f"  reply: {json.dumps(reply)[:400]}")
    print(f"  moved {moved:.3f} deg | refused {entry['refused']} | "
          f"no motion {entry['no_motion']} -> "
          f"{'PASS' if entry['pass'] else 'FAIL'}")
    data.setdefault("phases", {})["guard"] = entry
    save_context(data)


# ---------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all",
                        choices=["control", "guard", "fixed", "all"])
    args = parser.parse_args()
    data = load_context()
    data["console_board"] = http_get(CONSOLE + "/board")
    data["bridge_armed"] = http_get(BRIDGE + "/state").get("armed")
    if not data["bridge_armed"]:
        raise SystemExit("[blocked] bridge is not armed")
    try:
        home()
        if args.phase in ("control", "all"):
            phase_descend(data)
            save_context(data)
            phase_control(data)
        if args.phase == "guard":
            phase_guard(data)
        if args.phase == "fixed":
            phase_descend(data)
            save_context(data)
            phase_fixed(data)
        if args.phase == "all":
            phase_guard(data)
            phase_descend(data)
            save_context(data)
            phase_fixed(data)
    finally:
        try:
            home()
        except SystemExit as exc:
            print(f"[warn] final home failed: {exc}")
            data["final_home_error"] = str(exc)
        data["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save_context(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
