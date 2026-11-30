#!/usr/bin/env python3
"""Task 27 matrix: commanded vs achieved rel dz legs through the real app path.

SIM ONLY (MuJoCo on the BC-250).  The *unmodified* move path
(``Live._move_locked`` -> ``_execute_target`` -> ``_stream_with_take_up``) runs
against a bridge that advances the physics scene's position actuators, so the
tip's achieved dz is measured, not assumed.  Every leg is run twice:

* ``legacy`` - today's request, no new keys (acceptance = the leg returned).
* ``new``    - ``tolerance_mm=1.0`` and ``min_dz_frac=0.75`` (the refusal).

Two servo profiles:

* ``physics``            - the scene's own position actuators (kp 998, gravity
                           present, 33 ms simulated per command).
* ``physics_deadband25`` - the same, plus the rig's measured directional
                           deadband (2.5 deg: a command less than that ahead of
                           the measured pose is ignored outright - see
                           ``_stream_to``'s docstring).

Each trial re-settles the arm at its start pose by *holding* it there under
gravity for 1.2 s of simulated time, then measures the tip before and after.
Numbers are appended to the receipt after every trial.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("ROBOT_GRIPPER", "cad_parallel")
os.environ.setdefault("ROBOT_GRIPPER_ASSETS",
                      str(ROOT / ".private" / "gripper-assets-5y"))
os.environ.setdefault("ROBOT_PIECE_SET", "printed")
os.environ.setdefault("ROBOT_PIECE_ASSETS",
                      str(ROOT / ".private" / "piece-assets-v9-brian-parallel-knight"))
os.environ.setdefault("LIVE_CONFIG", str(ROOT / "live" / "live_config.json"))

import numpy as np                      # noqa: E402
import mujoco                           # noqa: E402
from chess_sim.env import ChessSimEnv   # noqa: E402
from chess_sim.product import layout_env_config  # noqa: E402

import app as liveapp                   # noqa: E402
from bridge_client import BridgeError   # noqa: E402

NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex",
         "wrist_flex", "wrist_roll", "gripper")

PROFILES = {
    "physics": {"deadband_deg": 0.0},
    "physics_deadband25": {"deadband_deg": 2.5},
}
RULES = {
    "legacy": {},
    "new": {"tolerance_mm": 1.0, "min_dz_frac": 0.75},
}
SETTLE_PERIODS = 36          # 36 * 33 ms = 1.2 s of simulated holding


class PhysicsBridge:
    """``HttpBridge`` surface over the scene's position actuators."""

    def __init__(self, env, *, deadband_deg=0.0):
        self.env = env
        self.deadband = float(deadband_deg)
        self.mode = "REMOTE"
        self.armed = True
        self.commands = 0
        self.servo_steps = 0

    def measured_deg(self):
        q = self.env.data.qpos[self.env._joint_qpos]
        return [float(np.degrees(v)) for v in q]

    def state(self):
        return {"mode": self.mode, "armed": self.armed,
                "joints": {n: v for n, v in zip(NAMES, self.measured_deg())},
                "limits": {}}

    def command(self, joints, seq=None, ttl_ms=200, speed_scale=0.3):
        goal = [float(v) for v in joints]
        here = self.measured_deg()
        if max(abs(g - h) for g, h in zip(goal, here)) >= self.deadband:
            self.env.apply_action(np.radians(np.asarray(goal)))
            self.servo_steps += 1
        self.commands += 1
        return {"ok": True}

    def hold(self, joints_deg, periods=SETTLE_PERIODS):
        """Hold a pose under gravity until it stops drifting."""
        target = np.radians(np.asarray(joints_deg, float))
        for _ in range(periods):
            self.env.apply_action(target)
        return self.measured_deg()


def git_head() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=False).stdout.strip()


def build_poses(live, home_joints):
    poses = {"home": [float(home_joints[n]) for n in NAMES]}
    # A pose over the board centre, solved from home (not a camera view).
    for x, y, z in ((0.0, 0.0, 85.0), (20.0, -20.0, 95.0)):
        try:
            solved, _goal = live.solver.solve_tip(
                live.kinematics.board_point(x, y, z), poses["home"],
                live.jaw_frame())
            if solved["position_error_mm"] <= 3.0:
                poses[f"centre_{int(x)}_{int(y)}"] = [
                    float(solved["joints_deg"][n]) for n in NAMES]
                break
        except Exception:                   # noqa: BLE001
            continue
    for x, y, z in ((115.0, 115.0, 60.0), (105.0, 105.0, 70.0), (90.0, 90.0, 70.0)):
        try:
            point = live.kinematics.board_point(x, y, z)
            solved, _goal = live.solver.solve_tip(point, poses["home"],
                                                  live.jaw_frame())
            if solved["position_error_mm"] <= 3.0:
                poses[f"corner_{int(x)}"] = [float(solved["joints_deg"][n])
                                             for n in NAMES]
                break
        except Exception:                   # noqa: BLE001
            continue
    return poses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/task27_lift_grading_20261130.json")
    ap.add_argument("--dz", default="2,3,5,8,12")
    ap.add_argument("--poses", default="all")
    ap.add_argument("--profiles", default="physics,physics_deadband25")
    ap.add_argument("--rules", default="legacy,new")
    args = ap.parse_args()

    dz_values = [float(v) for v in args.dz.split(",") if v.strip()]
    profile_names = [p for p in args.profiles.split(",") if p.strip()]
    rule_names = [r for r in args.rules.split(",") if r.strip()]

    env = ChessSimEnv(layout_env_config("printed", cameras=()))
    env.reset("8/8/8/8/8/8/8/8")
    live = liveapp.Live()
    poses = build_poses(live, live.config["home_joints"])
    if args.poses != "all":
        wanted = [p for p in args.poses.split(",") if p.strip()]
        poses = {k: poses[k] for k in wanted}

    bridges = {name: PhysicsBridge(env, **PROFILES[name]) for name in profile_names}
    out_path = ROOT / args.out
    receipt = {
        "task": 27,
        "title": "rel dz legs: commanded vs achieved, legacy vs graded rule",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "head": git_head(),
        "sim": ("MuJoCo printed scene; scene position actuators advance the "
                "physics per command; Live move path in-process"),
        "command": "rel dz_mm (board-frame +z); achieved = FK tip after - before",
        "settle_periods": SETTLE_PERIODS,
        "rules": RULES,
        "profiles": PROFILES,
        "poses": {},
        "trials": [],
    }

    for name, pose in poses.items():
        bridge = bridges[profile_names[0]]
        live.bridge = bridge
        held = bridge.hold(pose)
        receipt["poses"][name] = {
            "goal_joints_deg": [round(v, 2) for v in pose],
            "held_joints_deg": [round(v, 2) for v in held],
            "tip_mm": live.tip_pose_mm()}

    def flush():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=1))

    flush()
    count = 0
    for profile in profile_names:
        bridge = bridges[profile]
        live.bridge = bridge
        for pose_name, pose in poses.items():
            for dz in dz_values:
                for rule in rule_names:
                    bridge.deadband = PROFILES[profile]["deadband_deg"]
                    bridge.hold(pose)
                    before = live.tip_pose_mm()
                    body = {"mode": "rel", "dz_mm": dz, **RULES[rule]}
                    started = time.time()
                    result, error, kind, exc_obj = None, None, None, None
                    try:
                        result = live.move(body)
                    except BridgeError as exc:
                        error, kind, exc_obj = str(exc), type(exc).__name__, exc
                    except Exception as exc:      # noqa: BLE001
                        error, kind, exc_obj = (f"{type(exc).__name__}: {exc}",
                                                type(exc).__name__, exc)
                    after = live.tip_pose_mm()
                    achieved_dz = round(float(after[2]) - float(before[2]), 2)
                    report = (result or {}).get("achieved") or getattr(
                        exc_obj, "report", None)
                    trial = {
                        "trial": count, "profile": profile, "pose": pose_name,
                        "dz_mm": dz, "rule": rule,
                        "before_mm": before, "after_mm": after,
                        "achieved_dz_mm": achieved_dz,
                        "frac_dz": round(achieved_dz / dz, 3) if dz else None,
                        "status": "ok" if error is None else "refused",
                        "error_kind": kind, "error": error,
                        "elapsed_s": round(time.time() - started, 1),
                        "report": report,
                    }
                    if result is not None:
                        trial["solve_error_mm"] = round(float(
                            result["requested"]["position_error_mm"]), 2)
                        trial["take_up_applied"] = bool(
                            result.get("take_up", {}).get("applied"))
                        trial["commands"] = result.get("commands")
                    receipt["trials"].append(trial)
                    count += 1
                    print(json.dumps({k: trial[k] for k in (
                        "trial", "profile", "pose", "dz_mm", "rule",
                        "achieved_dz_mm", "frac_dz", "status", "error_kind",
                        "elapsed_s")}), flush=True)
                    flush()
    print(f"wrote {out_path} ({count} trials)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
