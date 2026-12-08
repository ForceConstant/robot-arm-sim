#!/usr/bin/env python3
"""Task #54: measure the opt-in joint-boundary hardware-error profile.

Three bounded sim experiments, all on the reference scene (E4, board frame from
``live/board.json``):

1. **Same-pose repeatability** -- 5 repeats, reset to home each time, command the
   same pose; report tip peak-to-peak.  The ideal profile must be exactly 0.
2. **Stall** -- from an arm sitting exactly on a pose, command a 2/3/4 mm tip
   shift and measure how far the tip actually moves.  At the measured deadband
   it does not move.
3. **Gate demo** -- a small aim/convergence loop under ``measured-rig``:
   ``direct`` commands (stalls), ``constant-approach`` (always approach from one
   side) and ``per-joint-take-up`` (overshoot sized from the measured play, then
   the play-compensated target).  The last two are #44 fixes, not production
   controllers.

Nothing here is an IRL prediction.  Output is written to
``reports/task54_hw_profile_20261208.json``; the prose report is separate.

    MUJOCO_GL=egl .venv/bin/python tools/task54_servo_profile.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

# Pin the committed reference rig *before* chess_sim is imported: the gripper
# kind and camera source are decided once at import, and ``wrist_landscape``
# only exists on the custom CAD gripper.
_PROFILE = ROOT / "rig_profile" / "static.json"
if _PROFILE.exists():
    _prof = json.loads(_PROFILE.read_text())
    _tool, _cap = _prof.get("tool", {}), _prof.get("capture", {})
    os.environ.setdefault("ROBOT_GRIPPER", str(_tool.get("gripper")))
    if _tool.get("asset_pack"):
        os.environ.setdefault("ROBOT_GRIPPER_ASSETS",
                              str((ROOT / _tool["asset_pack"]).resolve()))
    if _cap.get("camera_source"):
        os.environ.setdefault("ROBOT_WRIST_CAMERA", str(_cap["camera_source"]))
os.environ.setdefault("MUJOCO_GL", "egl")

import review_film as rf                                   # noqa: E402
from chess_sim.servo_model import (                        # noqa: E402
    DEADBAND_DEG, DEG_PER_COUNT, JOINTS, ServoModel,
)

SQUARE = "e4"
HEIGHT_MM = 50.0
PROFILES = ("ideal", "measured-rig", "population-p95")
BASE_SEED = 20261208


# ------------------------------------------------------------------ helpers
def tip_mm(env) -> np.ndarray:
    import mujoco
    sid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "so101:gripperframe")
    return np.asarray(env.data.site_xpos[sid], dtype=float) * 1000.0


def set_deg(env, joints_deg) -> None:
    import mujoco
    env.data.qpos[env._joint_qpos] = np.radians(np.asarray(joints_deg, dtype=float))
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def home_deg(env) -> np.ndarray:
    return np.degrees(rf._home_pose_sim(env))


def target_world(env) -> np.ndarray:
    x, y = env.board.square_center(SQUARE)
    return np.array([x, y, env.board.top + HEIGHT_MM / 1000.0], dtype=float)


def solve_joints(env, target) -> np.ndarray:
    """IK from the current qpos to ``target``; returns six joint angles in deg."""
    sol = env.ik.solve(env.data, np.asarray(target, dtype=float))
    q = home_deg(env).copy()
    q[:5] = np.degrees(sol.q)
    return q


def board_receipt(env) -> dict:
    return {
        "square": SQUARE,
        "height_mm": HEIGHT_MM,
        "board_origin_mm": [round(float(v) * 1000.0, 3) for v in env.board.origin],
        "board_yaw_deg": round(math.degrees(env.board.yaw), 3),
        "board_top_mm": round(float(env.board.top) * 1000.0, 3),
        "frame": ("board frame: +x files, +y ranks, +z up; tip = "
                  "so101:gripperframe site; sim scene 'reference'; board pose from "
                  "live/board.json (session snapshot, not live GET /board; #55)"),
        "irl_prediction": False,
    }


def spread(points: np.ndarray) -> dict:
    """Peak-to-peak of a set of 3-D tip positions, plus per-axis ranges."""
    arr = np.asarray(points, dtype=float)
    if len(arr) < 2:
        return {"p2p_mm": 0.0, "range_mm": [0.0, 0.0, 0.0]}
    diffs = arr[:, None, :] - arr[None, :, :]
    p2p = float(np.max(np.linalg.norm(diffs, axis=2))) if len(arr) > 1 else 0.0
    ranges = np.ptp(arr, axis=0)      # points are already in mm
    return {"p2p_mm": round(p2p, 3),
            "range_mm": [round(float(v), 3) for v in ranges]}


# ------------------------------------------------------- 1. repeatability
def same_pose_repeats(env, profile: str, repeats: int = 5,
                      seed: int = BASE_SEED) -> dict:
    home = home_deg(env)
    target = target_world(env)
    tips, joint_rows = [], []
    for r in range(repeats):
        model = ServoModel(profile, seed=seed + r)
        model.reset(home)
        set_deg(env, home)
        command = solve_joints(env, target)
        achieved = model.apply(command)
        set_deg(env, achieved)
        tips.append(tip_mm(env))
        joint_rows.append([round(float(v), 4) for v in achieved])
    out = spread(np.asarray(tips))
    target_mm = target * 1000.0
    horizontal = [float(np.linalg.norm((p - target_mm)[:2])) for p in tips]
    out.update({"profile": profile, "repeats": repeats,
                "seed_base": seed,
                "tips_mm": [[round(float(v), 3) for v in p] for p in tips],
                "horizontal_error_mm": [round(v, 3) for v in horizontal],
                "horizontal_error_p2p_mm": round(max(horizontal) - min(horizontal), 3),
                "horizontal_error_median_mm": round(float(np.median(horizontal)), 3),
                "achieved_joints_deg": joint_rows,
                "receipt": model.profile_receipt if repeats else None})
    return out


def p2p_ensemble(env, profile: str, draws: int = 200, repeats: int = 5,
                 seed: int = BASE_SEED) -> dict:
    """Distribution of the 5-sample p-p statistic over independent seed bases."""
    values = []
    for k in range(draws):
        row = same_pose_repeats(env, profile, repeats=repeats,
                                seed=seed + 10_000 + k * repeats)
        values.append(row["p2p_mm"])
    arr = np.asarray(values)
    return {"draws": draws, "repeats_per_draw": repeats,
            "median_mm": round(float(np.median(arr)), 3),
            "p05_mm": round(float(np.percentile(arr, 5)), 3),
            "p25_mm": round(float(np.percentile(arr, 25)), 3),
            "p75_mm": round(float(np.percentile(arr, 75)), 3),
            "p95_mm": round(float(np.percentile(arr, 95)), 3),
            "min_mm": round(float(arr.min()), 3),
            "max_mm": round(float(arr.max()), 3)}


# ----------------------------------------------------------------- 2. stall
def stall_commands(env, profile: str, shifts_mm=(1.0, 2.0, 3.0, 4.0, 5.0),
                   seed: int = BASE_SEED) -> dict:
    home = home_deg(env)
    target = target_world(env)
    set_deg(env, home)
    base_command = solve_joints(env, target)
    rows = []
    for shift in shifts_mm:
        model = ServoModel(profile, seed=seed + int(shift * 10))
        model.reset(base_command)            # arm exactly on the pose
        set_deg(env, base_command)
        tip0 = tip_mm(env)
        target2 = target + np.array([shift / 1000.0, 0.0, 0.0])
        command2 = solve_joints(env, target2)
        achieved = model.apply(command2)
        set_deg(env, achieved)
        tip1 = tip_mm(env)
        moved = float(np.linalg.norm(tip1 - tip0))
        rows.append({
            "commanded_tip_shift_mm": shift,
            "achieved_tip_move_mm": round(moved, 3),
            "fraction_of_command": round(moved / shift, 3),
            "joint_deltas_deg": [round(float(v), 4) for v in (command2 - base_command)],
        })
    return {"profile": profile, "deadband_deg": round(DEADBAND_DEG, 6),
            "deadband_counts": round(DEADBAND_DEG / DEG_PER_COUNT, 3),
            "rows": rows}


# ------------------------------------------------------------ 3. gate demo
def _take_up_command(model: ServoModel, command: np.ndarray) -> np.ndarray:
    """Overshoot by the joint's play width, then command the compensated target."""
    achieved = model.achieved_deg
    travel = command - achieved
    final = command.copy()
    overshoot = command.copy()
    for i, joint in enumerate(JOINTS):
        if joint == "gripper":
            continue
        up, down = model.play_offsets[joint]
        width = abs(up - down)
        direction = 1.0 if travel[i] >= 0.0 else -1.0
        margin = width + model.band_deg + 0.05
        overshoot[i] = command[i] + direction * margin
        # After overshooting in `direction`, the final leg runs the other way.
        final_direction = -direction
        landing = up if final_direction > 0 else down
        final[i] = command[i] - landing
    return overshoot, final


def _constant_approach_command(model: ServoModel,
                               command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Always approach from below (final leg upward), with that side's compensation.

    One fixed direction and one global overshoot, no per-joint sizing: the
    simpler #44 variant.  The final command subtracts the measured up-side
    landing offset so the known side's bias does not remain.
    """
    margin = 4.0
    overshoot = command.copy()
    final = command.copy()
    for i, joint in enumerate(JOINTS):
        if joint == "gripper":
            continue
        up, _down = model.play_offsets[joint]
        overshoot[i] = command[i] - margin      # go below the target
        final[i] = command[i] - up              # final leg up, lands on target
    return overshoot, final


def aim_loop(env, profile: str, strategy: str, repeats: int = 5,
             iterations: int = 8, seed: int = BASE_SEED,
             initial_offset_mm=(2.0, 0.0, 0.0)) -> dict:
    home = home_deg(env)
    target = target_world(env)
    start_target = target + np.asarray(initial_offset_mm, dtype=float) / 1000.0
    finals, traces = [], []
    for r in range(repeats):
        model = ServoModel(profile, seed=seed + 500 + r)
        # The arm starts where a previous coarse move left it: a few mm off the
        # target.  The loop then commands the target.
        set_deg(env, home)
        start_command = solve_joints(env, start_target)
        model.reset(start_command)
        set_deg(env, start_command)
        trace = []
        for _ in range(iterations):
            command = solve_joints(env, target)
            if strategy == "direct":
                achieved = model.apply(command)
            elif strategy == "constant-approach":
                overshoot, final = _constant_approach_command(model, command)
                model.apply(overshoot)
                achieved = model.apply(final)
            elif strategy == "per-joint-take-up":
                overshoot, final = _take_up_command(model, command)
                model.apply(overshoot)
                achieved = model.apply(final)
            else:
                raise ValueError(strategy)
            set_deg(env, achieved)
            err = float(np.linalg.norm(tip_mm(env) - target * 1000.0))
            trace.append({"iter": len(trace), "tip_error_mm": round(err, 3),
                          "achieved_joints_deg": [round(float(v), 4) for v in achieved]})
        finals.append(trace[-1]["tip_error_mm"])
        traces.append(trace)
    return {
        "profile": profile, "strategy": strategy, "repeats": repeats,
        "iterations": iterations, "seed_base": seed + 500,
        "initial_offset_mm": list(initial_offset_mm),
        "final_error_mm": finals,
        "final_error_median_mm": round(float(np.median(finals)), 3),
        "final_error_p2p_mm": round(float(max(finals) - min(finals)), 3),
        "final_error_max_mm": round(float(max(finals)), 3),
        "traces": traces,
    }


# -------------------------------------------------------------------- main
def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/task54_hw_profile_20261208.json")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args(argv)

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    renderer = rf.ReviewRenderer()
    env = renderer.scene("reference")
    receipt = board_receipt(env)

    # An ideal model attached to the renderer is the inertness claim in one line.
    renderer.set_servo_model(None)
    baseline = renderer.pose(SQUARE, HEIGHT_MM)
    renderer.set_servo_model(ServoModel("ideal", seed=BASE_SEED))
    ideal_pose = renderer.pose(SQUARE, HEIGHT_MM)
    renderer.set_servo_model(None)
    inertness = {
        "no_model_qpos": baseline["qpos"],
        "ideal_model_qpos": ideal_pose["qpos"],
        "qpos_identical": baseline["qpos"] == ideal_pose["qpos"],
        "tip_identical": baseline["tip_world_mm"] == ideal_pose["tip_world_mm"],
    }

    repeats = {}
    for profile in PROFILES:
        repeats[profile] = same_pose_repeats(env, profile, args.repeats)

    stalls = {profile: stall_commands(env, profile) for profile in PROFILES}
    ensemble = {profile: p2p_ensemble(env, profile)
                for profile in ("measured-rig", "population-p95")}

    gate = {}
    for profile in ("measured-rig",):
        for strategy in ("direct", "constant-approach", "per-joint-take-up"):
            gate[f"{profile}/{strategy}"] = aim_loop(env, profile, strategy)

    document = {
        "schema": "task54-servo-profile/1",
        "created": started,
        "host": "cachyos (BC-250)",
        "repo_head_at_run": _git_head(),
        "receipt": receipt,
        "deadband_deg": round(DEADBAND_DEG, 6),
        "deg_per_count": DEG_PER_COUNT,
        "profiles": {p: ServoModel(p).profile_receipt for p in PROFILES},
        "ideal_inertness": inertness,
        "same_pose_repeats": repeats,
        "same_pose_p2p_ensemble": ensemble,
        "stall": stalls,
        "gate_demo": gate,
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n")

    print(json.dumps({
        "inertness_qpos_identical": inertness["qpos_identical"],
        "repeat_p2p_mm": {p: repeats[p]["p2p_mm"] for p in PROFILES},
        "repeat_horiz_p2p_mm": {p: repeats[p]["horizontal_error_p2p_mm"] for p in PROFILES},
        "p2p_ensemble": {p: {k: ensemble[p][k] for k in ("median_mm", "p05_mm", "p95_mm")}
                         for p in ensemble},
        "stall_2mm": {p: stalls[p]["rows"][1]["achieved_tip_move_mm"] for p in PROFILES},
        "gate_final_median_mm": {k: v["final_error_median_mm"] for k, v in gate.items()},
        "out": str(out),
    }, indent=2))
    return 0


def _git_head() -> str:
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=False).stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
