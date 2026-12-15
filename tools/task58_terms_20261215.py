#!/usr/bin/env python3
"""Task 58 step 1/2 - separate the low-standoff terms at 80/60/40/30 mm.

Runs on the BC-250.  Homes the arm first, descends over e4 (piece present,
80/60/40) and e5 (empty, 80/60/40/30), captures a frame at each settled pose
and records, per pose:
  * marker solve truth and board frame,
  * app GET /board + FK prior projection,
  * marker-lifted board frame vs the home board frame,
  * FK camera pose vs marker-derived camera pose (base, camera and tool frames),
  * joint tracking error (target vs measured) propagated through FK,
  * same-frame aim vs tip geometry, and the live /aim-point readout.

Every motion leg is dry-run, clearance-checked and printed by t50.move_leg.
No gripper command.  Reports go to reports/task58_terms_20261215.json.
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

OUT_JSON = ROOT / "reports/task58_terms_20261215.json"
FRAMES = ROOT / "reports/task58_terms_20261215_frames"
CONSOLE = "http://127.0.0.1:8081"

_spec = importlib.util.spec_from_file_location(
    "t50", ROOT / "tools/task50_irl_20261208.py")
t50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t50)
t50.CONSOLE = CONSOLE                      # moved off Steam's 8080
t50.BRIDGE = "http://192.168.1.167:8100"

BOARD = t50.BOARD
fiducials = t50.fiducials
JOINTS = t50.JOINTS
aimmod = t50.aimmod
D = aimmod.GL_TO_CV
D4 = np.eye(4)
D4[:3, :3] = D


def rv(x, nd=3):
    return [round(float(v), nd) for v in np.asarray(x, float).ravel()]


def yaw_deg(T):
    return float(np.degrees(np.arctan2(float(T[1, 0]), float(T[0, 0]))))


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def mount_gl():
    mount = aimmod.CameraMount.from_calibration(t50.CAL)
    M = np.eye(4)
    M[:3, :3] = mount.rotation_gl
    M[:3, 3] = mount.position
    return mount, M


MOUNT, MOUNT_GL = mount_gl()


def board_gl_from_solution(solved):
    """T_cam_board in GL camera axes from a Board.solve() result."""
    cv = aimmod.cam_board_from_result(solved)
    return D4 @ cv


def square_from_grid(grid, square):
    col = ord(square[0].lower()) - ord("a")
    rank = int(square[1]) - 1
    quad = t50.square_quad(grid, col, rank)
    return quad, col, rank


def measure_frame(image, payload, leg, square, z_cmd, board_ref=None):
    joints = t50.state_joints(payload)
    board_live = t50.live_board()
    kj = t50.kinematics(board_live)
    cam_fk = kj.camera_pose(joints)
    tool_fk = kj.fk(joints)
    dets = fiducials.detect_markers(image)
    ids = sorted(int(d.marker_id) for d in dets)
    solved, _ = BOARD.solve(image)
    row = {
        "square": square, "commanded_z_mm": z_cmd, "ids": ids,
        "markers": len(ids), "marker19_present": 19 in ids,
        "joints_meas": {n: round(float(joints[i]), 3)
                        for i, n in enumerate(JOINTS)},
        "board_get": {k: round(float(v), 4) for k, v in board_live.items()},
        "joints_target": leg.get("target_joints"),
        "tip_app": leg.get("tip_mm"),
        "camera_height_app": leg.get("camera_height_mm"),
    }
    if leg.get("target_joints"):
        delta = []
        for n in JOINTS:
            if n in leg["target_joints"] and n in row["joints_meas"]:
                delta.append(row["joints_meas"][n] - float(leg["target_joints"][n]))
        row["joint_delta_meas_minus_target_deg"] = rv(delta, 3)
        try:
            tgt = []
            for i, n in enumerate(JOINTS):
                tgt.append(float(leg["target_joints"].get(n, joints[i])))
            cam_tgt = kj.camera_pose(tgt)
            tool_tgt = kj.fk(tgt)
            row["fk_cam_shift_from_joint_err_mm"] = rv(
                (cam_tgt[:3, 3] - cam_fk[:3, 3]) * 1000.0, 3)
            row["fk_tool_origin_shift_from_joint_err_mm"] = rv(
                (tool_tgt[:3, 3] - tool_fk[:3, 3]) * 1000.0, 3)
            row["fk_cam_rot_from_joint_err_deg"] = round(
                rot_deg(cam_tgt[:3, :3] @ cam_fk[:3, :3].T), 3)
        except Exception as exc:                       # noqa: BLE001
            row["joint_err_propagation_error"] = f"{type(exc).__name__}: {exc}"
    if solved is None:
        row["reason"] = f"{len(ids)} markers, no marker solve"
        return row, image
    grid = BOARD.grid(solved)
    truth_uv = None
    truth_board_mm = None
    for c in grid["centres"]:
        if c["name"] == square:
            truth_uv = np.asarray(c["uv"], float)
            break
    if truth_uv is None:
        row["reason"] = f"square {square} not in grid"
        return row, image
    truth_board_mm = BOARD.unproject(solved, truth_uv, 0.0)
    quad_truth, _, _ = square_from_grid(grid, square)
    row["solve"] = {
        "rms_px": round(float(solved["rms_px"]), 3),
        "max_px": round(float(solved["max_px"]), 3),
        "n_corners": int(solved["n_corners"]),
        "camera_in_board_mm": rv(solved["camera_in_board_mm"], 2),
        "range_mm": round(float(solved["range_mm"]), 2),
    }
    row["truth_centre_px"] = rv(truth_uv, 2)
    row["truth_board_mm"] = rv(truth_board_mm, 3)

    # 1. app GET /board + FK camera projection prior
    sol_app = t50.solution_from(kj.board, cam_fk)
    grid_app = BOARD.grid(sol_app)
    quad_app, _, _ = square_from_grid(grid_app, square)
    prior_centre = quad_app.mean(axis=0)
    row["app_prior_centre_px"] = rv(prior_centre, 2)
    row["app_prior_offset_px"] = rv(prior_centre - truth_uv, 2)
    row["app_prior_offset_norm_px"] = round(float(np.linalg.norm(prior_centre - truth_uv)), 2)
    row["app_prior_corners_px"] = [[round(float(x), 2), round(float(y), 2)]
                                   for x, y in quad_app]

    # 2. marker-lifted board frame in base vs reference (home) board frame
    T_cam_board_gl = board_gl_from_solution(solved)
    T_base_board_lift = cam_fk @ T_cam_board_gl
    prefix = "home_ref" if board_ref is None else "board_ref"
    row["marker_lifted_board_origin_mm"] = rv(T_base_board_lift[:3, 3] * 1000.0, 2)
    row["marker_lifted_board_yaw_deg"] = round(yaw_deg(T_base_board_lift), 3)
    row["fk_cam_pos_mm"] = rv(cam_fk[:3, 3] * 1000.0, 2)
    row["fk_tool_pos_mm"] = rv(tool_fk[:3, 3] * 1000.0, 2)
    if board_ref is not None:
        row["lift_minus_ref_origin_mm"] = rv(
            (T_base_board_lift[:3, 3] - board_ref[:3, 3]) * 1000.0, 2)
        row["lift_minus_ref_yaw_deg"] = round(
            (yaw_deg(T_base_board_lift) - yaw_deg(board_ref) + 180) % 360 - 180, 3)
        # camera truth using the fixed reference board frame
        T_base_cam_marker = board_ref @ np.linalg.inv(T_cam_board_gl)
        row["marker_cam_pos_mm"] = rv(T_base_cam_marker[:3, 3] * 1000.0, 2)
        row["fk_cam_minus_marker_cam_mm"] = rv(
            (cam_fk[:3, 3] - T_base_cam_marker[:3, 3]) * 1000.0, 2)
        row["fk_cam_minus_marker_cam_norm_mm"] = round(float(np.linalg.norm(
            cam_fk[:3, 3] - T_base_cam_marker[:3, 3])) * 1000.0, 2)
        E_cam = np.linalg.inv(cam_fk) @ T_base_cam_marker
        row["cam_frame_error_mm"] = rv(E_cam[:3, 3] * 1000.0, 2)
        row["cam_frame_error_rot_deg"] = round(rot_deg(E_cam[:3, :3]), 3)
        T_tool_cam_true_eff = np.linalg.inv(tool_fk) @ T_base_cam_marker
        E_mount = np.linalg.inv(MOUNT_GL) @ T_tool_cam_true_eff
        row["tool_frame_error_mm"] = rv(E_mount[:3, 3] * 1000.0, 2)
        row["tool_frame_error_rot_deg"] = round(rot_deg(E_mount[:3, :3]), 3)
    # 3. camera-derived tip and aim-vs-tip
    try:
        off = float(t50.http_get(CONSOLE + "/state")["tool_tip"]
                    ["gripper_origin_to_tip_m"])
        cam_board_cv = aimmod.cam_board_from_result(solved)
        mount_block = np.array([
            [*(MOUNT.rotation_gl @ aimmod.GL_TO_CV)[0], MOUNT.position[0]],
            [*(MOUNT.rotation_gl @ aimmod.GL_TO_CV)[1], MOUNT.position[1]],
            [*(MOUNT.rotation_gl @ aimmod.GL_TO_CV)[2], MOUNT.position[2]],
            [0, 0, 0, 1]], float)
        T_board_tool = np.linalg.inv(cam_board_cv) @ np.linalg.inv(mount_block)
        tip = (T_board_tool @ np.array([0, 0, -off, 1.0]))[:3] * 1000.0
        foot_px = BOARD.project(solved, tip[:2], 0.0)
        row["tip_camera_mm"] = rv(tip, 2)
        row["tip_foot_px"] = rv(foot_px, 2)
        row["tip_err_true_mm"] = round(float(np.linalg.norm(tip[:2] - truth_board_mm)), 3)
    except Exception as exc:                           # noqa: BLE001
        row["tip_error"] = f"{type(exc).__name__}: {exc}"
    try:
        a = t50.same_frame_aim(image, joints, board_live)
        row["same_frame_aim"] = {k: v for k, v in a.items()
                                 if k in ("ok", "reason", "aim_pixel", "aim_board_mm",
                                          "square_pixel", "square_board_mm", "rms_px",
                                          "ids", "markers")}
        if a.get("aim_pixel") and a.get("square_pixel"):
            row["aim_minus_square_px"] = rv(
                np.asarray(a["aim_pixel"], float) - np.asarray(a["square_pixel"], float), 2)
        if a.get("aim_board_mm") and a.get("square_board_mm"):
            row["aim_minus_square_board_mm"] = rv(
                np.asarray(a["aim_board_mm"], float) - np.asarray(a["square_board_mm"], float), 3)
    except Exception as exc:                           # noqa: BLE001
        row["same_frame_aim_error"] = f"{type(exc).__name__}: {exc}"
    try:
        ap = t50.http_get(CONSOLE + "/aim-point")
        row["app_aim_point"] = {k: ap.get(k) for k in
                                ("ok", "reason", "aim_pixel", "aim_board_mm",
                                 "frame_source", "frame_age_s", "square", "offset_px")}
        if ap.get("aim_board_mm") is not None:
            row["app_aim_err_mm"] = round(float(np.linalg.norm(
                np.asarray(ap["aim_board_mm"][:2], float) - truth_board_mm)), 3)
    except Exception as exc:                           # noqa: BLE001
        row["app_aim_error"] = f"{type(exc).__name__}: {exc}"
    return row, image


def save_frame(image, name):
    FRAMES.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if ok:
        (FRAMES / f"{name}.png").write_bytes(buf.tobytes())


def main():
    out = {"schema": "task58-terms/1", "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "console": CONSOLE, "poses": []}
    # home before every task
    print("[home] tools/home_arm.py")
    proc = subprocess.run([str(ROOT / ".venv/bin/python"),
                           str(ROOT / "tools/home_arm.py")],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print(proc.stdout + proc.stderr)
    out["home"] = {"exit": proc.returncode,
                   "output": (proc.stdout + proc.stderr).strip()[-2000:]}
    if proc.returncode != 0:
        out["aborted"] = "home failed"
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        return 1

    # reference board frame at home (the app GET /board frame, which matches markers)
    image_h, payload_h = t50.capture()
    board_ref_mm = t50.live_board()
    kj_ref = t50.kinematics(board_ref_mm)
    board_ref = np.asarray(kj_ref.board, float)
    out["board_ref_at_home"] = {k: round(float(v), 4) for k, v in board_ref_mm.items()}
    out["board_ref_matrix"] = [[round(float(x), 6) for x in r] for r in board_ref]
    hrow, _ = measure_frame(image_h, payload_h, {"target_joints": None}, "e4", None, None)
    hrow["note"] = "home frame against itself (no reference delta)"
    out["home_frame"] = hrow
    save_frame(image_h, "home")

    poses = [
        ("e4", 14.0, -14.0, 80.0),
        ("e4", 14.0, -14.0, 60.0),
        ("e4", 14.0, -14.0, 40.0),
        ("e5", 14.0, 14.0, 80.0),
        ("e5", 14.0, 14.0, 60.0),
        ("e5", 14.0, 14.0, 40.0),
        ("e5", 14.0, 14.0, 30.0),
    ]
    start_joints = t50.state_joints()
    gripper0 = start_joints[JOINTS.index("gripper")]
    for square, x_mm, y_mm, z in poses:
        label = f"{square}_z{int(z):02d}"
        body = {"mode": "xyz", "x_mm": x_mm, "y_mm": y_mm, "z_mm": z,
                "tolerance_mm": 4.0, "min_tip_z_mm": 27.0}
        try:
            leg = t50.move_leg(body, f"{label} descend", min_z=27.0,
                               expect_gripper=gripper0, settle_after=True)
        except SystemExit as exc:
            print(f"[skip] {label}: {exc}")
            out["poses"].append({"label": label, "skip": str(exc)})
            OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
            continue
        pblock = {"label": label, "square": square, "commanded_z_mm": z,
                  "leg": leg, "frames": []}
        for i in range(3):
            if i:
                time.sleep(0.25)
            image, payload = t50.capture()
            row, _ = measure_frame(image, payload, leg, square, z, board_ref)
            row["index"] = i
            pblock["frames"].append(row)
            if i == 0:
                save_frame(image, label)
        out["poses"].append(pblock)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
        f0 = pblock["frames"][0]
        print(f"[pose] {label}: markers={f0.get('markers')} ids={f0.get('ids')} "
              f"app_prior_off={f0.get('app_prior_offset_norm_px')}px "
              f"lift_ref={f0.get('lift_minus_ref_origin_mm')}mm "
              f"cam_err={f0.get('fk_cam_minus_marker_cam_mm')}mm "
              f"lift_z={f0.get('lift_minus_ref_origin_mm')} ")
    # return home
    print("[home] returning home")
    proc = subprocess.run([str(ROOT / ".venv/bin/python"),
                           str(ROOT / "tools/home_arm.py")],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print(proc.stdout + proc.stderr)
    out["home_end"] = {"exit": proc.returncode,
                       "output": (proc.stdout + proc.stderr).strip()[-2000:]}
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
