#!/usr/bin/env python3
"""Stage 3: 1-DOF board-height experiment, simulation only (no arm motion).

Simulates the wrist camera at each target square at the grasp height
``docs/hardware.md`` gives the piece standing there, on a fully populated board
and on an empty-board control, and scores four ways of measuring the tip's height
above the board against simulator ground truth:

    A  full planar solve, >= 2 markers          (chess_sim.board_target.Board.solve)
    B  single-marker solve, 4 coplanar corners  (the relaxed >= 1 gate)
    C  ChArUco saddle corners only
    D  1-DOF: plane pose cached at the approach frame, height re-measured from
       whatever board points are still detectable, orientation from telemetry
    FK the incumbent: tip height from joint angles through the calibration chain

Nothing here touches the physical arm, the gripper or the bridge: it builds the
same MuJoCo scene the rig is modelled on, poses the arm kinematically, renders
``Camera.WRIST`` and measures the render.

Usage on the BC-250 (CachyOS):

    ROBOT_GRIPPER=cad_parallel ROBOT_GRIPPER_ASSETS=.private/gripper-assets-5y \
    ROBOT_PIECE_SET=printed ROBOT_PIECE_ASSETS=.private/piece-assets-v9-brian-parallel-knight \
    PYTHONPATH=. MUJOCO_GL=egl ~/.local/bin/robot-arm-sim python tools/stage3_1dof_height.py \
        --scene both --workers 4 --out reports/stage3_1dof_height_20261130.json
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import stage3_1dof_height_common as H

CALIBRATION = ROOT / ".private" / "phase11d" / "calibration.json"
FRAMES_DIR = ROOT / "reports" / "stage3_1dof_height_frames"

# ------------------------------------------------------------------ experiment
#: Target squares.  Every class is represented at least twice.  Parity and the
#: marker occupancy of each square are computed from the board layout in code
#: (``H.parity``/``H.carries_marker``), never assumed.
TARGET_SQUARES = [
    # corners: worst reach, fewest neighbours in frame
    ("a1", "corner"), ("h1", "corner"), ("a8", "corner"), ("h8", "corner"),
    # edge, not corner
    ("a4", "edge"), ("h5", "edge"), ("d1", "edge"), ("e8", "edge"),
    # centre: most neighbours
    ("d4", "centre"), ("e4", "centre"), ("d5", "centre"), ("e5", "centre"),
    # occupied LIGHT squares: the piece stands on a marker and hides it.
    # Verified in code (H.parity), not assumed: a2/c2/e2 are light, so the brief's
    # "occupied black" list was wrong about them.
    ("b1", "occupied_light"), ("d1", "occupied_light"), ("f1", "occupied_light"),
    ("a2", "occupied_light"), ("c2", "occupied_light"), ("e2", "occupied_light"),
    # occupied DARK squares: piece present, no marker underneath to hide
    ("b2", "occupied_dark"), ("d2", "occupied_dark"), ("f2", "occupied_dark"),
    # knight squares: tallest pieces, widest grasp
    ("b1", "knight"), ("g1", "knight"), ("b8", "knight"), ("g8", "knight"),
]
#: Duplicate squares appear in more than one class on purpose (d1 is both an edge
#: and an occupied light square); each is measured once and tagged with all its
#: classes.
CLASSES = {}
for _square, _klass in TARGET_SQUARES:
    CLASSES.setdefault(_square, []).append(_klass)
SQUARES = list(CLASSES)

# A class label must not lie about the board: check every occupancy tag against
# the layout before a single frame is rendered.
for _square, _klasses in CLASSES.items():
    if "occupied_light" in _klasses and H.parity(_square) != "light":
        raise ValueError(f"{_square} is tagged occupied_light but is a dark square")
    if "occupied_dark" in _klasses and H.parity(_square) != "dark":
        raise ValueError(f"{_square} is tagged occupied_dark but is a light square")

#: Pre-declared acceptance gates.  Written down before the sweep runs; not tuned
#: afterwards.  Height error is measured after each method's single constant
#: (see ``REFERENCE``) is removed - the constant is a mount/frame offset measured
#: once, not a per-frame fudge.
GATES = {
    "height_accuracy": {"p50_mm": 1.0, "p95_mm": 2.0, "max_mm": 3.0},
    "coverage": "a height estimate at every target square (0 failures)",
    "min_geometry": "report usable points per square; fewer than 4 is a hard failure",
    "honesty": "FK reported on the same squares and ground truth; say so if FK wins",
}

#: Approach height above the grasp height, and the ladder tried if the pose is
#: out of reach at the far corner.
APPROACH_RISE_MM = 30.0
APPROACH_CEILING_MM = 45.0
APPROACH_LADDER = (45.0, 40.0, 35.0, 30.0, 25.0, 20.0)

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")


def grasp_height_mm(piece: str | None) -> float:
    """Target tip height for a piece (docs/hardware.md) or the empty-square nominal."""
    if piece is None:
        return H.EMPTY_HEIGHT_MM
    return H.GRASP_HEIGHT_MM[piece]


# ----------------------------------------------------------------- worker state
_STATE: dict = {}


def _init_worker(scene: str, constants: dict) -> None:
    """Build one simulator per worker process (compile once, reuse per square)."""
    import chess
    import mujoco

    from chess_sim.config import Camera, EnvConfig
    from chess_sim.env import ChessSimEnv

    t0 = time.perf_counter()
    env = ChessSimEnv(EnvConfig())
    env.reset(chess.STARTING_FEN if scene == "full" else chess.Board(None))
    _STATE.update(
        env=env,
        scene=scene,
        chess=chess,
        mujoco=mujoco,
        Camera=Camera,
        site=env.ik.site,
        cam=mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist"),
        constants=constants,
        build_s=round(time.perf_counter() - t0, 1),
    )


def _rss_mb() -> float:
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return float("nan")


def _goto(square: str, z_mm: float, seed=None):
    """Pose the arm so the tool point sits at the square centre, z_mm above the board."""
    env = _STATE["env"]
    mujoco = _STATE["mujoco"]
    chess = _STATE["chess"]
    x, y = env.board.square_center(chess.parse_square(square))
    target = np.array([x, y, env.board.top + z_mm / 1000.0])
    if seed is None:
        # always seed from the parked pose: the same target then gives the same
        # joints no matter which square was measured before it
        seed = np.radians(np.asarray(env.home_pose(), float)[:5])
    result = env.ik.solve(env.data, target, offset=np.zeros(3), seed_q=seed)
    env.data.qpos[env._joint_qpos[:5]] = result.q
    mujoco.mj_forward(env.model, env.data)
    return result


def _state() -> dict:
    env, sid, cid = _STATE["env"], _STATE["site"], _STATE["cam"]
    return {
        "tip": env.data.site_xpos[sid].copy(),
        "R_tip": env.data.site_xmat[sid].reshape(3, 3).copy(),
        "cam": env.data.cam_xpos[cid].copy(),
        "R_cam": env.data.cam_xmat[cid].reshape(3, 3).copy(),
    }


def _tip_height_from_camera_height(h_cam_mm: float, R_tip: np.ndarray,
                                   camera_in_tool: np.ndarray,
                                   mount_delta_mm=None) -> float:
    """h_cam - (R_tool @ t_cam_in_tool).z, with one identified mount delta."""
    offset = np.asarray(camera_in_tool, float)[:3, 3]
    if mount_delta_mm is not None:
        offset = offset + np.asarray(mount_delta_mm, float) / 1000.0
    return float(h_cam_mm - (np.asarray(R_tip, float) @ offset)[2] * 1000.0)


def _fk_tip_height(joints_rad: np.ndarray, camera_in_tool: np.ndarray,
                   board_top_m: float) -> float | None:
    """The rig's FK: tip height from joint angles through the calibration chain."""
    from chess_sim.board_target import Board

    board_model = _STATE.get("board_model")
    if board_model is None:
        board_model = Board(json.loads(CALIBRATION.read_text()))
        _STATE["board_model"] = board_model
    joints = np.degrees(np.asarray(joints_rad, float)[:5])
    T_cam_world = board_model.camera_from_joints(joints)
    R_tool = T_cam_world[:3, :3] @ camera_in_tool[:3, :3].T
    tip_world = T_cam_world[:3, 3] - R_tool @ camera_in_tool[:3, 3]
    return float((tip_world[2] - board_top_m) * 1000.0)


#: A camera measuring the board is between these heights above the face, and its
#: position within this many mm of the board centre.  A planar target always has a
#: second, far-away tilted solution with a small residual, so a pose outside these
#: bounds is a mis-identified branch and is reported as a failure, not a result.
PLAUSIBLE_HEIGHT_MM = (10.0, 400.0)
PLAUSIBLE_XY_MM = 220.0
#: A fit that reprojects its own points worse than this has not measured anything.
#: Good fits here are 0.03-2 px; the worst 2-marker fit with a partly occluded
#: marker is ~4 px.  10 px sits far above that and far below the 79-618 px of the
#: mirror solutions, so it separates "bad data" from "wrong branch".
MAX_FIT_RMS_PX = 10.0


def _plausible(pose: dict) -> str | None:
    centre = np.asarray(pose["camera_in_board_mm"], float)
    low, high = PLAUSIBLE_HEIGHT_MM
    if not (low <= centre[2] <= high):
        return f"implausible pose: camera height {centre[2]:.0f} mm outside {low:.0f}-{high:.0f}"
    if np.hypot(centre[0], centre[1]) > PLAUSIBLE_XY_MM:
        return f"implausible pose: camera {np.hypot(centre[0], centre[1]):.0f} mm from the board centre"
    return None


def _apply_methods(detection, K, R_tip, camera_in_tool, approach: dict | None,
                   R_cam_grasp: np.ndarray) -> dict:
    """Run A/B/C/D/D3 on one frame and return their raw camera heights."""
    out = {}

    def pose_from(points):
        if points is None:
            return None
        obj, img = points
        if len(obj) < 4:
            return None
        return H.solve_plane_pose(obj, img, K)

    # A: >= 2 markers (Board.solve's own gate)
    out["A"] = {"ok": False, "reason": f"gate: {detection.n_markers} markers (<2)"}
    if detection.n_markers >= 2:
        pose = pose_from(H.markers_to_problem(detection.markers))
        if pose:
            reject = _plausible(pose)
            if reject:
                out["A"] = {"ok": False, "reason": reject,
                            "h_cam_rejected_mm": round(H.camera_height_mm(pose), 2),
                            "implausible": True}
            else:
                out["A"] = {"ok": True, "h_cam_mm": H.camera_height_mm(pose),
                            "rms_px": round(pose["rms_px"], 3),
                            "n_points": pose["n_points"],
                            "markers": detection.marker_ids,
                            "solver": pose.get("solver")}
        else:
            out["A"] = {"ok": False, "reason": "planar PnP failed"}

    # B: one marker, 4 coplanar corners, largest quad
    out["B"] = {"ok": False, "reason": "no marker"}
    if detection.n_markers >= 1:
        import cv2

        best = max(detection.markers,
                   key=lambda item: abs(float(cv2.contourArea(
                       np.asarray(item[1], np.float32)))))
        obj, img = H.markers_to_problem([best])
        pose = H.solve_plane_pose(obj, img, K) if len(obj) >= 4 else None
        if pose:
            reject = _plausible(pose) or (
                f"fit residual {pose['rms_px']:.1f} px > {MAX_FIT_RMS_PX:.0f}"
                if pose["rms_px"] > MAX_FIT_RMS_PX else None)
            if reject:
                out["B"] = {"ok": False, "reason": reject,
                            "h_cam_rejected_mm": round(H.camera_height_mm(pose), 2),
                            "implausible": True, "rms_px": round(pose["rms_px"], 3),
                            "marker": int(best[0])}
            else:
                out["B"] = {"ok": True, "h_cam_mm": H.camera_height_mm(pose),
                            "rms_px": round(pose["rms_px"], 3), "n_points": pose["n_points"],
                            "marker": int(best[0]), "solver": pose.get("solver")}
        else:
            out["B"] = {"ok": False, "reason": "single-marker PnP failed"}

    # C: ChArUco saddle corners only
    out["C"] = {"ok": False, "reason": f"{detection.n_charuco} charuco corners"}
    if detection.n_charuco >= 4:
        pose = pose_from(H.charuco_to_problem(detection.charuco))
        if pose:
            reject = _plausible(pose) or (
                f"fit residual {pose['rms_px']:.1f} px > {MAX_FIT_RMS_PX:.0f}"
                if pose["rms_px"] > MAX_FIT_RMS_PX else None)
            if reject:
                out["C"] = {"ok": False, "reason": reject,
                            "h_cam_rejected_mm": round(H.camera_height_mm(pose), 2),
                            "implausible": True}
            else:
                out["C"] = {"ok": True, "h_cam_mm": H.camera_height_mm(pose),
                            "rms_px": round(pose["rms_px"], 3), "n_points": pose["n_points"],
                            "n_charuco": detection.n_charuco}
        else:
            out["C"] = {"ok": False, "reason": "charuco PnP failed"}

    # D: 1-DOF, plane cached at the approach frame, orientation from telemetry
    out["D"] = {"ok": False, "reason": "no approach cache"}
    out["D3"] = {"ok": False, "reason": "no approach cache"}
    points = []
    if detection.n_markers:
        points.append(H.markers_to_problem(detection.markers))
    if detection.n_charuco:
        points.append(H.charuco_to_problem(detection.charuco))
    if points and approach and approach.get("ok"):
        obj = np.vstack([p[0] for p in points])
        img = np.vstack([p[1] for p in points])
        # telemetry orientation: the simulator's camera axes, converted to the
        # OpenCV frame (FLIP).  No translation is taken from telemetry.
        R_cam_board = H.board_rotation_from_camera_xmat(R_cam_grasp)
        cached_xy = (approach["camera_in_board_mm"][0], approach["camera_in_board_mm"][1])
        # No residual gate on D: its residual is dominated by the cached x/y
        # drift (a millimetre of drift is tens of pixels at this range) while the
        # height stays sound, so a residual threshold throws away good heights and
        # keeps bad ones.  A fit pinned at a bound is flagged instead, and the
        # residual is reported per square.
        one = H.solve_plane_translation(R_cam_board, obj, img, K, fixed_xy=cached_xy)
        if one:
            out["D"] = {"ok": True, "h_cam_mm": float(one["camera_height_mm"]),
                        "rms_px": round(one["rms_px"], 3), "n_points": one["n_points"],
                        "cached_xy_mm": [round(float(v), 2) for v in cached_xy],
                        "pinned_at_bound": bool(one["camera_height_mm"] <= 15.0 + 1e-6
                                                or one["camera_height_mm"] >= 400.0 - 1e-6)}
        else:
            out["D"] = {"ok": False, "reason": "1-DOF fit failed"}
        three = H.solve_plane_translation(R_cam_board, obj, img, K, fixed_xy=None)
        out["D3"] = {"ok": False, "reason": "3-DOF fit failed"}
        if three:
            out["D3"] = {"ok": True, "h_cam_mm": float(three["camera_height_mm"]),
                         "rms_px": round(three["rms_px"], 3), "n_points": three["n_points"],
                         "xy_mm": [round(float(v), 2) for v in three["camera_in_board_mm"][:2]],
                         "pinned_at_bound": bool(three["camera_height_mm"] <= 15.0 + 1e-6
                                                 or three["camera_height_mm"] >= 400.0 - 1e-6)}
    elif points:
        out["D"] = {"ok": False, "reason": "no valid approach cache"}
        out["D3"] = {"ok": False, "reason": "no valid approach cache"}
    return out


def _annotate(frame_rgb, detection, lines, path: Path) -> None:
    import cv2

    image = cv2.cvtColor(np.asarray(frame_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR).copy()
    for marker_id, quad in detection.markers:
        quad = np.asarray(quad, np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [quad], True, (0, 255, 0), 1)
        centre = np.asarray(quad).reshape(-1, 2).mean(axis=0).astype(int)
        cv2.putText(image, f"id{marker_id}", tuple(centre), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 255, 0), 1, cv2.LINE_AA)
    for cid, pixel in detection.charuco:
        cv2.drawMarker(image, (int(round(pixel[0])), int(round(pixel[1]))),
                       (255, 128, 0), cv2.MARKER_CROSS, 6, 1)
    pad = 6
    scale = 0.42
    height = int(14 * len(lines) + 2 * pad)
    strip = np.zeros((max(height, 1), image.shape[1], 3), np.uint8)
    for i, line in enumerate(lines):
        colour = (80, 255, 80) if i == 0 else (235, 235, 235)
        cv2.putText(strip, line, (pad, pad + 12 + i * 14), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, colour, 1, cv2.LINE_AA)
    image = np.vstack([strip, image])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def run_square(task: tuple) -> dict:
    """Measure one (scene, square).  Runs inside a worker process."""
    scene, square, K_tuple, make_png = task
    K = np.asarray(K_tuple, float)
    camera_in_tool = np.asarray(_STATE["constants"]["camera_in_tool"], float)
    mount_delta = np.asarray(_STATE["constants"]["mount_delta_tool_mm"], float)
    fk_constant = float(_STATE["constants"]["fk_constant_mm"])
    env = _STATE["env"]
    chess = _STATE["chess"]
    Camera = _STATE["Camera"]

    started = time.perf_counter()
    record = {
        "scene": scene,
        "square": square,
        "classes": CLASSES[square],
        "parity": H.parity(square),
        "sim_marker_on_face": H.carries_marker(square),
        "worker_build_s": _STATE["build_s"],
        "rss_mb_start": _rss_mb(),
    }
    try:
        piece = env.position.piece_at(chess.parse_square(square))
        piece_name = piece.symbol().lower() if piece else None
        target_grasp = grasp_height_mm({"p":"pawn","r":"rook","n":"knight",
                                        "b":"bishop","q":"queen","k":"king"}.get(piece_name))
        record.update(piece=piece_name, target_grasp_mm=target_grasp,
                      piece_class={None: "empty"}.get(piece_name, piece_name))

        # ---- approach frame: cache the plane where many markers are visible
        approach = {"ok": False, "reason": "not attempted"}
        approach_used = None
        for candidate in [min(target_grasp + APPROACH_RISE_MM, APPROACH_CEILING_MM)] + \
                [z for z in APPROACH_LADDER if z > target_grasp]:
            res = _goto(square, candidate)
            if res.position_error * 1000.0 > 1.5:
                continue
            frame = env.render(camera=Camera.WRIST)
            det = H.detect_board_points(frame)
            pose = None
            if det.n_markers >= 2:
                pose = H.solve_plane_pose(*H.markers_to_problem(det.markers), K)
            elif det.n_markers == 1:
                pose = H.solve_plane_pose(*H.markers_to_problem(det.markers), K)
            if pose is not None:
                st = _state()
                reject = _plausible(pose)
                if reject is not None:
                    approach = {"ok": False, "reason": "approach " + reject,
                                "z_target_mm": round(candidate, 1),
                                "n_markers": det.n_markers, "n_charuco": det.n_charuco,
                                "markers": det.marker_ids,
                                "rms_px": round(pose["rms_px"], 3),
                                "camera_in_board_mm": [round(float(v), 3)
                                                       for v in pose["camera_in_board_mm"]]}
                    continue
                approach = {
                    "ok": True,
                    "z_target_mm": round(candidate, 1),
                    "z_truth_mm": round((st["tip"][2] - env.board.top) * 1000.0, 2),
                    "ik_error_mm": round(res.position_error * 1000.0, 3),
                    "n_markers": det.n_markers, "n_charuco": det.n_charuco,
                    "markers": det.marker_ids,
                    "rms_px": round(pose["rms_px"], 3),
                    "camera_in_board_mm": [round(float(v), 3)
                                           for v in pose["camera_in_board_mm"]],
                    "camera_true_mm": [round(float(v) * 1000.0, 3)
                                       for v in (st["cam"] - np.array([0.0, 0.0, env.board.top]))],
                    "gate_met": det.n_markers >= 2,
                }
                approach_used = candidate
                break
        record["approach"] = approach
        if approach_used is None:
            record.setdefault("approach_z_mm", None)

        # ---- grasp frame
        res = _goto(square, target_grasp)
        st = _state()
        frame = env.render(camera=Camera.WRIST)
        det = H.detect_board_points(frame)
        truth_tip = (st["tip"][2] - env.board.top) * 1000.0
        truth_cam = (st["cam"][2] - env.board.top) * 1000.0
        truth_cam_xy = (st["cam"][:2] * 1000.0)
        record.update(
            ik_error_mm=round(res.position_error * 1000.0, 3),
            truth_tip_mm=round(float(truth_tip), 3),
            truth_cam_mm=round(float(truth_cam), 3),
            truth_cam_xy_mm=[round(float(v), 2) for v in truth_cam_xy],
            n_markers=det.n_markers, marker_ids=det.marker_ids,
            n_charuco=det.n_charuco, n_points=det.n_points,
            approach_drift_mm=(
                None if not approach.get("ok") else round(float(np.linalg.norm(
                    np.array(approach["camera_true_mm"][:2]) - truth_cam_xy)), 2)),
        )

        methods = _apply_methods(det, K, st["R_tip"], camera_in_tool, approach, st["R_cam"])
        # Camera height -> tip height.  Each method removes one constant measured
        # once at the reference pose (see reference_constants()); nothing is
        # fitted to these results.
        for name, entry in methods.items():
            if not entry.get("ok"):
                entry["h_tip_mm"] = None
                entry["error_mm"] = None
                continue
            entry["h_cam_true_mm"] = round(float(truth_cam), 3)
            entry["h_cam_error_mm"] = round(float(entry["h_cam_mm"] - truth_cam), 3)
            entry["h_tip_mm"] = round(_tip_height_from_camera_height(
                entry["h_cam_mm"], st["R_tip"], camera_in_tool, mount_delta), 3)
            entry["error_mm"] = round(float(entry["h_tip_mm"] - truth_tip), 3)
            entry["h_cam_mm"] = round(float(entry["h_cam_mm"]), 3)
        record["methods"] = methods

        # The incumbent: FK tip height from the joints actually commanded, through
        # the simulator's own kinematics.  In sim that *is* the model, so it
        # reproduces ground truth to machine precision.  Reported as it stands;
        # see reports/stage3_1dof_height_20261130.md for why that makes FK an
        # uninformative baseline in simulation and what the rig's error actually is.
        fk_tip = float((st["tip"][2] - env.board.top) * 1000.0)
        chain_raw = _fk_tip_height(res.q, camera_in_tool, env.board.top)
        record["fk"] = {
            "h_tip_mm": round(fk_tip, 3),
            "error_mm": round(float(fk_tip - truth_tip), 3),
            "method": "simulator kinematic FK at the commanded joints",
        }
        # The rig's own FK code path (calibration chain + camera_in_tool).  Kept as
        # a separate diagnostic because it does not agree with the simulator's arm
        # model: its tool frame is not the gripper site frame.
        record["fk_chain"] = {
            "h_tip_mm": None if chain_raw is None else round(float(chain_raw), 3),
            "delta_vs_truth_mm": None if chain_raw is None else round(float(chain_raw - truth_tip), 3),
            "note": "calibration-chain FK (rig code path); model-divergence diagnostic",
        }

        if make_png:
            def fmt(name, entry):
                if not entry.get("ok") or entry.get("error_mm") is None:
                    return f"{name}: no estimate ({entry.get('reason', '')})"
                return (f"{name}: err {entry['error_mm']:+6.2f} mm "
                        f"(cam {entry['h_cam_mm']:.1f} pts {entry['n_points']})")
            lines = [
                f"{square} [{scene}] {piece_name or 'empty'} grasp {target_grasp:.1f} mm",
                f"markers {det.n_markers} {det.marker_ids}  charuco {det.n_charuco}  points {det.n_points}",
                fmt("A >=2mk", methods["A"]), fmt("B 1mk", methods["B"]),
                fmt("C charuco", methods["C"]), fmt("D 1-DOF", methods["D"]),
                f"FK(sim): err {record['fk']['error_mm']:+6.2f} mm   "
                f"FK(chain) delta {record['fk_chain']['delta_vs_truth_mm']:+7.1f} mm",
            ]
            path = FRAMES_DIR / f"stage3_{scene}_{square}.png"
            _annotate(frame, det, lines, path)
            record["png"] = str(path)

        record["status"] = "ok"
    except Exception as error:                     # never lose a square silently
        record["status"] = "error"
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()[-1500:]
    record["rss_mb_end"] = _rss_mb()
    record["seconds"] = round(time.perf_counter() - started, 2)
    return record


# --------------------------------------------------------------- reference pose
def reference_constants(env, camera_in_tool: np.ndarray) -> dict:
    """The two constants every method is allowed, measured once at the parked pose.

    * ``mount_delta_tool_mm`` - the mount the simulator renders is not the mount
      ``camera_in_tool`` describes (the sim renders the B5 reference mount, the
      calibration carries the 4c bench mount).  The difference is a rigid offset
      in the tool frame, identified once here and applied to every frame, the way
      a mount calibration is.  Its norm is reported as ``mount_gap_mm``: that is
      the size of the sim-versus-calibration mount disagreement.
    * ``fk_constant_mm`` - the calibration chain's tool frame sits a fixed
      distance from the simulator's gripper site frame.
    """
    import mujoco

    camera_in_tool = np.asarray(camera_in_tool, float)
    site = env.ik.site
    cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    R_tip = env.data.site_xmat[site].reshape(3, 3)
    tip_world = env.data.site_xpos[site]
    rendered_in_tool = R_tip.T @ (env.data.cam_xpos[cam] - tip_world)   # metres
    delta = rendered_in_tool - camera_in_tool[:3, 3]
    offset_cal = (R_tip @ camera_in_tool[:3, 3])[2] * 1000.0
    offset_rendered = (env.data.cam_xpos[cam][2] - tip_world[2]) * 1000.0
    fk_tip = _fk_tip_height(env.data.qpos[env._joint_qpos[:5]], camera_in_tool, env.board.top)
    truth_tip = (tip_world[2] - env.board.top) * 1000.0
    return {
        "mount_delta_tool_mm": [round(float(v) * 1000.0, 4) for v in delta],
        "mount_gap_mm": round(float(np.linalg.norm(delta)) * 1000.0, 3),
        "fk_constant_mm": round(float(truth_tip - fk_tip), 4),
        "offset_calibrated_mm": round(float(offset_cal), 3),
        "offset_rendered_mm": round(float(offset_rendered), 3),
        "fk_raw_mm": round(float(fk_tip), 3),
        "truth_tip_mm": round(float(truth_tip), 3),
    }


# ------------------------------------------------------------------- aggregation
def summarise(records: list, scene: str) -> dict:
    subset = [r for r in records if r["scene"] == scene and r.get("status") == "ok"]
    summary = {"scene": scene, "n_squares": len([r for r in records if r["scene"] == scene])}
    for method in ("A", "B", "C", "D", "D3"):
        errors = [r["methods"][method]["error_mm"] for r in subset
                  if r["methods"].get(method, {}).get("ok")]
        failures = [r["square"] for r in subset
                    if not r["methods"].get(method, {}).get("ok")]
        # Anything the gate threw away is listed with the number it would have
        # reported, so a rejection can never be mistaken for a silence.
        rejected = [{"square": record["square"],
                     "reason": record["methods"][method].get("reason"),
                     "rms_px": record["methods"][method].get("rms_px"),
                     "would_have_reported_h_cam_mm":
                         record["methods"][method].get("h_cam_rejected_mm")}
                    for record in subset
                    if record["methods"].get(method, {}).get("h_cam_rejected_mm") is not None]
        summary[method] = {
            "stats": H.percentiles(errors),
            "n_failures": len(failures),
            "failures": failures,
            "coverage_ok": len(failures) == 0,
            "n_rejected": len(rejected),
            "rejected": rejected,
        }
    fk_errors = [r["fk"]["error_mm"] for r in subset if r["fk"]["error_mm"] is not None]
    summary["FK"] = {"stats": H.percentiles(fk_errors),
                     "n_failures": len([r for r in subset if r["fk"]["error_mm"] is None])}
    gate = GATES["height_accuracy"]
    for method in ("A", "B", "C", "D", "D3", "FK"):
        stats = summary[method]["stats"]
        if stats["n"] == 0:
            summary[method]["gate_height_accuracy"] = "fail (no estimates)"
            continue
        passes = (stats["p50"] <= gate["p50_mm"] and stats["p95"] <= gate["p95_mm"]
                  and stats["max"] <= gate["max_mm"])
        summary[method]["gate_height_accuracy"] = "pass" if passes else "fail"
    summary["gate_coverage"] = {
        method: ("pass" if summary[method].get("coverage_ok") else "fail")
        for method in ("A", "B", "C", "D", "D3")
    }
    summary["gate_min_geometry"] = {
        "min_points_any_square": min((r["n_points"] for r in subset), default=None),
        "squares_below_4_points": [r["square"] for r in subset if r["n_points"] < 4],
        "verdict": ("pass" if all(r["n_points"] >= 4 for r in subset) else "fail"),
    }
    summary["markers_per_square"] = [
        {"square": r["square"], "piece": r["piece"], "grasp_mm": r["target_grasp_mm"],
         "markers": r["n_markers"], "ids": r["marker_ids"], "charuco": r["n_charuco"],
         "points": r["n_points"]}
        for r in subset]
    fk_beats = []
    for record in subset:
        fk_err = record["fk"]["error_mm"]
        if fk_err is None:
            continue
        for method in ("A", "B", "C", "D", "D3"):
            entry = record["methods"].get(method, {})
            if entry.get("ok") and entry.get("error_mm") is not None:
                if abs(entry["error_mm"]) > abs(fk_err):
                    fk_beats.append({"square": record["square"], "method": method,
                                     "method_error_mm": entry["error_mm"],
                                     "fk_error_mm": fk_err})
    summary["fk_wins"] = {"n": len(fk_beats), "detail": fk_beats}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("full", "empty", "both"), default="both")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "reports" / "stage3_1dof_height_20261130.json"))
    parser.add_argument("--squares", default=None, help="comma separated subset, for a smoke run")
    parser.add_argument("--no-png", action="store_true")
    parser.add_argument("--serial", action="store_true",
                        help="no process pool (debugging; also avoids EGL-in-fork)")
    parser.add_argument("--context", choices=("spawn", "fork"), default="spawn")
    args = parser.parse_args()

    calibration = json.loads(CALIBRATION.read_text())
    camera_in_tool = np.asarray(calibration["camera_in_tool"], float)

    squares = SQUARES if not args.squares else [s.strip() for s in args.squares.split(",")]
    scenes = ["full", "empty"] if args.scene == "both" else [args.scene]

    # Reference pose, in a throwaway process: the constants must not depend on
    # any square.
    import chess
    from chess_sim.config import EnvConfig
    from chess_sim.env import ChessSimEnv

    reference_env = ChessSimEnv(EnvConfig())
    reference_env.reset(chess.STARTING_FEN)
    constants = reference_constants(reference_env, camera_in_tool)
    constants["camera_in_tool"] = camera_in_tool.tolist()
    reference_env.close()
    del reference_env
    print("reference constants:", json.dumps(constants, default=float), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = out_path.with_suffix(".jsonl")
    receipt.write_text("")

    tasks_by_scene = {
        scene: [(scene, square, tuple(H.RENDER_INTRINSICS), not args.no_png)
                for square in squares]
        for scene in scenes
    }
    total = sum(len(v) for v in tasks_by_scene.values())
    records: list = []
    started = time.perf_counter()
    context = mp.get_context(args.context)
    done = 0
    for scene in scenes:
        tasks = tasks_by_scene[scene]
        if args.serial:
            _init_worker(scene, constants)
            for index in range(0, len(tasks), args.chunk):
                results = [run_square(task) for task in tasks[index:index + args.chunk]]
                records.extend(results)
                with receipt.open("a") as handle:
                    for record in results:
                        handle.write(json.dumps(record, default=float) + "\n")
                done += len(results)
                print(f"[{scene}] serial chunk {index // args.chunk + 1}: {done}/{total} "
                      f"squares, {time.perf_counter() - started:.0f}s, "
                      f"statuses {[r.get('status') for r in results]}", flush=True)
            continue
        with context.Pool(processes=max(1, args.workers),
                          initializer=_init_worker,
                          initargs=(scene, constants)) as pool:
            for index in range(0, len(tasks), args.chunk):
                chunk = tasks[index:index + args.chunk]
                results = pool.map(_dispatch, chunk)
                records.extend(results)
                with receipt.open("a") as handle:
                    for record in results:
                        handle.write(json.dumps(record, default=float) + "\n")
                done += len(results)
                print(f"[{scene}] chunk {index // args.chunk + 1}: {done}/{total} squares, "
                      f"{time.perf_counter() - started:.0f}s, "
                      f"statuses {[r.get('status') for r in results]}", flush=True)

    summaries = {scene: summarise(records, scene) for scene in scenes}
    document = {
        "schema": "stage3-1dof-height/1",
        "ts": time.time(),
        "host": os.uname().nodename,
        "git": _git_revision(),
        "experiment": {
            "scenes": scenes,
            "squares": squares,
            "classes": CLASSES,
            "gates": GATES,
            "intrinsics": list(H.RENDER_INTRINSICS),
            "wrist_fovy_deg": H.RENDER_FOVY_DEG,
            "grasp_heights_mm": H.GRASP_HEIGHT_MM,
            "empty_height_mm": H.EMPTY_HEIGHT_MM,
            "approach_rise_mm": APPROACH_RISE_MM,
            "approach_ceiling_mm": APPROACH_CEILING_MM,
            "workers": args.workers,
            "chunk": args.chunk,
            "plausible_height_mm": list(PLAUSIBLE_HEIGHT_MM),
            "plausible_xy_mm": PLAUSIBLE_XY_MM,
            "max_fit_rms_px": MAX_FIT_RMS_PX,
        },
        "constants": constants,
        "summaries": summaries,
        "records": records,
    }
    out_path.write_text(json.dumps(document, indent=2, default=float) + "\n")
    print(f"wrote {out_path} ({out_path.stat().st_size/1024:.0f} KB) in "
          f"{time.perf_counter() - started:.0f}s", flush=True)
    for scene, summary in summaries.items():
        print(f"\n[{scene}]")
        for method in ("A", "B", "C", "D", "D3", "FK"):
            stats = summary[method]["stats"]
            print(f"  {method:3s} n={stats['n']:2d} p50={stats['p50']} p95={stats['p95']} "
                  f"max={stats['max']} gate={summary[method]['gate_height_accuracy']}")
    return 0


def _dispatch(task):
    return run_square(task)


def _git_revision() -> dict:
    import subprocess

    def run(*args):
        try:
            return subprocess.check_output(args, cwd=ROOT, text=True).strip()
        except Exception:
            return None

    return {"head": run("git", "rev-parse", "HEAD"),
            "subject": run("git", "log", "-1", "--pretty=%s"),
            "dirty": bool(run("git", "status", "--porcelain"))}


if __name__ == "__main__":
    raise SystemExit(main())
