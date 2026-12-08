#!/usr/bin/env python3
"""Task 50 round 3 - simulation ground-truth qualification of the edge detector.

Round 2 proved the four-edge path is *stable* (10/10 frames, 0.70 x 0.39 px) with
a pawn standing on e4, but left two questions open:

1. there was no marker-free **absolute** truth with the piece present, and
2. the measured scene Jacobian (-1.22, -3.37) px/mm had the opposite sign to the
   projection model's (+3.3, +2.8), and four closed-loop attempts diverged.

The simulator can answer both, because the board plane, the print, the camera
and the piece poses are all exact there.  This tool measures:

A. **absolute accuracy** -- >=6 squares across the board, a piece standing on
   each, 40/30/20 mm tool height, 10 frames per pose, under the rigid ``ideal``
   arm and the #54 ``measured-rig`` joint-boundary model.  Truth is the
   projection of the analytic square centre; no detector is involved in it.
B. **the px/mm convention** -- the point-move Jacobian J_point (camera fixed,
   board point moves) and the camera-move Jacobian J_cam (board fixed, camera
   moves) at the same pose, measured two ways each: by projection and through
   the detector on rendered frames.  The round-2 numbers are carried in as
   constants so the verdict is a comparison, not a recollection.
C. **the correction loop** -- 8 bounded iterations from a 3 mm start, under both
   profiles, with a fixed and with a re-measured Jacobian.

Pre-registered gates live in ``GATES`` below and are written into the report
before the grid is measured.

Nothing here is an IRL prediction: real print contrast, glare, jaw shadow, lens
blur and the rig's actual servo mapping are outside the simulator.

    MUJOCO_GL=egl .venv/bin/python tools/task50_sim_round3.py
    MUJOCO_GL=egl .venv/bin/python tools/task50_sim_round3.py --quick
"""
from __future__ import annotations

import argparse
import hashlib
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
sys.path.insert(0, str(ROOT / "live"))

# Pin the committed reference rig *before* chess_sim is imported: the gripper
# kind and the camera source are decided once at import, and ``wrist_landscape``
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

import cv2                                                # noqa: E402

import edge_locate as el                                  # noqa: E402
import review_film as rf                                  # noqa: E402

#: Square edge the print and the board geometry share.
CELL_MM = 28.0
#: The bright margin's radial centre, from the print: a light cell carries a
#: 20 mm marker, so its 4 mm margin is centred 12 mm from the cell centre.
MARGIN_QUAD_MM = 24.0

#: Pre-registered gates.  Stated in the report before the grid was measured.
GATES = {
    "lock_frames_of_10": 8,
    "centre_mm": 2.0,
    "ptp_px": 2.0,
    "confident_wrong_mm": 4.0,     # 2x the centre gate
    "loop_mm": 2.0,
    "loop_iterations": 8,
    "loop_start_mm": 3.0,
}

#: Round-2 numbers, carried in as constants so the convention verdict is a
#: comparison against the recorded values, not a memory.
ROUND2 = {
    "model_px_per_mm": [3.3, 2.8],        # "projecting a fixed board point ..."
    "measured_px_per_mm": [-1.22, -3.37],  # from a rel probe on the real arm
    "report": "reports/task50_edge_locate_round2_20261203.md",
}

HEIGHTS_MM = (40.0, 30.0, 20.0)
PROFILES = ("ideal", "measured-rig")
FRAMES = 10
BASE_SEED = 20261208
#: A pose counts as valid only if the IK actually landed on the commanded tip
#: and the achieved standoff is what was asked.  The sim arm cannot reach the
#: far rank at grasp height (the tip is driven *below* the board plane), and a
#: measurement at the wrong standoff is not a measurement of that standoff.
STANDOFF_TOL_MM = 2.0
TIP_TOL_MM = 3.0

SQUARES = (
    # (square, FEN letter, why, standoffs to measure)
    ("e4", "P", "round 2's pose: light square, pawn", HEIGHTS_MM),
    ("d4", "P", "dark square, pawn", HEIGHTS_MM),
    ("b2", "P", "near-rank corner, pawn", HEIGHTS_MM),
    ("a6", "P", "far rank, pawn", HEIGHTS_MM),
    ("a1", "R", "corner, taller piece (rook)", HEIGHTS_MM),
    ("h4", "P", "far file, pawn", HEIGHTS_MM),
    ("g2", "Q", "tallest piece (queen); 40 mm only - see report", (40.0,)),
)


# ---------------------------------------------------------------- geometry
def board_xy(board, file_f: float, rank_f: float) -> tuple[float, float]:
    """Board-local (file, rank) in square units to world x/y, exactly as the
    scene lays the board down (``BoardRegistration.board_xy``)."""
    dx = (file_f - 3.5) * board.square
    dy = (rank_f - 3.5) * board.square
    c, s = math.cos(board.yaw), math.sin(board.yaw)
    return (board.origin[0] + c * dx - s * dy,
            board.origin[1] + s * dx + c * dy)


def square_axes(board) -> tuple[np.ndarray, np.ndarray]:
    """World unit vectors of board +x (files) and +y (ranks)."""
    c, s = math.cos(board.yaw), math.sin(board.yaw)
    return np.array([c, s, 0.0]), np.array([-s, c, 0.0])


def square_centre_world(board, square: str) -> np.ndarray:
    files = "abcdefgh"
    f = files.index(square[0].lower())
    r = int(square[1]) - 1
    x, y = board_xy(board, float(f), float(r))
    return np.array([x, y, float(board.top)])


def square_quad_world(board, square: str, size_mm: float = CELL_MM) -> np.ndarray:
    """The four corners of a concentric square of ``size_mm``, ring order."""
    files = "abcdefgh"
    f = files.index(square[0].lower())
    r = int(square[1]) - 1
    half = size_mm / (2.0 * 1000.0) / board.square      # in square units
    return np.array([
        board_xy(board, f - half, r - half) + (float(board.top),),
        board_xy(board, f + half, r - half) + (float(board.top),),
        board_xy(board, f + half, r + half) + (float(board.top),),
        board_xy(board, f - half, r + half) + (float(board.top),),
    ])


def project_all(cal, points) -> np.ndarray:
    out = []
    for p in points:
        uv = cal.project(p)
        if uv is None:
            raise ValueError(f"point {p} is behind the lens")
        out.append(uv)
    return np.asarray(out, float)


def image_jacobian(cal, point, ex, ey, step_mm: float = 1.0) -> np.ndarray:
    """d(pixel)/d(board mm) at ``point``, central difference, 2x2 (px/mm).

    Columns are board +x and board +y.  This is the **point-move** Jacobian:
    the camera does not move, the board point does.  A camera translation is
    its negative (translating the camera by +d is exactly translating the world
    by -d), which is the crux of round 2's convention confusion.
    """
    p = np.asarray(point, float)
    d = step_mm / 1000.0
    cols = []
    for axis in (ex, ey):
        plus = project_all(cal, [p + axis * d])[0]
        minus = project_all(cal, [p - axis * d])[0]
        cols.append((plus - minus) / (2.0 * step_mm))
    return np.column_stack(cols)


def board_error_mm(J: np.ndarray, err_px) -> np.ndarray:
    """Map an image error to board millimetres through the local Jacobian."""
    return np.linalg.solve(J, np.asarray(err_px, float))


def servo_delta_mm(J_point: np.ndarray, offset_px, *, gain: float = 1.0,
                   cap_mm: float = 6.0) -> np.ndarray:
    """Board translation that zeroes an image offset, in **board components**.

    ``offset_px`` runs from the aim pixel to the square centre.  The camera
    rides on the tool, so the aim pixel is (to first order) invariant, while a
    tool move of ``d`` moves the square's image by ``-J d`` (translating the
    camera by +d is translating the world by -d).  Zeroing the offset therefore
    needs ``d = J^-1 offset``.

    The returned vector's components are along board +x and +y, not world x/y:
    a caller that holds a world-frame target must map it through the board axes
    (``step[0]*ex + step[1]*ey``).  Mixing those two is the other way this loop
    can be made to diverge, so it is stated here rather than left implicit.
    """
    d = np.linalg.solve(J_point, np.asarray(offset_px, float)) * float(gain)
    n = float(np.linalg.norm(d))
    if n > cap_mm:
        d = d * (cap_mm / n)
    return d


def fen_with_piece(square: str, letter: str) -> str:
    """A one-piece FEN with ``letter`` standing on ``square``."""
    files = "abcdefgh"
    f = files.index(square[0].lower())
    rank = int(square[1])

    def row(cells):
        out, run = "", 0
        for cell in cells:
            if cell == "1":
                run += 1
            else:
                if run:
                    out += str(run)
                    run = 0
                out += cell
        if run:
            out += str(run)
        return out

    rows = []
    for r in range(8, 0, -1):
        cells = ["1"] * 8
        if r == rank:
            cells[f] = letter
        rows.append(row(cells))
    return "/".join(rows)


# ------------------------------------------------------------------- bench
def pose_xy(env, xy_mm, tip_mm: float, *, servo_model=None, seed_qpos=None) -> dict:
    """Put the jaw tip over an arbitrary board (x, y) at ``tip_mm``.

    Mirrors ``ReviewRenderer.pose`` but takes a board point instead of a square
    name, so the correction loop can command a 3 mm-off target.
    """
    import mujoco

    xy = np.asarray(xy_mm, float)
    target = np.array([xy[0], xy[1], float(env.board.top) + tip_mm / 1000.0])
    home = rf._home_pose_sim(env)
    start = home if seed_qpos is None else np.asarray(seed_qpos, float)
    env.data.qpos[env._joint_qpos] = start
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    solved = env.ik.solve(env.data, target)
    joints = home.copy()
    joints[:5] = solved.q
    if servo_model is not None:
        joints = np.asarray(servo_model.apply_radians(joints), float)
    env.data.qpos[env._joint_qpos] = joints
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE,
                             "so101:gripperframe")
    tip = np.asarray(env.data.site_xpos[site], float) if site >= 0 else None
    return {
        "target_world_mm": target * 1000.0,
        "tip_world_mm": None if tip is None else tip * 1000.0,
        "tip_error_mm": None if tip is None else float(
            np.linalg.norm(tip - target) * 1000.0),
        "joints_rad": joints.copy(),
        "tilt_deg": float(np.degrees(solved.tilt)),
    }


def set_joints_rad(env, joints_rad) -> dict:
    """Place the arm at six joint angles (radians) and report the tip."""
    import mujoco

    joints = np.asarray(joints_rad, float).copy()
    env.data.qpos[env._joint_qpos] = joints
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE,
                             "so101:gripperframe")
    tip = np.asarray(env.data.site_xpos[site], float) if site >= 0 else None
    return {"joints_rad": joints, "tip_world_mm": None if tip is None else tip * 1000.0,
            "tip_error_mm": None}


def mid_grey_fraction(gray, quad) -> float:
    """Fraction of the cell's pixels that are neither print black nor print white.

    The print is bimodal (26/236 on the real board); jaws, the piece and its
    shadow land in the middle.  Round 1 used the same statistic.
    """
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.asarray(quad, float)).astype(np.int32)], 255)
    x, y, w, h = cv2.boundingRect(np.round(np.asarray(quad, float)).astype(np.int32))
    if w <= 0 or h <= 0:
        return 0.0
    roi = gray[y:y + h, x:x + w]
    m = mask[y:y + h, x:x + w] > 0
    if not m.any():
        return 0.0
    vals = roi[m]
    return float(np.mean((vals >= 90) & (vals <= 200)))


class Bench:
    """One reference scene, reused for every pose (build costs ~4 s)."""

    def __init__(self):
        self.renderer = rf.ReviewRenderer()
        self.env = self.renderer.env
        self.camera = self.renderer.camera_name()
        self.width, self.height = 640, 480

    def place(self, square: str, letter: str) -> dict:
        self.env.reset(fen_with_piece(square, letter))
        slot = self.env.slot_at(square)
        geom = None if slot is None else slot.geometry
        return {
            "fen": fen_with_piece(square, letter),
            "piece": None if slot is None else slot.piece.symbol(),
            "piece_height_mm": None if geom is None else round(
                float(geom.height) * 1000.0, 2),
            "piece_radius_mm": None if geom is None else round(
                float(geom.collider_radius) * 1000.0, 2),
        }

    def calibration(self):
        from chess_sim.vision_geometry import CameraCalibration
        return CameraCalibration.from_mujoco(
            self.env.model, self.env.data, self.camera, self.width, self.height)

    def gray(self) -> np.ndarray:
        frame = self.env.render(camera=self.camera)
        if frame.shape[:2] != (self.height, self.width):
            raise RuntimeError(f"unexpected frame shape {frame.shape}")
        return cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY), frame

    def truth(self, square: str):
        cal = self.calibration()
        quad = project_all(cal, square_quad_world(self.env.board, square, CELL_MM))
        centre = project_all(cal, [square_centre_world(self.env.board, square)])[0]
        margin_quad = project_all(
            cal, square_quad_world(self.env.board, square, MARGIN_QUAD_MM))
        return cal, quad, centre, margin_quad


def detect(gray, prior):
    t0 = time.perf_counter()
    fix = el.locate_square_edges(gray, prior_corners=prior)
    return fix, (time.perf_counter() - t0) * 1000.0


def frame_record(fix, *, truth_centre, J, mm_per_px_truth,
                 call_ms, mid_grey) -> dict:
    """One frame's measurement, scored against ground truth."""
    rec = {
        "locked": fix is not None,
        "call_ms": round(float(call_ms), 1),
        "mid_grey_frac": round(float(mid_grey), 3),
        "truth_centre_px": [round(float(v), 3) for v in truth_centre],
        "truth_mm_per_px": round(float(mm_per_px_truth), 5),
    }
    if fix is None:
        return rec
    err_px = np.asarray(fix.centre_px, float) - np.asarray(truth_centre, float)
    err_mm = board_error_mm(J, err_px)
    rec.update({
        "centre_px": [round(float(v), 3) for v in fix.centre_px],
        "err_px": [round(float(v), 3) for v in err_px],
        "err_mm": round(float(np.linalg.norm(err_mm)), 4),
        "err_mm_vec": [round(float(v), 4) for v in err_mm],
        "mm_per_px": round(float(fix.mm_per_px), 5),
        "scale_rel_err": round(float(fix.mm_per_px / mm_per_px_truth - 1.0), 4),
        "confidence": round(float(fix.confidence), 3),
        "support": [int(v) for v in fix.support],
        "residual_px": [round(float(v), 2) for v in fix.residual_px],
        "side_ratio": round(float(fix.side_px.max() / fix.side_px.min()), 3),
        "quad_inside_frame": bool(
            (np.asarray(fix.corners_px) >= 0).all()
            and (np.asarray(fix.corners_px)[:, 0] < 640).all()
            and (np.asarray(fix.corners_px)[:, 1] < 480).all()),
    })
    return rec


def summarise(rows: list[dict], *, height_mm: float, piece_height_mm) -> dict:
    locked = [r for r in rows if r["locked"]]
    valid = [r for r in rows if r.get("pose_valid", True)]
    good = [r for r in locked if r.get("pose_valid", True)]
    out = {
        "frames": len(rows),
        "lock_frames": len(locked),
        "lock_rate": round(len(locked) / max(len(rows), 1), 3),
        "valid_frames": len(valid),
        "pose_valid": bool(valid),
        "piece_height_mm": piece_height_mm,
        "tip_above_piece_top_mm": (None if piece_height_mm is None
                                   else round(height_mm - piece_height_mm, 2)),
    }
    if rows and "standoff_err_mm" in rows[0]:
        out["achieved_height_mm_median"] = round(float(np.median(
            [r["achieved_height_mm"] for r in rows])), 3)
        out["standoff_err_mm_median"] = round(float(np.median(
            [r["standoff_err_mm"] for r in rows])), 3)
        out["tip_error_mm_max"] = round(float(max(
            r["tip_error_mm"] or 0.0 for r in rows)), 3)
    if not locked:
        return out
    err = np.array([r["err_mm"] for r in good] or [r["err_mm"] for r in locked])
    vec = np.array([r["err_mm_vec"] for r in good]
                   or [r["err_mm_vec"] for r in locked])
    cen = np.array([r["centre_px"] for r in good]
                   or [r["centre_px"] for r in locked])
    px = np.array([r["err_px"] for r in good] or [r["err_px"] for r in locked])
    out.update({
        "err_mm_median": round(float(np.median(err)), 3),
        "err_mm_p90": round(float(np.percentile(err, 90)), 3),
        "err_mm_max": round(float(err.max()), 3),
        "bias_mm": [round(float(v), 3) for v in vec.mean(axis=0)],
        "bias_px": [round(float(v), 3) for v in px.mean(axis=0)],
        "scatter_mm_sd": [round(float(v), 3) for v in vec.std(axis=0)],
        "ptp_px": [round(float(v), 3) for v in np.ptp(cen, axis=0)],
        "mm_per_px_median": round(float(np.median(
            [r["mm_per_px"] for r in locked])), 5),
        "scale_rel_err_median": round(float(np.median(
            [r["scale_rel_err"] for r in locked])), 4),
        "confidence_median": round(float(np.median(
            [r["confidence"] for r in locked])), 3),
        "residual_px_median": round(float(np.median(
            [max(r["residual_px"]) for r in locked])), 3),
        "quad_inside_frame_all": all(r["quad_inside_frame"] for r in locked),
        "mid_grey_frac_median": round(float(np.median(
            [r["mid_grey_frac"] for r in rows])), 3),
    })
    out["confident_wrong"] = int(sum(
        1 for r in locked
        if r["confidence"] >= 0.5 and r["err_mm"] > GATES["confident_wrong_mm"]))
    return out


def run_grid(bench: Bench, *, frames: int = FRAMES,
             squares=SQUARES, heights=None, profiles=PROFILES) -> list[dict]:
    """Two 10-frame bursts per pose, per profile.

    ``still`` -- one achieved pose, 10 consecutive renders.  This is round 2's
    burst: nothing moves between frames.

    ``arrival`` -- 10 independent arrivals at the same commanded pose, each with
    its own settle draw under #54's model.  This is the repeatability of
    *getting* to the pose, which is what a re-commanded burst sees.

    The distinction matters: the rigid simulator renders one pose identically,
    so ``still`` is 0 px p-p by construction and proves nothing; ``arrival``
    under ``measured-rig`` is the honest number for a rig with play.
    """
    from chess_sim.servo_model import ServoModel

    out = []
    for square, letter, why, heights_plan in squares:
        placed = bench.place(square, letter)
        centre_w = square_centre_world(bench.env.board, square)
        ex, ey = square_axes(bench.env.board)
        home_deg = np.degrees(rf._home_pose_sim(bench.env))
        for height in (heights or heights_plan):
            # The commanded joints are solved once, under the rigid arm: every
            # arrival frame then differs only by the servo model's draw, so the
            # scatter is the model's, not the IK's branch choice.
            base = pose_xy(bench.env, centre_w[:2], height)
            command = base["joints_rad"]
            base_tip_err = float(base["tip_error_mm"] or 0.0)
            base_height = float(base["tip_world_mm"][2]) - float(
                bench.env.board.top) * 1000.0
            pose_valid = bool(abs(base_height - float(height)) <= STANDOFF_TOL_MM
                              and base_tip_err <= TIP_TOL_MM)
            for profile in profiles:
                if profile == "ideal":
                    still_joints = command
                    still_info = base
                else:
                    servo = ServoModel(profile, seed=BASE_SEED)
                    servo.reset(home_deg)
                    still_joints = np.asarray(
                        servo.apply_radians(command), float)
                    still_info = set_joints_rad(bench.env, still_joints)
                runs = {}
                for burst in ("still", "arrival"):
                    rows = []
                    for k in range(frames):
                        if burst == "still":
                            info = still_info
                            set_joints_rad(bench.env, still_joints)
                        elif profile == "ideal":
                            info = base
                            set_joints_rad(bench.env, command)
                        else:
                            servo = ServoModel(profile, seed=BASE_SEED + k)
                            servo.reset(home_deg)
                            joints = np.asarray(
                                servo.apply_radians(command), float)
                            info = set_joints_rad(bench.env, joints)
                        cal, quad, centre, margin_quad = bench.truth(square)
                        gray, _frame = bench.gray()
                        J = image_jacobian(cal, centre_w, ex, ey)
                        truth_mm_per_px = CELL_MM / float(np.mean(
                            np.linalg.norm(np.roll(quad, -1, axis=0) - quad,
                                           axis=1)))
                        fix, ms = detect(gray, quad)
                        rec = frame_record(
                            fix, truth_centre=centre, J=J,
                            mm_per_px_truth=truth_mm_per_px,
                            call_ms=ms,
                            mid_grey=mid_grey_fraction(gray, quad))
                        rec["frame"] = k
                        rec["burst"] = burst
                        rec["tip_error_mm"] = (
                            None if info["tip_error_mm"] is None
                            else round(info["tip_error_mm"], 3))
                        rec["achieved_height_mm"] = round(
                            float(info["tip_world_mm"][2])
                            - float(bench.env.board.top) * 1000.0, 3)
                        rec["standoff_err_mm"] = round(
                            rec["achieved_height_mm"] - float(height), 3)
                        rec["pose_valid"] = pose_valid
                        if burst == "arrival":
                            fix_m, _ = detect(gray, margin_quad)
                            if fix_m is not None:
                                rec["margin_prior"] = {
                                    "err_mm": round(float(np.linalg.norm(
                                        board_error_mm(J, np.asarray(
                                            fix_m.centre_px) - centre))), 4),
                                    "residual_px_median": round(float(
                                        np.median(fix_m.residual_px)), 3),
                                    "confidence": round(float(
                                        fix_m.confidence), 3),
                                }
                        rows.append(rec)
                    runs[burst] = {
                        "frames_detail": rows,
                        "summary": summarise(rows, height_mm=height,
                                             piece_height_mm=placed["piece_height_mm"]),
                    }
                out.append({
                    "square": square,
                    "square_why": why,
                    "piece": placed["piece"],
                    "piece_height_mm": placed["piece_height_mm"],
                    "fen": placed["fen"],
                    "height_mm": height,
                    "achieved_height_mm": round(base_height, 3),
                    "pose_valid": pose_valid,
                    "ik_tip_error_mm": round(base_tip_err, 3),
                    "profile": profile,
                    "runs": runs,
                })
    return out


# ---------------------------------------------------------- B. convention
def run_convention(bench: Bench, *, cases=(("e4", 40.0), ("e4", 20.0),
                                          ("d4", 30.0)),
                   step_mm: float = 1.0) -> list[dict]:
    """J_point vs J_cam, by projection and through the detector."""
    from chess_sim.servo_model import ServoModel

    out = []
    for square, height in cases:
        letter = dict((s, l) for s, l, _, _h in SQUARES)[square]
        bench.place(square, letter)
        centre_w = square_centre_world(bench.env.board, square)
        ex, ey = square_axes(bench.env.board)
        for profile in PROFILES:
            servo = None
            seed = None
            if profile != "ideal":
                servo = ServoModel(profile, seed=BASE_SEED)
                servo.reset(np.degrees(rf._home_pose_sim(bench.env)))
            pose_xy(bench.env, centre_w[:2], height, servo_model=servo)
            cal, quad, centre_px, _ = bench.truth(square)
            J_point = image_jacobian(cal, centre_w, ex, ey, step_mm)
            gray0, _ = bench.gray()
            fix0, _ = detect(gray0, quad)

            # Camera move: command the tool +step along board x / board y,
            # then project the *fixed* board point through the achieved camera.
            J_cam = np.zeros((2, 2))
            J_det = np.zeros((2, 2))
            det_ok = True
            for j, axis in enumerate((ex, ey)):
                row = []
                for sign in (+1, -1):
                    servo2 = None
                    if profile != "ideal":
                        servo2 = ServoModel(profile, seed=BASE_SEED)
                        servo2.reset(np.degrees(rf._home_pose_sim(bench.env)))
                    pose_xy(bench.env, centre_w[:2] + axis[:2] * sign * 0.004,
                            height, servo_model=servo2)
                    cal_s, quad_s, _, _ = bench.truth(square)
                    p = project_all(cal_s, [centre_w])[0]
                    g, _ = bench.gray()
                    f, _ = detect(g, quad_s)
                    row.append((p, None if f is None else np.asarray(f.centre_px)))
                (pp, mp), (pm, mm) = row
                J_cam[:, j] = (pp - pm) / (2.0 * 0.004 * 1000.0)   # 4 mm span
                if mp is None or mm is None:
                    det_ok = False
                else:
                    J_det[:, j] = (mp - mm) / (2.0 * 0.004 * 1000.0)

            rec = {
                "square": square,
                "height_mm": height,
                "profile": profile,
                "J_point_px_per_mm": [[round(float(v), 3) for v in r]
                                      for r in J_point],
                "J_cam_px_per_mm": [[round(float(v), 3) for v in r] for r in J_cam],
                "J_cam_through_detector": (None if not det_ok else
                                           [[round(float(v), 3) for v in r]
                                            for r in J_det]),
                "detector_locked_on_probe": bool(det_ok),
                "neg_J_point": [[round(float(-v), 3) for v in r] for r in J_point],
                "cam_vs_neg_point_rel_err": [[round(float(
                    J_cam[i, j] / (-J_point[i, j]) - 1.0), 4)
                    for j in range(2)] for i in range(2)],
                "round2_model": ROUND2["model_px_per_mm"],
                "round2_measured": ROUND2["measured_px_per_mm"],
            }
            if J_det is not None and det_ok:
                rec["detector_vs_projection_rel_err"] = [[round(float(
                    J_det[i, j] / J_cam[i, j] - 1.0), 4)
                    for j in range(2)] for i in range(2)]
            # Direction comparison, degrees, for the x column.
            rec["angle_point_x_deg"] = round(float(np.degrees(
                math.atan2(J_point[1, 0], J_point[0, 0]))), 1)
            rec["angle_cam_x_deg"] = round(float(np.degrees(
                math.atan2(J_cam[1, 0], J_cam[0, 0]))), 1)
            rec["angle_round2_model_deg"] = round(float(np.degrees(
                math.atan2(ROUND2["model_px_per_mm"][1],
                           ROUND2["model_px_per_mm"][0]))), 1)
            rec["angle_round2_measured_deg"] = round(float(np.degrees(
                math.atan2(ROUND2["measured_px_per_mm"][1],
                           ROUND2["measured_px_per_mm"][0]))), 1)
            out.append(rec)
    return out


# --------------------------------------------------------------- C. loop
def run_loop(bench: Bench, *, square: str = "e4", height: float = 40.0,
             profiles=PROFILES, jacobians=("fixed", "remeasured", "wrong-sign"),
             start_mm: float | None = None, iterations: int | None = None,
             gain: float = 1.0, step_mm: float = 1.0) -> list[dict]:
    """8 bounded iterations from a 3 mm start, using the detector's centre."""
    from chess_sim.servo_model import ServoModel

    start_mm = GATES["loop_start_mm"] if start_mm is None else start_mm
    iterations = GATES["loop_iterations"] if iterations is None else iterations
    letter = dict((s, l) for s, l, _, _h in SQUARES)[square]
    bench.place(square, letter)
    centre_w = square_centre_world(bench.env.board, square)
    ex, ey = square_axes(bench.env.board)
    home = rf._home_pose_sim(bench.env)
    out = []

    for profile in profiles:
        for jac_mode in jacobians:
            servo = None
            if profile != "ideal":
                servo = ServoModel(profile, seed=BASE_SEED)
                servo.reset(np.degrees(home))
            xy = np.asarray(centre_w[:2], float) + ex[:2] * (start_mm / 1000.0)
            seed = None
            rows = []
            cal, quad, _, _ = None, None, None, None
            J_point = None
            for it in range(iterations):
                info = pose_xy(bench.env, xy, height, servo_model=servo,
                               seed_qpos=seed)
                seed = info["joints_rad"]
                try:
                    cal, quad, centre_px, _ = bench.truth(square)
                except ValueError as exc:
                    # The commanded target left the camera's view.  That is a
                    # loop failure, not a detector failure, and it must be
                    # reported as one rather than crashing the bench.
                    rows.append({"iter": it, "off_frame": True,
                                 "commanded_xy_mm": [round(float(v) * 1000.0, 3)
                                                     for v in xy],
                                 "reason": str(exc)})
                    break
                J_now = image_jacobian(cal, centre_w, ex, ey, step_mm)
                if J_point is None or jac_mode == "remeasured":
                    J_point = J_now
                gray, _ = bench.gray()
                fix, _ = detect(gray, quad)
                aim_px = project_all(cal, [np.array([xy[0], xy[1],
                                                     float(bench.env.board.top)])])[0]
                cmd_err = (np.asarray(xy) - centre_w[:2]) * 1000.0
                rec = {
                    "iter": it,
                    "commanded_xy_mm": [round(float(v) * 1000.0, 3) for v in xy],
                    "commanded_err_mm": round(float(np.linalg.norm(cmd_err)), 3),
                    "tip_error_mm": (None if info["tip_error_mm"] is None
                                     else round(info["tip_error_mm"], 3)),
                    "locked": fix is not None,
                }
                if fix is None:
                    rows.append(rec)
                    break
                off_px = np.asarray(fix.centre_px) - aim_px
                # The loop's own read of its error: the detector's offset,
                # converted with the local Jacobian (no mm_per_px).
                read_mm = board_error_mm(J_now, off_px)
                step = servo_delta_mm(J_point, off_px, gain=gain,
                                      cap_mm=6.0)
                if jac_mode == "wrong-sign":
                    # Round 2's effective law: the point-move Jacobian used as
                    # if it were the camera-move one.  Kept as an explicit
                    # control, because it is what diverged on the real arm.
                    step = -step
                rec.update({
                    "aim_px": [round(float(v), 3) for v in aim_px],
                    "offset_px": [round(float(v), 3) for v in off_px],
                    "read_mm": [round(float(v), 3) for v in read_mm],
                    "read_norm_mm": round(float(np.linalg.norm(read_mm)), 3),
                    "confidence": round(float(fix.confidence), 3),
                    "step_mm": [round(float(v), 3) for v in step],
                })
                rows.append(rec)
                # ``step`` is in board components; the target is world x/y.
                world_step = step[0] * ex[:2] + step[1] * ey[:2]
                xy = np.asarray(xy) + world_step / 1000.0
            final = rows[-1] if rows else {}
            out.append({
                "square": square,
                "height_mm": height,
                "profile": profile,
                "jacobian": jac_mode,
                "gain": gain,
                "start_mm": start_mm,
                "iterations_used": len(rows),
                "rows": rows,
                "final_commanded_err_mm": final.get("commanded_err_mm"),
                "converged": bool(final.get("commanded_err_mm") is not None
                                  and final["commanded_err_mm"] <= GATES["loop_mm"]),
            })
    return out


# ----------------------------------------------------------------- output
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def annotate(bench: Bench, square: str, height: float, path: Path) -> dict:
    """Truth vs detected quad on one frame, for a human to glance at."""
    letter = dict((s, l) for s, l, _, _h in SQUARES)[square]
    bench.place(square, letter)
    pose_xy(bench.env, square_centre_world(bench.env.board, square)[:2], height)
    cal, quad, centre, _ = bench.truth(square)
    gray, frame = bench.gray()
    fix, _ = detect(gray, quad)
    img = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR).copy()
    cv2.polylines(img, [np.round(quad).astype(np.int32)], True, (0, 220, 0), 1)
    cv2.drawMarker(img, tuple(np.round(centre).astype(int)), (0, 220, 0),
                   cv2.MARKER_CROSS, 14, 1)
    note = "truth only"
    if fix is not None:
        cv2.polylines(img, [np.round(fix.corners_px).astype(np.int32)], True,
                      (0, 0, 255), 1)
        cv2.drawMarker(img, tuple(np.round(fix.centre_px).astype(int)),
                       (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
        err = np.linalg.norm(fix.centre_px - centre)
        note = f"{err:.2f}px conf {fix.confidence:.2f}"
    cv2.putText(img, f"task50 r3 {square} {height:.0f}mm: {note}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.putText(img, f"task50 r3 {square} {height:.0f}mm: {note}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return {"path": str(path.relative_to(ROOT)),
            "sha256_16": _sha(path),
            "detected": fix is not None,
            "err_px": None if fix is None else round(float(
                np.linalg.norm(fix.centre_px - centre)), 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="reports/task50_sim_round3_20261208.json")
    ap.add_argument("--quick", action="store_true",
                    help="e4 only, 40/30 mm, 3 frames: a smoke test")
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--no-annotate", action="store_true")
    args = ap.parse_args(argv)

    squares = SQUARES[:1] if args.quick else SQUARES
    heights = (40.0, 30.0) if args.quick else None
    frames = 3 if args.quick else args.frames

    bench = Bench()
    receipt = {
        "schema": "task50-sim-round3/1",
        "date": "2026-12-08",
        "camera": bench.camera,
        "fovy_deg": round(float(bench.env.model.cam_fovy[
            __import__("mujoco").mj_name2id(
                bench.env.model, __import__("mujoco").mjtObj.mjOBJ_CAMERA,
                bench.camera)]), 4),
        "resolution": [bench.width, bench.height],
        "board": {
            "origin_mm": [round(float(v) * 1000.0, 3) for v in bench.env.board.origin],
            "yaw_deg": round(math.degrees(float(bench.env.board.yaw)), 3),
            "top_mm": round(float(bench.env.board.top) * 1000.0, 3),
            "square_mm": round(float(bench.env.board.square) * 1000.0, 3),
            "source": "live/board.json via tools/review_film.py:_board_config",
        },
        "gates": GATES,
        "round2": ROUND2,
        "irl_prediction": False,
    }

    t0 = time.perf_counter()
    grid = run_grid(bench, frames=frames, squares=squares, heights=heights)
    receipt["grid"] = grid
    receipt["grid_seconds"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    receipt["convention"] = run_convention(bench)
    receipt["convention_seconds"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    receipt["loop"] = run_loop(bench)
    receipt["loop_seconds"] = round(time.perf_counter() - t0, 1)

    if not args.no_annotate:
        receipt["annotations"] = [
            annotate(bench, "e4", 40.0,
                     ROOT / "reports" / "task50_sim_round3_e4_40.png"),
            annotate(bench, "e4", 20.0,
                     ROOT / "reports" / "task50_sim_round3_e4_20.png"),
            annotate(bench, "h4", 40.0,
                     ROOT / "reports" / "task50_sim_round3_h4_40.png"),
        ]

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1, sort_keys=False) + "\n")
    print(f"wrote {out}  ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
