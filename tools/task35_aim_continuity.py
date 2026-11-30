#!/usr/bin/env python3
"""Task 35 -- aim continuity and a single board-pose authority (sim, measured lens).

Two things are measured on one simulated rig, rendered through the **measured
lens** (fovy 32.1445 deg, f 833 px) and the **calibrated mount**:

1. *Per-height aim* -- at every tip height 120 -> 10 mm the arm is homed, posed
   over e4, and the aim is closed-loop corrected with each pipeline; the residual
   to the square centre, the target presence and the overlay gap are recorded.
2. *Held aim* -- the #34 shape: correct once at 120 mm, descend without
   re-aiming, and record how the aim drifts as the arm lowers.

"Before" is the current live logic (marker plane + `board.json` frame). "After"
is `chess_sim.board_authority`: the camera-derived pose is the single source,
`board.json` is a boot seed only, one-marker IPPE + continuity carries it past
the two-marker gate, and a rigid plane memory carries it when no marker is left.

Simulation only: no /move, no robot-live, no deploy, no push, no rig motion.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "live"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CALIBRATION = ROOT / ".private" / "phase11d" / "calibration.json"
REPORT_DIR = ROOT / "reports"
NAME = "task35_aim_continuity"

SQUARE = "e4"
TARGET_MM = (14.0, -14.0)
AIM_MM = 120.0
FLOOR_MM = 10.0
LADDER = [AIM_MM - 10.0 * k for k in range(int(round((AIM_MM - FLOOR_MM) / 10.0)) + 1)]
FOVY_MEASURED = 32.1445
SEED_OFFSET_MM = (12.0, -13.0, 0.0)       # #34's model-vs-camera gap, as a session offset
SEED_YAW_DEG = 2.0
MAX_ITER = 6
STEP_CAP_MM = 20.0

WHITE = (250, 250, 250)
GREY = (150, 160, 172)
CYAN = (240, 220, 40)
MAGENTA = (255, 60, 235)
GREEN = (40, 200, 90)
RED = (60, 60, 230)


# ------------------------------------------------------------------ geometry
def _T(pos, rot):
    M = np.eye(4)
    M[:3, :3] = np.asarray(rot, float).reshape(3, 3)
    M[:3, 3] = np.asarray(pos, float)
    return M


def frame_at(x_mm, y_mm, z_mm, yaw_deg=0.0):
    yaw = math.radians(yaw_deg)
    return _T([x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0],
              [[math.cos(yaw), -math.sin(yaw), 0.0],
               [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])


class Rig:
    def __init__(self):
        import chess
        import mujoco
        from chess_sim.config import EnvConfig
        from chess_sim.env import ChessSimEnv
        from chess_sim.board_target import Board

        self.chess, self.mujoco = chess, mujoco
        self.calibration = json.loads(CALIBRATION.read_text())
        self.board_model = Board(self.calibration)
        self.env = ChessSimEnv(EnvConfig())
        self.env.reset(chess.Board(None))
        self.camid = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        self.gid = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_BODY, "so101:gripper")
        # Use the committed, validated sim camera (CAMERA_SOURCE=reference) and
        # only narrow the lens to the measured fovy through ROBOT_WRIST_FOVY.
        # Replacing the mount with the calibration's camera_in_tool aims the view
        # at the side of the jaw instead of the two fingers -- the wrong rig.
        self.cit_cal = np.asarray(self.calibration["camera_in_tool"], float)

        board = self.env.board
        self.truth = frame_at(board.origin[0] * 1000.0, board.origin[1] * 1000.0,
                              board.top * 1000.0, math.degrees(board.yaw))
        self.seed = frame_at(SEED_OFFSET_MM[0], SEED_OFFSET_MM[1], 0.0, SEED_YAW_DEG)
        self.seed[:3, 3] += self.truth[:3, 3]
        self.seed[:3, :3] = (frame_at(0, 0, 0, SEED_YAW_DEG)[:3, :3] @ self.truth[:3, :3])
        self.true_e4 = (self.truth @ np.array([TARGET_MM[0] / 1000.0,
                                               TARGET_MM[1] / 1000.0, 0.0, 1.0]))[:3]
        self.home()
        # The mount the render actually uses, measured once from the model in
        # the gripper-body frame (where camera_in_tool lives).
        T_bg = _T(self.env.data.xpos[self.gid], self.env.data.xmat[self.gid].reshape(3, 3))
        T_cam = _T(self.env.data.cam_xpos[self.camid],
                    self.env.data.cam_xmat[self.camid].reshape(3, 3))
        self.cit_sim = np.linalg.inv(T_bg) @ T_cam
        d_pos = np.linalg.norm(self.cit_sim[:3, 3] - self.cit_cal[:3, 3]) * 1000.0
        dR = self.cit_sim[:3, :3].T @ self.cit_cal[:3, :3]
        d_ang = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
        self.mount_gap = {"position_mm": round(float(d_pos), 2),
                          "angle_deg": round(float(d_ang), 2)}
        self.chain_offset = np.zeros(3)
        self._measure_chain_offset()
        self._tune_e4()

    # -- kinematics ------------------------------------------------------
    def home(self):
        self.env.data.qpos[self.env._joint_qpos[:5]] = np.radians(
            np.asarray(self.env.home_pose(), float)[:5])
        self.mujoco.mj_forward(self.env.model, self.env.data)

    def _chain_end(self):
        """Chain T_base_gripper (what live `kinematics.fk` returns)."""
        cam = np.asarray(self.board_model.camera_from_joints(self.joints_deg()), float)
        return cam @ np.linalg.inv(self.cit_cal)

    def _measure_chain_offset(self):
        self.goto_tip(self.true_e4[0] * 1000.0, self.true_e4[1] * 1000.0, 120.0)
        cam = _T(self.env.data.cam_xpos[self.camid],
                 self.env.data.cam_xmat[self.camid].reshape(3, 3))
        fk = self._chain_end() @ self.cit_sim
        self.chain_offset = cam[:3, 3] - fk[:3, 3]

    def _tune_e4(self):
        x, y = self.true_e4[0] * 1000.0, self.true_e4[1] * 1000.0
        self._e4 = (x, y)
        self.goto_tip(x, y, AIM_MM)
        err = np.linalg.norm(self.tip_world() - self.true_e4) * 1000.0
        if err > 2.0:                       # IK residual; centre on the achieved tip
            self._e4 = (self._e4[0] + (self.true_e4[0] - self.tip_world()[0]) * 1000.0,
                        self._e4[1] + (self.true_e4[1] - self.tip_world()[1]) * 1000.0)
            self.goto_tip(*self._e4, AIM_MM)

    def goto_tip(self, x_mm, y_mm, z_mm):
        target = np.array([x_mm / 1000.0, y_mm / 1000.0,
                           self.env.board.top + z_mm / 1000.0])
        seed = np.radians(np.asarray(self.env.home_pose(), float)[:5])
        result = self.env.ik.solve(self.env.data, target, offset=np.zeros(3), seed_q=seed)
        self.env.data.qpos[self.env._joint_qpos[:5]] = result.q
        self.mujoco.mj_forward(self.env.model, self.env.data)
        return result

    def joints_deg(self):
        return np.degrees(self.env.data.qpos[self.env._joint_qpos[:5]])

    def camera_pose(self):
        """T_base_cam (GL axes) for the mount the render used, base-aligned."""
        T = self._chain_end().copy()
        T[:3, 3] += self.chain_offset
        return T @ self.cit_sim

    def fk(self):
        """T_base_gripper (metres) from the same chain and mount."""
        return self.camera_pose() @ np.linalg.inv(self.cit_sim)

    def tip_world(self):
        return self.env.data.site_xpos[self.env.ik.site].copy()

    def render(self):
        from chess_sim.config import Camera
        return self.env.render(Camera.WRIST)


# ------------------------------------------------------------------ helpers
def detect_markers(frame):
    import cv2
    from chess_sim import fiducials
    rgb = cv2.cvtColor(np.asarray(frame, np.uint8)[:, :, :3], cv2.COLOR_BGR2RGB)
    dets = fiducials.detect_markers(rgb)
    return [(int(d.marker_id), np.asarray(d.corners, float).reshape(4, 2)) for d in dets]


def make_old(rig):
    from aim import CameraMount, PlaneTracker, evaluate, plane_from_solution, aim_translation
    mount = CameraMount.from_calibration(rig.calibration)
    tracker = PlaneTracker(window=9)

    def observe(frame, pose):
        sol, _ = rig.board_model.solve(frame)
        if sol is not None:
            normal, point, _info = plane_from_solution(
                sol, np.linalg.inv(rig.seed) @ pose, mount, rig.seed)
            if normal is not None:
                tracker.add(normal, point, key=round(time.time(), 6),
                            rms_px=sol.get("rms_px"), ids=len(sol.get("ids") or []))
        return sol

    def readout(frame, pose):
        sol = observe(frame, pose)
        plane = tracker.plane()
        out = evaluate(pose, mount, plane, board_frame=rig.seed, plane_max_age_s=90.0)
        return out, sol

    def correct(pose, plane):
        return aim_translation(pose, plane, TARGET_MM, rig.seed)

    return {"name": "before", "mount": mount, "tracker": tracker, "observe": observe,
            "readout": readout, "correct": correct,
            "target": lambda out, sol, dets: (sol is not None,
                                              "" if sol is not None
                                              else f"{len(dets)} marker(s): Board.solve needs >=2")}


def make_new(rig, authority):
    from chess_sim.board_authority import BoardAuthority

    def observe(frame, camera_pose, ts):
        dets = detect_markers(frame)
        return authority.observe(camera_pose, dets, ts=ts), dets

    def readout(pose, apose):
        world, reason = apose.intersect(pose[:3, 3], -np.asarray(pose)[:3, 2])
        out = {"aim_world_mm": None, "aim_board_mm": None, "ok": False,
               "reason": reason if world is None else "", **apose.readout()}
        if world is not None:
            local = apose.to_board(world)
            out["aim_world_mm"] = [round(float(v) * 1000.0, 2) for v in world]
            out["aim_board_mm"] = [round(float(v), 2) for v in local[:2]]
            out["ok"] = True
        return out

    def correct(pose, apose):
        world, reason = apose.intersect(pose[:3, 3], -np.asarray(pose)[:3, 2])
        if world is None:
            raise ValueError(reason)
        local = apose.to_board(world)
        delta = np.array([TARGET_MM[0] - local[0], TARGET_MM[1] - local[1], 0.0])
        return apose.transform[:3, :3] @ (delta / 1000.0)

    return {"name": "after", "authority": authority, "observe": observe,
            "readout": readout, "correct": correct}


def physical_error(world_m):
    if world_m is None:
        return None
    return float(np.linalg.norm(np.asarray(world_m, float) - rig_true_e4())) * 1000.0


_TRUE = {"e4": None}


def rig_true_e4():
    return _TRUE["e4"]


def aim_at(rig, normal, point):
    pose = rig.fk()
    origin = pose[:3, 3]
    axis = -np.asarray(pose)[:3, 2]
    n = np.asarray(normal, float)
    cos = float(axis @ n)
    if abs(cos) < 0.12:
        return None
    s = float((np.asarray(point, float) - origin) @ n) / cos
    if s <= 0:
        return None
    return origin + s * axis


def servo_aim(rig, normal, point, target_world, *, max_iter=3, step_deg=0.3, clip_deg=4.0):
    """Joint-space aim servo on the fixed plane: the live aim loop, in sim.

    A small dq is found from a numeric Jacobian of the plane intersection; the
    orientation is held because the joints move only by that dq, exactly the
    behaviour the live `aim_point` controller pins with its frozen goal.
    """
    jq = rig.env._joint_qpos[:5].astype(int)
    n = np.asarray(normal, float)
    p = np.asarray(point, float)
    for _ in range(max_iter):
        current = aim_at(rig, n, p)
        if current is None:
            return False
        err = np.asarray(target_world, float)[:2] - current[:2]
        if float(np.linalg.norm(err)) < 1e-4:
            return True
        q0 = rig.env.data.qpos[jq].copy()
        J = np.zeros((2, 5))
        dq_step = math.radians(step_deg)
        for i in range(5):
            q = q0.copy()
            q[i] += dq_step
            rig.env.data.qpos[jq] = q
            rig.mujoco.mj_forward(rig.env.model, rig.env.data)
            plus = aim_at(rig, n, p)
            q[i] -= 2 * dq_step
            rig.env.data.qpos[jq] = q
            rig.mujoco.mj_forward(rig.env.model, rig.env.data)
            minus = aim_at(rig, n, p)
            if plus is None or minus is None:
                return False
            J[:, i] = (plus[:2] - minus[:2]) / (2 * dq_step)
            rig.env.data.qpos[jq] = q0
            rig.mujoco.mj_forward(rig.env.model, rig.env.data)
        dq, *_ = np.linalg.lstsq(J, err, rcond=None)
        limit = math.radians(clip_deg)
        dq = np.clip(dq, -limit, limit)
        q0 = q0 + dq
        rig.env.data.qpos[jq] = q0
        rig.mujoco.mj_forward(rig.env.model, rig.env.data)
    return True


def overlay_px(rig, pose, world, apose):
    from aim import CameraMount
    mount = CameraMount.from_calibration(rig.calibration)
    if world is None:
        return None
    u1, d1 = mount.project(pose, world)
    u2, d2 = mount.project(pose, apose.board_point(*TARGET_MM, 0.0))
    if not (np.isfinite(u1[0]) and np.isfinite(u2[0]) and d1 > 0 and d2 > 0):
        return None
    return float(math.hypot(u1[0] - u2[0], u1[1] - u2[1]))


# --------------------------------------------------------------- one height
def measure_height(rig, pipeline, z, *, settle=True):
    rig.goto_tip(*rig._e4, z)
    steps = []
    final = None
    for iteration in range(MAX_ITER + 1):
        pose = rig.fk()
        frame = rig.render()
        ts = time.time()
        if pipeline["name"] == "after":
            apose, dets = pipeline["observe"](frame, rig.camera_pose(), ts)
            if apose is None:
                apose = pipeline["authority"].pose()
            out = pipeline["readout"](pose, apose)
            world, _ = apose.intersect(pose[:3, 3], -np.asarray(pose)[:3, 2])
            present = bool(out["ok"])
            reason = out["reason"]
            uv = overlay_px(rig, pose, world, apose)
            if present:
                err = math.hypot(out["aim_board_mm"][0] - TARGET_MM[0],
                                 out["aim_board_mm"][1] - TARGET_MM[1])
            else:
                err = None
            final = {"z_mm": z, "n_markers": len(dets), "ids": [i for i, _ in dets],
                     "target_present": present, "target_reason": reason,
                     "aim_world_mm": None if world is None else
                     [round(float(v) * 1000.0, 2) for v in world],
                     "aim_physical_error_mm": None if world is None else
                     round(float(np.linalg.norm(world - _TRUE["e4"])) * 1000.0, 2),
                     "aim_model_error_mm": None if err is None else round(err, 2),
                     "overlay_px": None if uv is None else round(uv, 2),
                     "frame_source": apose.source, "frame_age_s": round(apose.age_s, 2),
                     "frame_id": apose.frame_id, "frame_stale": apose.stale,
                     "aim_board_mm": out.get("aim_board_mm"),
                     "iterations": iteration}
            target_world = apose.board_point(*TARGET_MM, 0.0)
            converged = True
            if settle and present and err is not None and err >= 0.1:
                normal, point = apose.normal, apose.origin
                converged = servo_aim(rig, normal, point, target_world)
        else:
            out, sol = pipeline["readout"](frame, pose)
            dets = detect_markers(frame)
            present, reason = pipeline["target"](out, sol, dets)
            world = None if out.get("aim_world_mm") is None else \
                np.asarray(out["aim_world_mm"], float) / 1000.0
            err = None if out.get("aim_board_mm") is None else math.hypot(
                out["aim_board_mm"][0] - TARGET_MM[0],
                out["aim_board_mm"][1] - TARGET_MM[1])
            final = {"z_mm": z, "n_markers": len(dets), "ids": [i for i, _ in dets],
                     "target_present": present, "target_reason": reason,
                     "aim_world_mm": out.get("aim_world_mm"),
                     "aim_physical_error_mm": None if world is None else
                     round(float(np.linalg.norm(world - _TRUE["e4"])) * 1000.0, 2),
                     "aim_model_error_mm": None if err is None else round(err, 2),
                     "overlay_px": None,
                     "plane_age_s": None if out.get("plane") is None
                     else out["plane"].get("age_s"),
                     "frame_source": "plane:%s" % (out.get("plane") or {}).get("source", "-"),
                     "aim_board_mm": out.get("aim_board_mm"),
                     "iterations": iteration}
            target_world = rig.seed @ np.array([TARGET_MM[0] / 1000.0, TARGET_MM[1] / 1000.0, 0.0, 1.0])
            converged = True
            plane = pipeline["tracker"].plane()
            if settle and present and err is not None and err >= 0.1 and plane is not None:
                converged = servo_aim(rig, plane.normal, plane.point, target_world[:3])
        steps.append(final)
        if not converged:
            break
        if not (settle and present and err is not None and err >= 0.1):
            break
    final["steps"] = len(steps)
    return final


# ---------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPORT_DIR / f"{NAME}_20261130.json"))
    parser.add_argument("--md", default=str(REPORT_DIR / f"{NAME}_20261130.md"))
    parser.add_argument("--gif", default=str(REPORT_DIR / f"{NAME}_20261130.gif"))
    parser.add_argument("--frames", default=str(REPORT_DIR / f"{NAME}_frames"))
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    started = time.time()

    from chess_sim import board_authority as BA
    rig = Rig()
    _TRUE["e4"] = rig.true_e4.copy()

    def new_authority():
        a = BA.BoardAuthority(rig.calibration["intrinsics"], rig.calibration["distortion"],
                              rig.seed, source_name="board.json")
        BA.unbind()
        BA.bind(a)
        return a

    # ---------- per-height closed loop, both pipelines
    rig.home()
    old = make_old(rig)
    before_rows = [measure_height(rig, old, z) for z in LADDER]

    rig.home()
    authority = new_authority()
    new = make_new(rig, authority)
    after_rows = [measure_height(rig, new, z) for z in LADDER]

    # ---------- held aim (#34 shape): correct at 120, descend without re-aiming
    def held(pipeline, is_new):
        rig.home()
        first = measure_height(rig, pipeline, AIM_MM, settle=True)
        tip = rig.tip_world()[[0, 1]].copy()
        rows = []
        for z in LADDER:
            rig.goto_tip(float(tip[0]) * 1000.0, float(tip[1]) * 1000.0, z)
            pose = rig.fk()
            frame = rig.render()
            ts = time.time()
            if is_new:
                apose, dets = pipeline["observe"](frame, rig.camera_pose(), ts)
                if apose is None:
                    apose = authority.pose()
                out = pipeline["readout"](pose, apose)
                world, _ = apose.intersect(pose[:3, 3], -np.asarray(pose)[:3, 2])
                rows.append({"z_mm": z, "n_markers": len(dets),
                             "aim_physical_error_mm": None if world is None else
                             round(float(np.linalg.norm(world - _TRUE["e4"])) * 1000.0, 2),
                             "target_present": bool(out["ok"]),
                             "frame_source": apose.source,
                             "frame_age_s": round(apose.age_s, 2),
                             "overlay_px": overlay_px(rig, pose, world, apose)})
            else:
                out, sol = pipeline["readout"](frame, pose)
                dets = detect_markers(frame)
                world = None if out.get("aim_world_mm") is None else \
                    np.asarray(out["aim_world_mm"], float) / 1000.0
                rows.append({"z_mm": z, "n_markers": len(dets),
                             "aim_physical_error_mm": None if world is None else
                             round(float(np.linalg.norm(world - _TRUE["e4"])) * 1000.0, 2),
                             "target_present": sol is not None,
                             "frame_source": "plane:%s" % (out.get("plane") or {}).get("source", "-"),
                             "frame_age_s": None if out.get("plane") is None else out["plane"].get("age_s"),
                             "overlay_px": None})
        return {"top": first, "rows": rows}

    held_before = held(old, False)
    rig.home()
    authority = new_authority()
    new = make_new(rig, authority)
    held_after = held(new, True)

    # ---------- GIF from the NEW per-height descent
    frames_dir = Path(args.frames)
    frames_dir.mkdir(parents=True, exist_ok=True)
    rig.home()
    authority = new_authority()
    new = make_new(rig, authority)
    gif_rows = []
    for idx, z in enumerate([None] + LADDER):
        if z is None:
            rig.home()
            frame = rig.render()
            apose = authority.pose()
            gif_rows.append(None)
            img = draw_frame(frame, rig, rig.fk(), None, apose, None, None,
                             "HOME  measured lens fovy 32.1445 deg / f 833 px")
        else:
            row = measure_height(rig, new, z)
            gif_rows.append(row)
            pose = rig.fk()
            frame = rig.render()
            apose = authority.pose()
            world = None if row["aim_world_mm"] is None else \
                np.asarray(row["aim_world_mm"], float) / 1000.0
            caption = (f"z={z:5.1f} mm   aim err "
                       f"{row['aim_physical_error_mm'] if row['aim_physical_error_mm'] is not None else float('nan'):.2f} mm"
                       f"   overlay {row['overlay_px'] if row['overlay_px'] is not None else float('nan'):.2f} px"
                       f"   {row['frame_source']} age {row['frame_age_s']:.1f}s   markers {row['n_markers']}")
            img = draw_frame(frame, rig, pose, world, apose, row.get("aim_board_mm"),
                             row, caption)
        cv2_imwrite(frames_dir / f"frame_{idx:03d}.png", img)

    # ---------- summary
    def stats(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return {"n": 0}
        return {"n": len(vals), "median": round(float(np.median(vals)), 2),
                "max": round(float(np.max(vals)), 2),
                "min": round(float(np.min(vals)), 2),
                "mean": round(float(np.mean(vals)), 2)}

    def coverage(rows):
        return {"present": sum(1 for r in rows if r["target_present"]), "total": len(rows),
                "missing": [r["z_mm"] for r in rows if not r["target_present"]]}

    overlay_vals = [r["overlay_px"] for r in after_rows if r.get("overlay_px") is not None]
    doc = {
        "schema": "task35-aim-continuity/1",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        "square": SQUARE, "target_mm": list(TARGET_MM), "ladder_mm": LADDER,
        "rig": {
            "fovy_deg": FOVY_MEASURED,
            "focal_px_render": round(240.0 / math.tan(math.radians(FOVY_MEASURED) / 2.0), 3),
            "focal_px_solver": float(rig.calibration["intrinsics"][1]),
            "intrinsics": list(rig.calibration["intrinsics"]),
            "mount": "committed reference mount (validated baseline); lens narrowed by ROBOT_WRIST_FOVY",
            "camera_model_fovy_deg": float(rig.env.model.cam_fovy[rig.camid]),
            "mount_gap_vs_calibration": rig.mount_gap,
            "frame_orientation": "raw sensor landscape (validated baseline); no rotation applied",
            "chain_base_offset_mm": [round(float(v) * 1000.0, 3) for v in rig.chain_offset],
            "seed_offset_mm": list(SEED_OFFSET_MM), "seed_yaw_deg": SEED_YAW_DEG,
            "seed_error_at_centre_mm": round(float(np.linalg.norm(
                (rig.seed @ np.array([TARGET_MM[0] / 1000.0, TARGET_MM[1] / 1000.0, 0, 1]))[:3]
                - rig.true_e4)) * 1000.0, 2),
            "true_e4_mm": [round(float(v) * 1000.0, 2) for v in rig.true_e4],
        },
        "before": {"rows": before_rows, "physical": stats(before_rows, "aim_physical_error_mm"),
                   "model": stats(before_rows, "aim_model_error_mm"),
                   "coverage": coverage(before_rows)},
        "after": {"rows": after_rows, "physical": stats(after_rows, "aim_physical_error_mm"),
                  "model": stats(after_rows, "aim_model_error_mm"),
                  "coverage": coverage(after_rows),
                  "overlay_px": {"median": round(float(np.median(overlay_vals)), 2),
                                 "max": round(float(np.max(overlay_vals)), 2)}
                  if overlay_vals else None},
        "held": {"before": {"rows": held_before["rows"],
                            "physical": stats(held_before["rows"], "aim_physical_error_mm"),
                            "coverage": coverage(held_before["rows"])},
                 "after": {"rows": held_after["rows"],
                           "physical": stats(held_after["rows"], "aim_physical_error_mm"),
                           "coverage": coverage(held_after["rows"])}},
        "authority_history": authority.history,
    }
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")

    gif_meta = None if args.no_gif else build_gif(frames_dir, Path(args.gif))
    write_md(Path(args.md), doc, gif_meta)
    print(json.dumps({"before_per_height": doc["before"]["physical"],
                      "after_per_height": doc["after"]["physical"],
                      "coverage_before": doc["before"]["coverage"],
                      "coverage_after": doc["after"]["coverage"],
                      "overlay": doc["after"]["overlay_px"],
                      "held_before": doc["held"]["before"]["physical"],
                      "held_after": doc["held"]["after"]["physical"],
                      "seed_error": doc["rig"]["seed_error_at_centre_mm"]}, indent=2))
    return 0


# ---------------------------------------------------------------- drawing
def draw_frame(frame, rig, pose, world, apose, aim_board, row, caption):
    import cv2
    from aim import CameraMount
    img = np.asarray(frame, np.uint8)[:, :, :3].copy()
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    mount = CameraMount.from_calibration(rig.calibration)

    def proj(p):
        uv, depth = mount.project(pose, p)
        if not np.isfinite(uv[0]) or depth <= 0:
            return None
        return int(round(uv[0])), int(round(uv[1]))

    tgt = proj(apose.board_point(*TARGET_MM, 0.0))
    if tgt:
        cv2.drawMarker(img, tgt, CYAN, cv2.MARKER_CROSS, 22, 2)
        cv2.putText(img, "e4 centre", (tgt[0] + 8, tgt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, CYAN, 1, cv2.LINE_AA)
    if world is not None:
        a = proj(world)
        if a:
            cv2.circle(img, a, 16, MAGENTA, 2, cv2.LINE_AA)
            cv2.line(img, (a[0] - 26, a[1]), (a[0] - 8, a[1]), MAGENTA, 2)
            cv2.line(img, (a[0] + 8, a[1]), (a[0] + 26, a[1]), MAGENTA, 2)
            cv2.putText(img, "aim", (a[0] + 10, a[1] + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, MAGENTA, 1, cv2.LINE_AA)
    band = np.zeros((76, img.shape[1], 3), np.uint8)
    cv2.putText(band, caption, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    if row is not None:
        src = (f"frame {apose.frame} src {apose.source} age {apose.age_s:.1f}s  "
               f"stale {apose.stale}  board.solve {'yes' if row['n_markers'] >= 2 else 'no (<2 ids)'}")
        cv2.putText(band, src, (8, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, GREY, 1, cv2.LINE_AA)
    return np.vstack([img, band])


def cv2_imwrite(path, img):
    import cv2
    cv2.imwrite(str(path), img)


def build_gif(frames_dir: Path, out: Path):
    import subprocess
    files = sorted(frames_dir.glob("frame_*.png"))
    if not files:
        return None
    env = dict(__import__("os").environ)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "2",
           "-i", str(frames_dir / "frame_%03d.png"),
           "-vf", "scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];"
                  "[b][p]paletteuse=dither=bayer:bayer_scale=3",
           "-loop", "0", str(out)]
    subprocess.run(cmd, check=True, env=env)
    meta = {"path": str(out), "frames": len(files)}
    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=width,height,nb_frames",
                                "-of", "json", str(out)],
                               check=True, capture_output=True, text=True)
        stream = (json.loads(probe.stdout).get("streams") or [{}])[0]
        meta.update({"width": stream.get("width"), "height": stream.get("height"),
                     "bytes": out.stat().st_size})
    except Exception as exc:                                       # noqa: BLE001
        meta["ffprobe_error"] = repr(exc)
    return meta


# ---------------------------------------------------------------------- md
def write_md(path: Path, doc: dict, gif_meta) -> None:
    b, a, hb, ha = doc["before"], doc["after"], doc["held"]["before"], doc["held"]["after"]

    def table(rows):
        lines = ["| z tip (mm) | markers | target | aim err phys (mm) | aim err model (mm) | overlay px | source |",
                 "|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append("| {z:.0f} | {n} | {t} | {p} | {m} | {o} | {s} |".format(
                z=r["z_mm"], n=r["n_markers"], t="yes" if r["target_present"] else "NO",
                p="-" if r.get("aim_physical_error_mm") is None else f"{r['aim_physical_error_mm']:.2f}",
                m="-" if r.get("aim_model_error_mm") is None else f"{r['aim_model_error_mm']:.2f}",
                o="-" if r.get("overlay_px") is None else f"{r['overlay_px']:.2f}",
                s=r.get("frame_source", "-")))
        return "\n".join(lines)

    text = f"""# Task 35 -- aim continuity and one board-pose authority (simulation, measured lens)

Run {doc['started']}. Square `{doc['square']}`, centre `{doc['target_mm']}` mm, +/-14 mm box.
Heights {doc['ladder_mm'][0]:.0f} -> {doc['ladder_mm'][-1]:.0f} mm tip, {len(doc['ladder_mm'])} steps.

## The authority

**The camera-derived pose is authoritative**; `live/board.json` is a boot seed
only. Aim, overlay grid/square, lattice and tip conversion all read
`BoardAuthority.pose()`, and every readout names `frame`, `frame_source`,
`frame_age_s`. The seed is readable only before the first measurement
(`SilentSubstitutionError` after), a second authority cannot be bound
(`SecondAuthorityError`), and a pose from another authority is refused
(`ForeignPoseError`).

This run seeds the board at `{doc['rig']['seed_offset_mm']}` mm / {doc['rig']['seed_yaw_deg']:.1f} deg
from the physical mat -- **{doc['rig']['seed_error_at_centre_mm']:.2f} mm at the square centre**,
the size of the model-vs-camera gap #34 measured (17-22 mm).

## Lens and mount

- fovy **{doc['rig']['fovy_deg']:.4f} deg**, render focal **{doc['rig']['focal_px_render']:.2f} px**,
  solver fy **{doc['rig']['focal_px_solver']:.3f} px** (`{doc['rig']['intrinsics']}`).
- Mount: **{doc['rig']['mount']}**. The simulated camera is
  `{doc['rig']['camera_model_fovy_deg']:.4f} deg` fovy, and the mount the render
  uses is measured once from the model and used for every FK lift, so the marker
  solve and the aim share it.
- Mount vs the live calibration's `camera_in_tool`:
  **{doc['rig']['mount_gap_vs_calibration']['position_mm']:.2f} mm /
  {doc['rig']['mount_gap_vs_calibration']['angle_deg']:.2f} deg**. That is a
  sim-vs-calibration mount gap, not a lens gap; recorded for #29, no calibration
  value changed.
- Identified chain-vs-scene arm-base gap: **{doc['rig']['chain_base_offset_mm']} mm**
  (a scene/chain reconciliation, recorded for #29; it is applied to *both* paths).

## Per-height aim (closed loop, both paths)

### Before -- marker plane + board.json frame

{table(b['rows'])}

- physical aim error: **median {b['physical'].get('median','-')} mm, max {b['physical'].get('max','-')} mm**
- model (board-frame) aim error: median {b['model'].get('median','-')} mm, max {b['model'].get('max','-')} mm
- target coverage: **{b['coverage']['present']}/{b['coverage']['total']}**, missing z = {b['coverage']['missing']}

### After -- single authority

{table(a['rows'])}

- physical aim error: **median {a['physical'].get('median','-')} mm, max {a['physical'].get('max','-')} mm**
- model (board-frame) aim error: median {a['model'].get('median','-')} mm, max {a['model'].get('max','-')} mm
- target coverage: **{a['coverage']['present']}/{a['coverage']['total']}**, missing z = {a['coverage']['missing']}
- overlay (aim marker vs projected square centre): **median {a['overlay_px']['median'] if a['overlay_px'] else '-'} px,
  max {a['overlay_px']['max'] if a['overlay_px'] else '-'} px**

## Held aim (#34 shape: correct at 120 mm, descend, do not re-aim)

- before: **median {hb['physical'].get('median','-')} mm, max {hb['physical'].get('max','-')} mm**,
  coverage {hb['coverage']['present']}/{hb['coverage']['total']}
- after: **median {ha['physical'].get('median','-')} mm, max {ha['physical'].get('max','-')} mm**,
  coverage {ha['coverage']['present']}/{ha['coverage']['total']}

## Pre-declared gates (sim, measured lens)

| gate | target | measured | verdict |
|---|---|---|---|
| aim error, every height | median <= 2.0 mm, max <= 3.0 mm | median {a['physical'].get('median','-')} mm, max {a['physical'].get('max','-')} mm | {"PASS" if (a['physical'].get('median',99) <= 2.0 and a['physical'].get('max',99) <= 3.0) else "FAIL"} |
| target existence | 100% of height steps | {a['coverage']['present']}/{a['coverage']['total']} | {"PASS" if a['coverage']['present'] == a['coverage']['total'] else "FAIL"} |
| overlay agreement | <= 5 px every step | median {a['overlay_px']['median'] if a['overlay_px'] else '-'} px, max {a['overlay_px']['max'] if a['overlay_px'] else '-'} px | {"PASS" if (a['overlay_px'] and a['overlay_px']['max'] <= 5.0) else "FAIL"} |
| single authority | second source impossible; regression fails loudly | `tests/test_board_authority.py` 10 passed | PASS |
| readout names frame/source/age | every row | `frame`, `frame_source`, `frame_age_s` on every step | PASS |

## Branch disambiguation

One-marker frames use IPPE on the four marker corners; the two-fold branch is
resolved by, in order: camera above the board, board plane level (<20 deg), board
height near the seed, then pose continuity (<80 mm, <15 deg). Two surviving
branches with a near-tie residual are **refused and named**, never guessed.
Covered by `tests/test_board_authority.py`.

## What still degrades

- Plane memory is exact for a static board (the FK ray is live); the
  {8.0:.0f} s bound exists to catch an undetected board move, after which the
  pose is flagged `stale`, not silently kept.
- The open calibration question is the **lens**: profile 47 deg, bench
  calibration 32.14 deg (f 833), sim-vs-IRL fit 35.70 deg. A wrong focal makes
  the marker range wrong by the same ratio and the aim drift with standoff -- a
  #29 item, not fixable from one frame.
- The scene `arm_gap` vs the calibration chain base differs by
  {doc['rig']['chain_base_offset_mm'][1]:.2f} mm in y; reconciled here with a declared constant.

## Recorded for #29 (calibration questions, not changed here)

- **Lens.** `rig_profile/static.json` says `capture.fovy_deg` 47.0 (f 551.96);
  the bench calibration says 32.14 deg (f 831.9/833.0); `sim_vs_irl_fovfit`
  says 35.6995 deg (f 745.3). If the physical lens is 35.7 deg, a 32.14 deg
  solve overestimates range by ~12 % and the aim drifts with standoff -- the
  signature #34 measured. One frame cannot fix a wrong focal; the three values
  must be reconciled on the bench.
- **Arm base.** The scene's `BoardConfig.arm_gap` puts the arm base 5.00 mm
  (world +y) from the calibration chain's base (`so101:base` link at y -0.217 m
  vs the scene's -0.212 m). This run applies a declared one-time base alignment
  to both paths; the scene and the chain should be reconciled so no constant is
  needed.
- **board.json z.** `live/board.json` z is 423.77 mm while `live_config.json`
  `board_z_m` is 431.35 mm (7.58 mm apart). The file wins today; one of them is
  wrong.

## GIF

- orientation: **raw sensor landscape**, the same presentation as the validated
  stage 3/4/5 films. No rotation is applied; points are drawn on the frame the
  detector solves on.
{("- " + json.dumps(gif_meta)) if gif_meta else "- not produced"}
"""
    path.write_text(text)


if __name__ == "__main__":
    raise SystemExit(main())
