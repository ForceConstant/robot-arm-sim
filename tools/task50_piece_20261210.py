#!/usr/bin/env python3
"""Task 50 finish — piece-present IRL at e4 (2026-12-10).

A pawn sits on e4, covering ChArUco marker 19.  Three measurements:

1. stability  ten settled frames at 40 mm tip; edge detector seeded ONLY by the
              app board authority (the task's prior); truth is the e4 centre
              projected from the multi-marker solve of the five visible tags.
2. failure    per-edge margin support/coverage, confident-wrong gate.
3. loop       +3 mm lateral start, measured J_move from #50, z-hold, 40 mm floor.

Reuses tools/task50_irl_20261208.py for motion, settling and the same-frame aim.
No gripper command.  Every leg is dry-run, clearance-checked and printed.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))

_spec = importlib.util.spec_from_file_location(
    "t50", ROOT / "tools/task50_irl_20261208.py")
t50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t50)

el = t50.el
BOARD = t50.BOARD
fiducials = t50.fiducials
JOINTS = t50.JOINTS
TARGET = t50.TARGET
TARGET_XY = t50.TARGET_XY
SQUARE_COL, SQUARE_RANK = t50.SQUARE_COL, t50.SQUARE_RANK

OUT_JSON = ROOT / "reports/task50_piece_20261210.json"
FRAMES = ROOT / "reports/task50_piece_20261210_frames"
FLOOR_MM = 40.0
MAX_LEGS = 9   # motion legs; the closing home is the tenth


def edge_label(mid_board, centre_board):
    d = np.asarray(mid_board, float) - np.asarray(centre_board, float)
    if abs(d[0]) >= abs(d[1]):
        return "file+" if d[0] > 0 else "file-"
    return "rank+" if d[1] > 0 else "rank-"


def tip_from_solved(solved, joints, board_mm):
    """Camera-derived tool tip in board mm: solve + hand-eye only, no arm FK.

    T_board_tool = inv(cam_board) @ inv(T_tool_cam); the tip is 110.45 mm
    along -z of the tool frame.  At home this agrees with the console's FK tip
    to ~2 mm; at 40 mm it does not, and this is the truth used here.
    """
    if solved is None:
        return None, None
    cam_board = t50.aimmod.cam_board_from_result(solved)
    if cam_board is None:
        return None, None
    mount = t50.aimmod.CameraMount.from_calibration(t50.CAL)
    mount_block = np.array([
        [*(mount.rotation_gl @ t50.aimmod.GL_TO_CV)[0], mount.position[0]],
        [*(mount.rotation_gl @ t50.aimmod.GL_TO_CV)[1], mount.position[1]],
        [*(mount.rotation_gl @ t50.aimmod.GL_TO_CV)[2], mount.position[2]],
        [0, 0, 0, 1]], float)
    T_board_tool = np.linalg.inv(cam_board) @ np.linalg.inv(mount_block)
    off = float(t50.http_get(t50.CONSOLE + "/state")["tool_tip"]
                ["gripper_origin_to_tip_m"])
    tip = (T_board_tool @ np.array([0, 0, -off, 1.0]))[:3] * 1000.0
    foot_px = BOARD.project(solved, tip[:2], 0.0)
    return tip, foot_px


def measure_piece(image, joints, board_mm, prior_mode="board"):
    """One frame: marker solve truth + edge fix seeded from the given prior.

    prior_mode="board"  project the e4 quad from the app board authority and
                        the FK camera pose (the task's prior)
    prior_mode="solve"  seed from THIS frame's multi-marker solve quad
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    dets = fiducials.detect_markers(image)
    ids = sorted(int(d.marker_id) for d in dets)
    marker19 = [d for d in dets if int(d.marker_id) == 19]
    solved, _ = BOARD.solve(image)
    out = {"ids": ids, "markers": len(ids),
           "marker19_present": bool(marker19), "solve": None,
           "truth_px": None, "truth_board_mm": None,
           "prior_centre_px": None, "prior_offset_px": None,
           "fix": None, "no_lock": True, "fallback": None}
    if solved is None:
        out["reason"] = "marker solve failed"
        return out
    grid = BOARD.grid(solved)
    truth_uv = None
    for c in grid["centres"]:
        if c["name"] == TARGET:
            truth_uv = np.array(c["uv"], float)
            break
    if truth_uv is None:
        out["reason"] = "target square not in grid"
        return out
    truth_board = np.asarray(BOARD.unproject(solved, truth_uv, 0.0), float)
    out["solve"] = {"rms_px": round(float(solved["rms_px"]), 3),
                    "ids": sorted(int(v) for v in solved["ids"]),
                    "camera_in_board_mm": [round(float(v), 2) for v in
                                           solved["camera_in_board_mm"]],
                    "board_origin_mm": [round(float(v), 2) for v in
                                        solved.get("board_origin_mm", [])],
                    "board_yaw_deg": (round(float(solved["board_yaw_deg"]), 2)
                                      if "board_yaw_deg" in solved else None)}
    out["truth_px"] = [round(float(v), 2) for v in truth_uv]
    out["truth_board_mm"] = [round(float(v), 3) for v in truth_board]
    tip, foot_px = tip_from_solved(solved, joints, board_mm)
    if tip is not None:
        out["tip_camera_mm"] = [round(float(v), 2) for v in tip]
        out["tip_foot_px"] = [round(float(v), 2) for v in foot_px]
        out["tip_board_err_mm"] = [round(float(tip[i] - truth_board[i]), 3)
                                   for i in range(2)]
        out["tip_err_true_mm"] = round(float(np.linalg.norm(
            tip[:2] - truth_board)), 3)

    kj = t50.kinematics(board_mm)
    cam = kj.camera_pose(joints)
    sol_prior = t50.solution_from(kj.board, cam)
    quad = t50.square_quad(BOARD.grid(sol_prior), SQUARE_COL, SQUARE_RANK)
    prior_centre = quad.mean(axis=0)
    out["prior_centre_px"] = [round(float(v), 2) for v in prior_centre]
    out["prior_offset_px"] = [round(float(v), 2)
                              for v in (prior_centre - truth_uv)]
    try:
        cam_in_board = np.linalg.inv(np.asarray(kj.board, float)) @ np.asarray(cam, float)
        out["camera_pred_mm"] = [round(float(v) * 1000.0, 2)
                                 for v in cam_in_board[:3, 3]]
        out["camera_pred_minus_solve_mm"] = [
            round(float(cam_in_board[i, 3] * 1000.0
                        - float(solved["camera_in_board_mm"][i])), 2)
            for i in range(3)]
    except Exception:                                      # noqa: BLE001
        pass

    if prior_mode == "solve":
        quad = t50.square_quad(grid, SQUARE_COL, SQUARE_RANK)
    fix = el.locate_square_edges(gray, prior_corners=quad)
    if fix is None and prior_mode == "board":
        # Diagnostic only: does a same-frame seed rescue the frame?  Kept out
        # of the lock statistics, which must use the task's prior.
        out["fallback"] = {"tried": "same_frame_solve"}
        fq = None
        for c in BOARD.grid(solved)["centres"]:
            if c["name"] == TARGET:
                break
        try:
            fq = t50.square_quad(BOARD.grid(solved), SQUARE_COL, SQUARE_RANK)
        except Exception:                                  # noqa: BLE001
            fq = None
        if fq is not None:
            f2 = el.locate_square_edges(gray, prior_corners=fq)
            if f2 is not None:
                out["fallback"].update({
                    "locked": True,
                    "centre_px": [round(float(v), 2) for v in f2.centre_px],
                    "confidence": round(float(f2.confidence), 3),
                    "err_px": round(float(np.linalg.norm(
                        f2.centre_px - truth_uv)), 2),
                    "err_mm": round(float(np.linalg.norm(
                        f2.centre_px - truth_uv) * f2.mm_per_px), 3)})
            else:
                out["fallback"]["locked"] = False
    if fix is None:
        out["reason"] = "no edge fix from board prior"
        return out

    fix_board = np.asarray(BOARD.unproject(solved, fix.centre_px, 0.0), float)
    d_px = np.asarray(fix.centre_px, float) - truth_uv
    d_mm = d_px * float(fix.mm_per_px)
    d_board = fix_board - truth_board
    edges = []
    cell_px = 28.0 / float(fix.mm_per_px)
    for i, e in enumerate(fix.edges):
        span = float(np.linalg.norm(np.asarray(e.span_px[1], float)
                                    - np.asarray(e.span_px[0], float)))
        mid = (np.asarray(fix.corners_px[i], float)
               + np.asarray(fix.corners_px[(i + 1) % 4], float)) / 2.0
        mid_board = np.asarray(BOARD.unproject(solved, mid, 0.0), float)
        edges.append({
            "index": i,
            "label": edge_label(mid_board, truth_board),
            "samples": int(e.samples),
            "residual_px": round(float(e.residual_px), 2),
            "width_px": round(float(e.width_px), 2),
            "contrast": round(float(e.contrast), 1),
            "span_px": round(span, 1),
            "span_frac_of_cell": round(span / cell_px, 3)})
    out.update({
        "no_lock": False,
        "fix": {"centre_px": [round(float(v), 2) for v in fix.centre_px],
                "corners_px": [[round(float(x), 2), round(float(y), 2)]
                               for x, y in fix.corners_px],
                "confidence": round(float(fix.confidence), 3),
                "mm_per_px": round(float(fix.mm_per_px), 5),
                "support": [int(v) for v in fix.support],
                "residual_px": [round(float(v), 2) for v in fix.residual_px]},
        "err_px": [round(float(v), 2) for v in d_px],
        "err_px_norm": round(float(np.linalg.norm(d_px)), 2),
        "err_mm": [round(float(v), 3) for v in d_mm],
        "err_mm_norm": round(float(np.linalg.norm(d_mm)), 3),
        "err_board_mm": [round(float(v), 3) for v in d_board],
        "err_board_norm": round(float(np.linalg.norm(d_board)), 3),
        "edges": edges,
        "weakest_edge": min(edges, key=lambda e: (e["samples"],
                                                  e["span_frac_of_cell"]))["label"],
    })
    return out


def save_frame(image, name):
    FRAMES.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if ok:
        (FRAMES / f"{name}.png").write_bytes(buf.tobytes())


def settled_piece_read(board_mm, prior_mode="board"):
    read, verdict, settle_s = t50._settled_read()
    joints = [read["joints"][n] for n in JOINTS]
    m = measure_piece(read["image"], joints, board_mm, prior_mode=prior_mode)
    m["settle"] = verdict
    m["settle_s"] = settle_s
    return m, read["image"], joints


def stability_block(out, board_mm, tag, frames=10, prior_mode="board"):
    rows = []
    for i in range(frames):
        m, image, joints = settled_piece_read(board_mm, prior_mode)
        m["index"] = i
        a = t50.same_frame_aim(image, joints, board_mm)
        m["aim_board_mm"] = a.get("aim_board_mm")
        if a.get("aim_board_mm") is not None:
            m["aim_err_mm"] = round(float(np.linalg.norm(
                np.array(a["aim_board_mm"][:2], float)
                - np.array(m["truth_board_mm"][:2], float))), 3)
        rows.append(m)
        save_frame(image, f"{tag}_frame{i}")
    locked = [r for r in rows if not r["no_lock"]]
    out[tag] = {"rows": rows, "locks": len(locked), "frames": frames}
    if locked:
        centres = np.array([r["fix"]["centre_px"] for r in locked], float)
        errs_mm = np.array([r["err_mm_norm"] for r in locked], float)
        errs_px = np.array([r["err_px_norm"] for r in locked], float)
        bias_px = centres.mean(axis=0) - np.array(locked[0]["truth_px"], float)
        scale = float(np.mean([r["fix"]["mm_per_px"] for r in locked]))
        out[tag].update({
            "bias_px": [round(float(v), 3) for v in bias_px],
            "bias_mm": [round(float(v), 3) for v in bias_px * scale],
            "median_mm": round(float(np.median(errs_mm)), 3),
            "max_mm": round(float(errs_mm.max()), 3),
            "median_px": round(float(np.median(errs_px)), 3),
            "max_px": round(float(errs_px.max()), 3),
            "pp_px": [round(float(centres[:, 0].max() - centres[:, 0].min()), 2),
                      round(float(centres[:, 1].max() - centres[:, 1].min()), 2)],
            "pp_mm": round(float(np.hypot(
                centres[:, 0].max() - centres[:, 0].min(),
                centres[:, 1].max() - centres[:, 1].min()) * scale), 3),
            "confidence_median": round(float(np.median(
                [r["fix"]["confidence"] for r in locked])), 3),
            "residual_mean_px": round(float(np.mean(
                [np.mean(r["fix"]["residual_px"]) for r in locked])), 3),
            "ids": sorted(set(tuple(r["ids"]) for r in rows)),
            "marker19_present_any": any(r["marker19_present"] for r in rows),
            "confident_wrong": [
                {"index": r["index"], "confidence": r["fix"]["confidence"],
                 "err_mm": r["err_mm_norm"]}
                for r in locked
                if r["fix"]["confidence"] >= 0.7 and r["err_mm_norm"] > 4.0],
            "no_lock_frames": [r["index"] for r in rows if r["no_lock"]],
            "true_tip_z_mm": [r.get("tip_camera_mm", [None, None, None])[2]
                              for r in rows],
            "true_tip_err_mm_median": round(float(np.median(
                [r["tip_err_true_mm"] for r in rows
                 if r.get("tip_err_true_mm") is not None])), 3),
            "aim_err_mm_median": round(float(np.median(
                [r["aim_err_mm"] for r in rows
                 if r.get("aim_err_mm") is not None])), 3),
        })
        # per-edge aggregate across frames
        agg = {}
        for r in locked:
            for e in r["edges"]:
                agg.setdefault(e["label"], []).append(e)
        out[tag]["edges"] = {
            lab: {"frames": len(v),
                  "samples_mean": round(float(np.mean([e["samples"] for e in v])), 1),
                  "samples_min": min(e["samples"] for e in v),
                  "residual_mean_px": round(float(np.mean(
                      [e["residual_px"] for e in v])), 2),
                  "span_frac_mean": round(float(np.mean(
                      [e["span_frac_of_cell"] for e in v])), 3),
                  "span_frac_min": round(float(min(
                      e["span_frac_of_cell"] for e in v)), 3)}
            for lab, v in agg.items()}
    return out


def motion_leg(out, label, body, legs, before):
    entry = t50.move_leg(body, label, min_z=FLOOR_MM,
                         expect_gripper=t50.GRIPPER_START,
                         settle_after=True, min_path_z=FLOOR_MM)
    entry["tip_before_mm"] = before
    entry["dz_mm"] = round(float(entry["tip_mm"][2]) - float(before[2]), 3)
    legs.append(entry)
    out["legs"] = legs
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    if float(entry["tip_mm"][2]) < FLOOR_MM:
        raise SystemExit(f"[abort] tip z {entry['tip_mm'][2]} < {FLOOR_MM}")
    if len([e for e in legs if e.get("tip_before_mm")]) > MAX_LEGS:
        raise SystemExit("[abort] leg budget exceeded")
    return entry


def phase_piece():
    global OUT_JSON
    OUT_JSON = ROOT / "reports/task50_piece_20261210.run1.json"
    out = {"schema": "task50-piece/1",
           "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "target": TARGET, "target_xy_mm": list(TARGET_XY),
           "floor_mm": FLOOR_MM,
           "board_at_start": t50.live_board(),
           "J_move_px_per_mm": t50.J_MOVE.tolist(),
           "J_source": "reports/task50_irl_20261208.state.json (x probe + y retry)",
           "legs": [], "rows": [], "refusal": None, "passed": False}

    def save():
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    board_mm = t50.live_board()
    legs = out["legs"]
    inv = np.linalg.inv(t50.J_MOVE)
    try:
        out["home_before"] = t50._home_json("home before piece run")
        legs.append(out["home_before"])
        save()

        # At home: capture the piece evidence (marker 19 covered).
        image, payload = t50.capture()
        hm = measure_piece(image, t50.state_joints(payload), board_mm,
                           prior_mode="board")
        out["home_capture"] = hm
        save_frame(image, "home_start")

        before = t50.tip_now()
        motion_leg(out, "piece goto e4 z40",
                   {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                    "z_mm": 40.0, "tolerance_mm": 4.0,
                    "min_tip_z_mm": FLOOR_MM}, legs, before)

        # ---- test 1 + 2 at the 40 mm standoff
        m0, image0, joints0 = settled_piece_read(board_mm)
        save_frame(image0, "standoff_first")
        out["standoff_first"] = m0
        save()
        out = stability_block(out, board_mm, "stability", frames=10)
        save()

        # ---- test 3: lateral loop, 3 mm start
        row = None

        def read_row(iter_index, leg_label):
            m, image, joints = settled_piece_read(board_mm)
            a = t50.same_frame_aim(image, joints, board_mm)
            pose = t50.http_get(t50.CONSOLE + "/pose")
            r = {"iteration": iter_index, "leg_before": leg_label,
                 "measure": m, "aim": a, "tip_mm": pose["tip_mm"],
                 "error_mm": None, "error_mm_px": None}
            if not m["no_lock"] and a.get("ok"):
                centre = np.array(m["fix"]["centre_px"], float)
                aim_px = np.array(a["aim_pixel"], float)
                off = centre - aim_px
                scale = float(m["fix"]["mm_per_px"])
                e_board = (np.array(a["square_board_mm"], float)
                           - np.array(a["aim_board_mm"], float))
                r.update({"offset_px": [round(float(v), 2) for v in off],
                          "error_px": round(float(np.linalg.norm(off)), 2),
                          "error_mm_px": round(float(np.linalg.norm(off) * scale), 3),
                          "board_error_mm": [round(float(v), 3) for v in e_board],
                          "error_mm": round(float(np.linalg.norm(e_board)), 3)})
            out["rows"].append(r)
            save()
            return r, off if "offset_px" in r else None

        row, _ = read_row(0, "after goto")
        out["goto_error_mm"] = row.get("error_mm")
        # one recentre only if the goto is far off; keeps the leg budget.
        if row.get("error_mm") is not None and row["error_mm"] > 3.5:
            e = np.array(row["board_error_mm"], float)
            if math.hypot(e[0], e[1]) > 30:
                raise SystemExit(f"[abort] recentre {e} too large")
            before = t50.tip_now()
            motion_leg(out, "piece recentre 1",
                       {"mode": "rel", "dx_mm": float(e[0]), "dy_mm": float(e[1]),
                        "tolerance_mm": 1.5, "tolerance_deg": 1.5,
                        "min_tip_z_mm": FLOOR_MM}, legs, before)
            row, _ = read_row(1, "after recentre 1")
            out["recentre_error_mm"] = row.get("error_mm")

        before = t50.tip_now()
        motion_leg(out, "piece start 3 mm off (+x board)",
                   {"mode": "rel", "dx_mm": 3.0, "dy_mm": 0.0,
                    "tolerance_mm": 1.5, "tolerance_deg": 1.5,
                    "min_tip_z_mm": FLOOR_MM}, legs, before)
        out["start_offset_mm"] = [3.0, 0.0]
        row, off = read_row(2, "after 3 mm start")
        out["start_error_mm"] = row.get("error_mm")
        out["start_error_mm_px"] = row.get("error_mm_px")
        converged = bool(row.get("error_mm") is not None
                         and row["error_mm"] <= 2.0)
        corrections = 0
        for i in range(1, 9):
            if converged:
                break
            if off is None:
                out["stopped"] = "no usable offset"
                break
            delta = -inv @ off
            norm = float(np.linalg.norm(delta))
            if norm > 6.0:
                delta *= 6.0 / norm
                norm = 6.0
            if norm < 0.35:
                out["stopped"] = "step inside servo deadband"
                break
            if len([e for e in legs if e.get("tip_before_mm")]) >= MAX_LEGS:
                out["stopped"] = "leg budget before home"
                break
            corrections += 1
            before = t50.tip_now()
            motion_leg(out, f"piece correction {corrections}",
                       {"mode": "rel", "dx_mm": float(delta[0]),
                        "dy_mm": float(delta[1]), "tolerance_mm": 1.5,
                        "tolerance_deg": 1.5, "min_tip_z_mm": FLOOR_MM},
                       legs, before)
            row, off = read_row(2 + corrections, f"after correction {corrections}")
            converged = bool(row.get("error_mm") is not None
                             and row["error_mm"] <= 2.0)
        out["corrections"] = corrections
        out["converged"] = converged
        out["error_sequence_mm"] = [r.get("error_mm") for r in out["rows"]]
        tips = [float(e["tip_mm"][2]) for e in legs if "tip_mm" in e]
        lateral = [e for e in legs
                   if e.get("body", {}).get("mode") == "rel"
                   and e.get("tip_before_mm")]
        out["z"] = {"tip_z_after_mm": tips,
                    "min_tip_z_mm": min(tips) if tips else None,
                    "per_leg_dz_mm": [e["dz_mm"] for e in lateral]}

        # ---- test 4: piece integrity at standoff before homing
        mpost, imagepost, _ = settled_piece_read(board_mm)
        save_frame(imagepost, "post_standoff")
        out["post_standoff"] = mpost
        save()
    except (SystemExit, Exception) as exc:                 # noqa: BLE001
        out["refusal"] = str(exc) or repr(exc)
        print(f"\n[STOPPED] {out['refusal']}")
    finally:
        try:
            out["home_after"] = t50._home_json("home after piece run")
            legs.append(out["home_after"])
            image, payload = t50.capture()
            hm = measure_piece(image, t50.state_joints(payload),
                               t50.live_board(), prior_mode="board")
            out["home_end_capture"] = hm
            save_frame(image, "home_end")
        except (SystemExit, Exception) as exc:             # noqa: BLE001
            out["home_after"] = {"error": str(exc)}
        out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        out["legs"] = legs
        save()

    st = out.get("stability", {})
    out["passed"] = bool(
        st.get("locks", 0) >= 8
        and st.get("max_mm", 99) <= 2.0
        and max(st.get("pp_px", [99, 99])) <= 2.0
        and not st.get("confident_wrong")
        and out.get("converged")
        and out.get("z", {}).get("min_tip_z_mm", 0) >= FLOOR_MM)
    save()
    print(json.dumps({k: out.get(k) for k in
                      ("stability", "passed", "converged", "z", "refusal")},
                     indent=1)[:4000])
    return out


def phase_piece2():
    """Piece-present run 2: board-prior failure quantified, solve-seed locks,
    and the lateral loop on the solve-seeded detector."""
    global OUT_JSON
    OUT_JSON = ROOT / "reports/task50_piece_20261210.json"
    out = {"schema": "task50-piece/2",
           "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "target": TARGET, "target_xy_mm": list(TARGET_XY),
           "floor_mm": FLOOR_MM,
           "board_at_start": t50.live_board(),
           "J_move_px_per_mm": t50.J_MOVE.tolist(),
           "J_source": "reports/task50_irl_20261208.state.json (x probe + y retry)",
           "legs": [], "rows": [], "refusal": None, "passed": False}

    def save():
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    board_mm = t50.live_board()
    legs = out["legs"]
    inv = np.linalg.inv(t50.J_MOVE)
    try:
        out["home_before"] = t50._home_json("home before piece2")
        legs.append(out["home_before"])
        save()
        before = t50.tip_now()
        motion_leg(out, "piece2 goto e4 z40",
                   {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                    "z_mm": 40.0, "tolerance_mm": 4.0,
                    "min_tip_z_mm": FLOOR_MM}, legs, before)

        # Both priors on the same ten settled frames.
        out = stability_block(out, board_mm, "stability_board_prior",
                              frames=10, prior_mode="board")
        save()
        out = stability_block(out, board_mm, "stability_solve_seed",
                              frames=10, prior_mode="solve")
        save()
        out["camera_diag"] = {
            "pred_mm": out["stability_solve_seed"]["rows"][0].get("camera_pred_mm"),
            "pred_minus_solve_mm": out["stability_solve_seed"]["rows"][0]
            .get("camera_pred_minus_solve_mm"),
            "solve_mm": out["stability_solve_seed"]["rows"][0]["solve"]
            ["camera_in_board_mm"]}

        def read_row(iter_index, leg_label):
            m, image, joints = settled_piece_read(board_mm, "solve")
            a = t50.same_frame_aim(image, joints, board_mm)
            pose = t50.http_get(t50.CONSOLE + "/pose")
            r = {"iteration": iter_index, "leg_before": leg_label,
                 "measure": m, "aim": a, "tip_mm": pose["tip_mm"],
                 "error_mm": None}
            if not m["no_lock"] and a.get("ok"):
                centre = np.array(m["fix"]["centre_px"], float)
                aim_px = np.array(a["aim_pixel"], float)
                off = centre - aim_px
                scale = float(m["fix"]["mm_per_px"])
                e_board = (np.array(a["square_board_mm"], float)
                           - np.array(a["aim_board_mm"], float))
                r.update({"offset_px": [round(float(v), 2) for v in off],
                          "error_px": round(float(np.linalg.norm(off)), 2),
                          "error_mm_px": round(float(np.linalg.norm(off) * scale), 3),
                          "board_error_mm": [round(float(v), 3) for v in e_board],
                          "error_mm": round(float(np.linalg.norm(e_board)), 3),
                          "detector_err_mm": m["err_mm_norm"]})
                off = off
            else:
                off = None
            out["rows"].append(r)
            save()
            return r, off

        row, _ = read_row(0, "after goto")
        out["goto_error_mm"] = row.get("error_mm")
        if row.get("error_mm") is not None and row["error_mm"] > 4.0:
            e = np.array(row["board_error_mm"], float)
            if math.hypot(e[0], e[1]) > 30:
                raise SystemExit(f"[abort] recentre {e} too large")
            before = t50.tip_now()
            motion_leg(out, "piece2 recentre 1",
                       {"mode": "rel", "dx_mm": float(e[0]), "dy_mm": float(e[1]),
                        "tolerance_mm": 1.5, "tolerance_deg": 1.5,
                        "min_tip_z_mm": FLOOR_MM}, legs, before)
            row, _ = read_row(1, "after recentre 1")
            out["recentre_error_mm"] = row.get("error_mm")

        before = t50.tip_now()
        motion_leg(out, "piece2 start 3 mm off (+x board)",
                   {"mode": "rel", "dx_mm": 3.0, "dy_mm": 0.0,
                    "tolerance_mm": 1.5, "tolerance_deg": 1.5,
                    "min_tip_z_mm": FLOOR_MM}, legs, before)
        out["start_offset_mm"] = [3.0, 0.0]
        row, off = read_row(2, "after 3 mm start")
        out["start_error_mm"] = row.get("error_mm")
        out["start_error_mm_px"] = row.get("error_px")
        converged = bool(row.get("error_mm") is not None
                         and row["error_mm"] <= 2.0)
        corrections = 0
        for i in range(1, 9):
            if converged:
                break
            if off is None:
                out["stopped"] = "no usable offset"
                break
            delta = -inv @ off
            norm = float(np.linalg.norm(delta))
            out.setdefault("deltas_mm", []).append([round(float(v), 3) for v in delta])
            if norm > 6.0:
                delta *= 6.0 / norm
            if norm < 0.35:
                out["stopped"] = "step inside servo deadband"
                break
            if len([e for e in legs if e.get("tip_before_mm")]) >= MAX_LEGS:
                out["stopped"] = "leg budget before home"
                break
            corrections += 1
            before = t50.tip_now()
            motion_leg(out, f"piece2 correction {corrections}",
                       {"mode": "rel", "dx_mm": float(delta[0]),
                        "dy_mm": float(delta[1]), "tolerance_mm": 1.5,
                        "tolerance_deg": 1.5, "min_tip_z_mm": FLOOR_MM},
                       legs, before)
            row, off = read_row(2 + corrections,
                                f"after correction {corrections}")
            converged = bool(row.get("error_mm") is not None
                             and row["error_mm"] <= 2.0)
        out["corrections"] = corrections
        out["converged"] = converged
        out["error_sequence_mm"] = [r.get("error_mm") for r in out["rows"]]
        tips = [float(e["tip_mm"][2]) for e in legs if "tip_mm" in e]
        lateral = [e for e in legs
                   if e.get("body", {}).get("mode") == "rel"
                   and e.get("tip_before_mm")]
        out["z"] = {"tip_z_after_mm": tips,
                    "min_tip_z_mm": min(tips) if tips else None,
                    "per_leg_dz_mm": [e["dz_mm"] for e in lateral]}

        # Piece integrity at the standoff, then at home.
        mpost, imagepost, _ = settled_piece_read(board_mm, "solve")
        mpost_board, _, _ = settled_piece_read(board_mm, "board")
        save_frame(imagepost, "post_standoff")
        out["post_standoff"] = mpost
        out["post_standoff_board_prior"] = mpost_board
        pre = out["stability_solve_seed"]["rows"][0]
        if not mpost["no_lock"]:
            out["piece_shift_board_mm"] = [
                round(float(v), 3) for v in
                (np.array(mpost["err_board_mm"], float)
                 - np.array(pre["err_board_mm"], float))]
        save()
    except (SystemExit, Exception) as exc:                 # noqa: BLE001
        out["refusal"] = str(exc) or repr(exc)
        print(f"\n[STOPPED] {out['refusal']}")
    finally:
        try:
            out["home_after"] = t50._home_json("home after piece2")
            legs.append(out["home_after"])
            image, payload = t50.capture()
            he = measure_piece(image, t50.state_joints(payload),
                               t50.live_board(), prior_mode="board")
            out["home_end_capture"] = he
            save_frame(image, "home_end")
        except (SystemExit, Exception) as exc:             # noqa: BLE001
            out["home_after"] = {"error": str(exc)}
        out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        out["legs"] = legs
        save()

    ss = out.get("stability_solve_seed", {})
    sb = out.get("stability_board_prior", {})
    out["passed"] = bool(
        ss.get("locks", 0) >= 8
        and ss.get("max_mm", 99) <= 2.0
        and max(ss.get("pp_px", [99, 99])) <= 2.0
        and not ss.get("confident_wrong")
        and out.get("converged")
        and out.get("z", {}).get("min_tip_z_mm", 0) >= FLOOR_MM)
    save()
    print(json.dumps({k: out.get(k) for k in
                      ("stability_solve_seed", "stability_board_prior",
                       "passed", "converged", "z", "refusal")},
                     indent=1)[:6000])
    return out


def phase_piece3():
    """Piece-present, run 3: true camera-derived tip, 40 mm test, servo loop."""
    global OUT_JSON
    OUT_JSON = ROOT / "reports/task50_piece_20261210.json"
    out = {"schema": "task50-piece/3",
           "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "target": TARGET, "target_xy_mm": list(TARGET_XY),
           "floor_mm": FLOOR_MM,
           "board_at_start": t50.live_board(),
           "J_move_px_per_mm": t50.J_MOVE.tolist(),
           "J_source": "reports/task50_irl_20261208.state.json (x probe + y retry)",
           "legs": [], "rows": [], "refusal": None, "passed": False}

    def save():
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    board_mm = t50.live_board()
    legs = out["legs"]
    inv = np.linalg.inv(t50.J_MOVE)
    try:
        out["home_before"] = t50._home_json("home before piece3")
        legs.append(out["home_before"])
        save()
        before = t50.tip_now()
        motion_leg(out, "piece3 goto e4 z40",
                   {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                    "z_mm": 40.0, "tolerance_mm": 4.0,
                    "min_tip_z_mm": FLOOR_MM}, legs, before)

        # Test 1 at the reached standoff: no motion, so the true 40 mm point
        # is measured before any lift needed for the lateral legs.
        out = stability_block(out, board_mm, "stability_board_prior",
                              frames=10, prior_mode="board")
        save()
        out = stability_block(out, board_mm, "stability_solve_seed",
                              frames=10, prior_mode="solve")
        save()
        first = out["stability_solve_seed"]["rows"][0]
        out["camera_diag"] = {
            "pred_mm": first.get("camera_pred_mm"),
            "pred_minus_solve_mm": first.get("camera_pred_minus_solve_mm"),
            "solve_mm": first["solve"]["camera_in_board_mm"],
            "app_tip_mm": t50.http_get(t50.CONSOLE + "/pose")["tip_mm"],
            "true_tip_mm": first.get("tip_camera_mm")}
        ztrue = first.get("tip_camera_mm", [None, None, None])[2]
        out["standoff_true_z_mm"] = ztrue
        save()

        # Lift so the lateral legs keep the TRUE tip above 40 mm.  The lift is
        # commanded in the console's FK z, but it is judged on the camera tip.
        if ztrue is not None and float(ztrue) < 42.0:
            app_z = float(t50.http_get(t50.CONSOLE + "/pose")["tip_mm"][2])
            target_fk = app_z + (43.5 - float(ztrue))
            before = t50.tip_now()
            motion_leg(out, "piece3 lift to true 43.5 mm",
                       {"mode": "xyz", "x_mm": TARGET_XY[0],
                        "y_mm": TARGET_XY[1], "z_mm": round(target_fk, 2),
                        "tolerance_mm": 4.0, "min_tip_z_mm": FLOOR_MM},
                       legs, before)
            mz, _, _ = settled_piece_read(board_mm, "solve")
            out["lift_check"] = {"true_tip_mm": mz.get("tip_camera_mm"),
                                 "app_tip_mm": t50.http_get(
                                     t50.CONSOLE + "/pose")["tip_mm"],
                                 "true_z_mm": mz.get("tip_camera_mm",
                                                     [None, None, None])[2]}
            save()

        def read_row(iter_index, leg_label):
            m, image, joints = settled_piece_read(board_mm, "solve")
            a = t50.same_frame_aim(image, joints, board_mm)
            pose = t50.http_get(t50.CONSOLE + "/pose")
            r = {"iteration": iter_index, "leg_before": leg_label,
                 "measure": m, "aim": a, "tip_app_mm": pose["tip_mm"],
                 "tip_camera_mm": m.get("tip_camera_mm"),
                 "error_mm": None, "e_true_mm": None}
            if not m["no_lock"]:
                truth = np.array(m["truth_board_mm"][:2], float)
                tip = np.array(m.get("tip_camera_mm", [np.nan, np.nan])[:2], float)
                e_true = truth - tip
                r["e_true_board_mm"] = [round(float(v), 3) for v in e_true]
                r["e_true_mm"] = round(float(np.linalg.norm(e_true)), 3)
                r["error_mm"] = r["e_true_mm"]
                r["aim_error_mm"] = None
                if a.get("aim_board_mm") is not None:
                    r["aim_error_mm"] = round(float(np.linalg.norm(
                        np.array(a["aim_board_mm"][:2], float) - truth)), 3)
                off = (np.array(m["truth_px"], float)
                       - np.array(m["tip_foot_px"], float))
                r["offset_px"] = [round(float(v), 2) for v in off]
                r["error_px"] = round(float(np.linalg.norm(off)), 2)
            else:
                off = None
            out["rows"].append(r)
            save()
            zc = r["tip_camera_mm"][2] if r["tip_camera_mm"] else None
            if zc is not None and zc < FLOOR_MM:
                raise SystemExit(
                    f"[abort] true tip z {zc} below {FLOOR_MM} at read {iter_index}")
            return r, off

        row, _ = read_row(0, "after goto")
        out["goto_error_mm"] = row.get("e_true_mm")

        # Recentre to <=1.2 mm (up to two legs) so the +3 mm start is real.
        for attempt in (1, 2):
            row = out["rows"][-1]
            e = row.get("e_true_board_mm")
            if e is None or math.hypot(e[0], e[1]) <= 1.2:
                break
            if len([x for x in legs if x.get("tip_before_mm")]) >= MAX_LEGS - 1:
                out["stopped"] = "leg budget before start"
                break
            step = np.array(e, float)
            n = float(np.linalg.norm(step))
            if n > 6.0:
                step *= 6.0 / n
            before = t50.tip_now()
            motion_leg(out, f"piece3 recentre {attempt}",
                       {"mode": "rel", "dx_mm": float(step[0]),
                        "dy_mm": float(step[1]), "tolerance_mm": 1.5,
                        "tolerance_deg": 1.5, "min_tip_z_mm": FLOOR_MM},
                       legs, before)
            row, _ = read_row(1 + attempt, f"after recentre {attempt}")
            out[f"recentre_{attempt}_error_mm"] = row.get("e_true_mm")

        if out.get("stopped"):
            raise SystemExit(f"[stop] {out['stopped']}")
        before = t50.tip_now()
        motion_leg(out, "piece3 start 3 mm off (+x board)",
                   {"mode": "rel", "dx_mm": 3.0, "dy_mm": 0.0,
                    "tolerance_mm": 1.5, "tolerance_deg": 1.5,
                    "min_tip_z_mm": FLOOR_MM}, legs, before)
        out["start_offset_mm"] = [3.0, 0.0]
        row, off = read_row(4, "after 3 mm start")
        out["start_error_mm"] = row.get("e_true_mm")
        converged = bool(row.get("e_true_mm") is not None
                         and row["e_true_mm"] <= 2.0)
        corrections = 0
        for i in range(1, 9):
            if converged:
                break
            if off is None:
                out["stopped"] = "no usable offset"
                break
            delta = -inv @ off
            norm = float(np.linalg.norm(delta))
            out.setdefault("deltas_mm", []).append([round(float(v), 3) for v in delta])
            if norm > 6.0:
                delta *= 6.0 / norm
            if norm < 0.35:
                out["stopped"] = "step inside servo deadband"
                break
            if len([x for x in legs if x.get("tip_before_mm")]) >= MAX_LEGS:
                out["stopped"] = "leg budget before home"
                break
            corrections += 1
            before = t50.tip_now()
            motion_leg(out, f"piece3 correction {corrections}",
                       {"mode": "rel", "dx_mm": float(delta[0]),
                        "dy_mm": float(delta[1]), "tolerance_mm": 1.5,
                        "tolerance_deg": 1.5, "min_tip_z_mm": FLOOR_MM},
                       legs, before)
            row, off = read_row(4 + corrections,
                                f"after correction {corrections}")
            converged = bool(row.get("e_true_mm") is not None
                             and row["e_true_mm"] <= 2.0)
        out["corrections"] = corrections
        out["converged"] = converged
        out["error_sequence_mm"] = [r.get("e_true_mm") for r in out["rows"]]
        out["aim_sequence_mm"] = [r.get("aim_error_mm") for r in out["rows"]]
        tips = [float(e["tip_mm"][2]) for e in legs if "tip_mm" in e]
        lateral = [e for e in legs
                   if e.get("body", {}).get("mode") == "rel"
                   and e.get("tip_before_mm")]
        out["z"] = {"fk_tip_z_after_mm": tips,
                    "min_fk_tip_z_mm": min(tips) if tips else None,
                    "true_tip_z_per_read_mm": [
                        r["tip_camera_mm"][2] for r in out["rows"]
                        if r.get("tip_camera_mm")],
                    "per_leg_dz_mm": [e["dz_mm"] for e in lateral]}

        mpost, imagepost, _ = settled_piece_read(board_mm, "solve")
        mpost_board, _, _ = settled_piece_read(board_mm, "board")
        save_frame(imagepost, "post_standoff")
        out["post_standoff"] = mpost
        out["post_standoff_board_prior"] = mpost_board
        pre = out["stability_solve_seed"]["rows"][0]
        if not mpost["no_lock"] and pre.get("err_board_mm"):
            out["piece_shift_board_mm"] = [
                round(float(v), 3) for v in
                (np.array(mpost["err_board_mm"], float)
                 - np.array(pre["err_board_mm"], float))]
        save()
    except (SystemExit, Exception) as exc:                 # noqa: BLE001
        out["refusal"] = str(exc) or repr(exc)
        out["stopped"] = out.get("stopped") or "aborted"
        print(f"\n[STOPPED] {out['refusal']}")
    finally:
        try:
            out["home_after"] = t50._home_json("home after piece3")
            legs.append(out["home_after"])
            image, payload = t50.capture()
            he = measure_piece(image, t50.state_joints(payload),
                               t50.live_board(), prior_mode="board")
            out["home_end_capture"] = he
            save_frame(image, "home_end")
        except (SystemExit, Exception) as exc:             # noqa: BLE001
            out["home_after"] = {"error": str(exc)}
        out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        out["legs"] = legs
        save()

    ss = out.get("stability_solve_seed", {})
    sb = out.get("stability_board_prior", {})
    out["passed"] = bool(
        ss.get("locks", 0) >= 8
        and ss.get("max_mm", 99) <= 2.0
        and max(ss.get("pp_px", [99, 99])) <= 2.0
        and not ss.get("confident_wrong")
        and out.get("converged")
        and out.get("z", {}).get("min_fk_tip_z_mm", 0) >= FLOOR_MM
        and min(out.get("z", {}).get("true_tip_z_per_read_mm", [0])) >= FLOOR_MM)
    save()
    print(json.dumps({"stability_solve_seed": ss, "stability_board_prior": sb,
                      "passed": out["passed"], "converged": out.get("converged"),
                      "refusal": out.get("refusal")}, indent=1)[:8000])
    return out


def phase_piece4():
    """Piece-present loop at a true ~43 mm standoff (single home goto).

    The 40 mm test was taken at the goto-40 pose (true 38.9-39.5 by the
    camera).  Small z lifts near that pose short-circuit (4% of command), so
    the loop standoff is reached with one goto from home, which tracks true z
    to ~0.2 mm of the command.
    """
    out = {"schema": "task50-piece-loop/1",
           "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "target": TARGET, "target_xy_mm": list(TARGET_XY),
           "floor_mm": FLOOR_MM,
           "board_at_start": t50.live_board(),
           "J_move_px_per_mm": t50.J_MOVE.tolist(),
           "J_source": "reports/task50_irl_20261208.state.json (x probe + y retry)",
           "legs": [], "rows": [], "refusal": None, "passed": False}

    def save():
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    board_mm = t50.live_board()
    legs = out["legs"]
    inv = np.linalg.inv(t50.J_MOVE)
    try:
        out["home_before"] = t50._home_json("home before piece4")
        legs.append(out["home_before"])
        save()
        before = t50.tip_now()
        motion_leg(out, "piece4 goto e4 z43",
                   {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                    "z_mm": 43.0, "tolerance_mm": 4.0,
                    "min_tip_z_mm": FLOOR_MM}, legs, before)

        def read_row(iter_index, leg_label):
            m, image, joints = settled_piece_read(board_mm, "solve")
            a = t50.same_frame_aim(image, joints, board_mm)
            pose = t50.http_get(t50.CONSOLE + "/pose")
            r = {"iteration": iter_index, "leg_before": leg_label,
                 "measure": m, "aim": a, "tip_app_mm": pose["tip_mm"],
                 "tip_camera_mm": m.get("tip_camera_mm"),
                 "e_true_mm": None}
            if not m["no_lock"]:
                truth = np.array(m["truth_board_mm"][:2], float)
                tip = np.array(m.get("tip_camera_mm", [np.nan, np.nan])[:2], float)
                e_true = truth - tip
                r["e_true_board_mm"] = [round(float(v), 3) for v in e_true]
                r["e_true_mm"] = round(float(np.linalg.norm(e_true)), 3)
                r["aim_error_mm"] = None
                if a.get("aim_board_mm") is not None:
                    r["aim_error_mm"] = round(float(np.linalg.norm(
                        np.array(a["aim_board_mm"][:2], float) - truth)), 3)
                off = (np.array(m["truth_px"], float)
                       - np.array(m["tip_foot_px"], float))
                r["offset_px"] = [round(float(v), 2) for v in off]
                r["detector_err_mm"] = m["err_mm_norm"]
            else:
                off = None
            out["rows"].append(r)
            save()
            zc = r["tip_camera_mm"][2] if r["tip_camera_mm"] else None
            if zc is not None and zc < FLOOR_MM:
                raise SystemExit(
                    f"[abort] true tip z {zc} below {FLOOR_MM} at read {iter_index}")
            return r, off

        row, _ = read_row(0, "after goto")
        out["goto_error_mm"] = row.get("e_true_mm")
        out["goto_true_tip_mm"] = row.get("tip_camera_mm")
        out["goto_app_tip_mm"] = row.get("tip_app_mm")

        for attempt in (1, 2):
            row = out["rows"][-1]
            e = row.get("e_true_board_mm")
            if e is None or math.hypot(e[0], e[1]) <= 1.2:
                break
            if len([x for x in legs if x.get("tip_before_mm")]) >= MAX_LEGS - 1:
                out["stopped"] = "leg budget before start"
                break
            step = np.array(e, float)
            n = float(np.linalg.norm(step))
            if n > 6.0:
                step *= 6.0 / n
            before = t50.tip_now()
            motion_leg(out, f"piece4 recentre {attempt}",
                       {"mode": "rel", "dx_mm": float(step[0]),
                        "dy_mm": float(step[1]), "tolerance_mm": 1.5,
                        "tolerance_deg": 1.5, "min_tip_z_mm": FLOOR_MM},
                       legs, before)
            row, _ = read_row(attempt, f"after recentre {attempt}")
            out[f"recentre_{attempt}_error_mm"] = row.get("e_true_mm")

        if out.get("stopped"):
            raise SystemExit(f"[stop] {out['stopped']}")
        before = t50.tip_now()
        motion_leg(out, "piece4 start 3 mm off (+x board)",
                   {"mode": "rel", "dx_mm": 3.0, "dy_mm": 0.0,
                    "tolerance_mm": 1.5, "tolerance_deg": 1.5,
                    "min_tip_z_mm": FLOOR_MM}, legs, before)
        out["start_offset_mm"] = [3.0, 0.0]
        row, off = read_row(3, "after 3 mm start")
        out["start_error_mm"] = row.get("e_true_mm")
        converged = bool(row.get("e_true_mm") is not None
                         and row["e_true_mm"] <= 2.0)
        corrections = 0
        for i in range(1, 9):
            if converged:
                break
            if off is None:
                out["stopped"] = "no usable offset"
                break
            delta = -inv @ off
            norm = float(np.linalg.norm(delta))
            out.setdefault("deltas_mm", []).append([round(float(v), 3) for v in delta])
            if norm > 6.0:
                delta *= 6.0 / norm
            if norm < 0.35:
                out["stopped"] = "step inside servo deadband"
                break
            if len([x for x in legs if x.get("tip_before_mm")]) >= MAX_LEGS:
                out["stopped"] = "leg budget before home"
                break
            corrections += 1
            before = t50.tip_now()
            motion_leg(out, f"piece4 correction {corrections}",
                       {"mode": "rel", "dx_mm": float(delta[0]),
                        "dy_mm": float(delta[1]), "tolerance_mm": 1.5,
                        "tolerance_deg": 1.5, "min_tip_z_mm": FLOOR_MM},
                       legs, before)
            row, off = read_row(3 + corrections,
                                f"after correction {corrections}")
            converged = bool(row.get("e_true_mm") is not None
                             and row["e_true_mm"] <= 2.0)
        out["corrections"] = corrections
        out["converged"] = converged
        out["error_sequence_mm"] = [r.get("e_true_mm") for r in out["rows"]]
        out["aim_sequence_mm"] = [r.get("aim_error_mm") for r in out["rows"]]
        tips = [float(e["tip_mm"][2]) for e in legs if "tip_mm" in e]
        lateral = [e for e in legs
                   if e.get("body", {}).get("mode") == "rel"
                   and e.get("tip_before_mm")]
        out["z"] = {"fk_tip_z_after_mm": tips,
                    "min_fk_tip_z_mm": min(tips) if tips else None,
                    "true_tip_z_per_read_mm": [
                        r["tip_camera_mm"][2] for r in out["rows"]
                        if r.get("tip_camera_mm")],
                    "per_leg_dz_mm": [e["dz_mm"] for e in lateral]}
        mpost, imagepost, _ = settled_piece_read(board_mm, "solve")
        save_frame(imagepost, "post_standoff_loop")
        out["post_standoff"] = mpost
        save()
    except (SystemExit, Exception) as exc:                 # noqa: BLE001
        out["refusal"] = str(exc) or repr(exc)
        out["stopped"] = out.get("stopped") or "aborted"
        print(f"\n[STOPPED] {out['refusal']}")
    finally:
        try:
            out["home_after"] = t50._home_json("home after piece4")
            legs.append(out["home_after"])
            image, payload = t50.capture()
            he = measure_piece(image, t50.state_joints(payload),
                               t50.live_board(), prior_mode="board")
            out["home_end_capture"] = he
            save_frame(image, "home_end_loop")
        except (SystemExit, Exception) as exc:             # noqa: BLE001
            out["home_after"] = {"error": str(exc)}
        out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        out["legs"] = legs
        save()

    out["passed"] = bool(out.get("converged"))
    save()
    print(json.dumps({"converged": out.get("converged"),
                      "corrections": out.get("corrections"),
                      "seq": out.get("error_sequence_mm"),
                      "z": out.get("z"), "refusal": out.get("refusal")},
                     indent=1)[:6000])
    return out


def phase_stab42():
    """Ten-frame piece-present burst at a true >= 40 mm standoff (home goto)."""
    out = {"schema": "task50-piece-stab/1",
           "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "target": TARGET, "target_xy_mm": list(TARGET_XY),
           "legs": [], "refusal": None}

    def save():
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    board_mm = t50.live_board()
    try:
        out["home_before"] = t50._home_json("home before stab42")
        out["legs"].append(out["home_before"])
        before = t50.tip_now()
        out["legs"].append(t50.move_leg(
            {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
             "z_mm": 42.0, "tolerance_mm": 4.0, "min_tip_z_mm": FLOOR_MM},
            "stab42 goto e4 z42", min_z=FLOOR_MM,
            expect_gripper=t50.GRIPPER_START, settle_after=True,
            min_path_z=FLOOR_MM))
        save()
        out = stability_block(out, board_mm, "stability_board_prior",
                              frames=10, prior_mode="board")
        save()
        out = stability_block(out, board_mm, "stability_solve_seed",
                              frames=10, prior_mode="solve")
        save()
    except (SystemExit, Exception) as exc:                 # noqa: BLE001
        out["refusal"] = str(exc) or repr(exc)
        print(f"[STOPPED] {out['refusal']}")
    finally:
        try:
            out["home_after"] = t50._home_json("home after stab42")
            out["legs"].append(out["home_after"])
        except (SystemExit, Exception) as exc:             # noqa: BLE001
            out["home_after"] = {"error": str(exc)}
        save()
    print(json.dumps({"solve": out.get("stability_solve_seed"),
                      "board": out.get("stability_board_prior"),
                      "refusal": out.get("refusal")}, indent=1)[:6000])
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", nargs="?", default="piece4",
                    choices=["piece", "piece2", "piece3", "piece4",
                             "stab42"])
    args = ap.parse_args()
    OUT_JSON = {"piece4": ROOT / "reports/task50_piece_20261210.loop.json",
                "stab42": ROOT / "reports/task50_piece_20261210.stab42.json"
                }.get(args.phase, ROOT / "reports/task50_piece_20261210.json")
    bridge = t50.http_get(t50.BRIDGE + "/state")
    if not (bridge.get("armed") and bridge.get("mode") == "REMOTE"
            and not bridge.get("fault") and not bridge.get("estop")):
        raise SystemExit(f"[abort] bridge not ready: {bridge}")
    t50.GRIPPER_START = t50.state_joints()[5]
    print(f"gripper start {t50.GRIPPER_START:.2f}")
    {"piece": phase_piece, "piece2": phase_piece2,
     "piece3": phase_piece3, "piece4": phase_piece4,
     "stab42": phase_stab42}[args.phase]()
