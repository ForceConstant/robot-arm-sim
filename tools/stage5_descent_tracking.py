"""Stage 5 - descent tracking on the BC-250 simulator.

Brian, 2026-11-30: *"a test where it demonstrates going from home height to
pickup height and compares the actual sim height and calculated height from
grid"*.

Stage 4 proved the edge-lattice metrology at ONE pose per square (23/23, all
gates, worst h8 at -2.0 mm).  This stage walks the arm down and measures at
every step:

* Phase A - open-loop geometric ladder, six squares, clean + synthetic C270
  distortion.  Commanded tip z, true tip z, true camera height, grid estimate,
  error, FK, and the full lattice-integrity record at every step.
* Phase B - closed loop on the measured height: step down <= 6 mm, stop when the
  *estimated* tip height <= the square's pickup height, then report where the
  tip actually finished.

The logic that carries the verdicts (ladder, pitch-trend/index-slip detector,
stop rule, under-drive guard) lives in ``stage5_descent_tracking_common`` and is
unit tested without a renderer.  Geometry and the Stage-4 metrology are reused
verbatim from ``stage4_grid_metrology_common``; the worker, pose and FK helpers
are reused from ``stage3_1dof_height``.

Simulation only: no arm motion outside the simulator, no gripper, no /move and
no /scan on the live service.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import stage3_1dof_height as S3                    # noqa: E402  sim harness
import stage4_grid_metrology as S4                 # noqa: E402  annotate() reuse
import stage4_grid_metrology_common as G           # noqa: E402  the metrology
import stage5_metrology as M                       # noqa: E402  pitch selection
import stage5_descent_tracking_common as D         # noqa: E402  pure logic

CALIBRATION = ROOT / ".private" / "phase11d" / "calibration.json"

SQUARES = ("h8", "g8", "a1", "b2", "d4", "e4")
PIECE_OF = {"p": "pawn", "r": "rook", "n": "knight",
            "b": "bishop", "q": "queen", "k": "king"}

#: Top of the descent, tip height above the board.
#:
#: The arm's home pose sits at 261.2 mm tip (265.6 mm camera).  Reach was probed
#: before the run: no square can be posed above ~150 mm (h8) and the far rank
#: caps out at ~100 mm (g8), so a ladder from the true home pose would spend most
#: of its steps with the arm saturated against its limits - measuring nothing.
#: 113.3 mm tip puts the camera at ~199 mm above the face, which is the ~200 mm
#: top of the range the brief asks about, and five of six squares hit it with
#: < 1.5 mm IK error.  g8 physically cannot raise its camera above ~190 mm at
#: that rank; its IK miss is recorded per step and disclosed, never scored as
#: estimator error.  Probe output is reported in the .md.
TIP_TOP_MM = 113.3
N_STEPS = 14
MAX_STEP_MM = 6.0
MAX_DESCENT_STEPS = 80

#: A tip estimate outside this envelope cannot be a real tool height for this
#: experiment and is rejected with its value recorded (never silently kept).
PLAUSIBLE_TIP_MM = (-5.0, 200.0)

GATES = {
    "A1_coverage": "an estimate at every step of every square, both passes (0 failures)",
    "A2_accuracy": {"p95_mm": 2.0, "max_mm": 4.0},
    "A3_grasp_band": {"final_step_max_mm": 3.0},
    "A4_no_index_slip": "lattice pitch rises monotonically as height falls; a ~2x jump is an index slip",
    "B5_landing": {"n_within_1p5_of_6": 5, "worst_allowed_mm": 3.0},
    "B6_no_under_drive": {"max_below_target_mm": 2.0,
                          "aborts": "none other than a named detector failure"},
}

_STATE: dict = {}


def _init_worker(scene: str, constants: dict, dist, make_png: bool, framedir: str,
                 pitch_policy: str = "stage4_first"):
    S3._init_worker(scene, constants)
    _STATE.update(K=np.asarray(G.camera_matrix(), float),
                  dist=np.asarray(dist, float),
                  make_png=bool(make_png), framedir=framedir,
                  pitch_policy=pitch_policy)


# ------------------------------------------------------------------ one step
def _measure(square: str, z_cmd: float, pass_name: str, tag: str,
             index: int, n_steps: int, target_mm: float, caption_extra=None) -> dict:
    """Pose, render, measure once.  Returns the full per-step record."""
    env = S3._STATE["env"]
    Camera = S3._STATE["Camera"]
    const = S3._STATE["constants"]
    K = _STATE["K"]
    dist = _STATE["dist"]
    camera_in_tool = np.asarray(const["camera_in_tool"], float)
    mount_delta = np.asarray(const["mount_delta_tool_mm"], float)
    fk_constant = float(const["fk_constant_mm"])

    started = time.perf_counter()
    rec = {"square": square, "pass": pass_name, "step": int(index),
           "n_steps": int(n_steps), "cmd_tip_mm": round(float(z_cmd), 3),
           "target_mm": round(float(target_mm), 3)}

    res = S3._goto(square, z_cmd)
    st = S3._state()
    frame = env.render(camera=Camera.WRIST)
    gray = cv2.cvtColor(np.asarray(frame, np.uint8), cv2.COLOR_RGB2GRAY)

    truth_cam = float((st["cam"][2] - env.board.top) * 1000.0)
    truth_tip = float((st["tip"][2] - env.board.top) * 1000.0)

    if pass_name == "distorted":
        distorted = G.distort_image(gray, K, dist)
        det_gray = G.undistort_image(distorted, K, dist)
    else:
        distorted = None
        det_gray = gray

    r = M.measure_grid5(det_gray, K, pitch_policy=_STATE.get("pitch_policy", "stage4_first"))

    # FK: the simulator's own kinematics reproduce truth by construction (the
    # floor, not a contest), and the rig's calibration chain is carried alongside
    # because that is the code path the lift actually trusts.
    fk_sim = truth_tip
    try:
        fk_chain_raw = S3._fk_tip_height(env.data.qpos[env._joint_qpos[:5]],
                                         camera_in_tool, env.board.top)
        fk_chain = None if fk_chain_raw is None else float(fk_chain_raw) + fk_constant
    except Exception:                                    # a diagnostic, never fatal
        fk_chain = None

    rec.update(
        ik_error_mm=round(float(res.position_error) * 1000.0, 3),
        truth_tip_mm=round(truth_tip, 3),
        truth_cam_mm=round(truth_cam, 3),
        cmd_vs_true_mm=round(truth_tip - float(z_cmd), 3),
        fk_sim_mm=round(fk_sim, 3),
        fk_sim_error_mm=round(fk_sim - truth_tip, 3),
        fk_chain_mm=None if fk_chain is None else round(fk_chain, 3),
        fk_chain_error_mm=None if fk_chain is None else round(fk_chain - truth_tip, 3),
    )

    hom = r.get("homography") or {}
    latA = r.get("lattice_A") or {}
    latB = r.get("lattice_B") or {}
    rec["grid"] = {
        "ok": bool(r.get("ok")),
        "reason": r.get("reason"),
        "n_segments": r.get("n_segments"),
        "n_family_A": r.get("n_family_A"),
        "n_family_B": r.get("n_family_B"),
        "n_vp_rejected": r.get("n_vp_rejected"),
        "vp_status": (r.get("vp") or {}).get("status"),
        "ortho_cos": (r.get("vp") or {}).get("ortho_cos"),
        "pitch_px": r.get("pitch_px"),
        "pitch_method": (r.get("pitch_pooled") or {}).get("method"),
        "pitch_agreement": r.get("pitch_agreement"),
        "pitch_policy": r.get("pitch_policy"),
        "lines_A": latA.get("n_lines"),
        "lines_B": latB.get("n_lines"),
        "span_A": latA.get("index_span"),
        "span_B": latB.get("index_span"),
        "gaps_A": latA.get("n_gaps"),
        "gaps_B": latB.get("n_gaps"),
        "reg_A_px": latA.get("spacing_regularity_px"),
        "reg_B_px": latB.get("spacing_regularity_px"),
        "hom_rms_px": hom.get("rms_px"),
        "hom_points": hom.get("n_points"),
        "plane_distance_mm": r.get("plane_distance_mm"),
        "rejected_plane_distance_mm": r.get("rejected_plane_distance_mm"),
    }

    if r.get("ok"):
        h_cam = float(r["plane_distance_mm"])
        h_tip = S3._tip_height_from_camera_height(h_cam, st["R_tip"],
                                                  camera_in_tool, mount_delta)
        lo, hi = PLAUSIBLE_TIP_MM
        if not (lo <= h_tip <= hi):
            rec["grid"]["ok"] = False
            rec["grid"]["rejected_tip_mm"] = round(float(h_tip), 3)
            rec["grid"]["reason"] = (f"implausible tip height {h_tip:.1f} mm "
                                     f"(outside {lo:.0f}..{hi:.0f})")
        else:
            rec["grid"]["h_cam_mm"] = round(h_cam, 3)
            rec["grid"]["h_cam_error_mm"] = round(h_cam - truth_cam, 3)
            rec["grid"]["h_tip_mm"] = round(float(h_tip), 3)
            rec["grid"]["error_mm"] = round(float(h_tip - truth_tip), 3)
    else:
        rec["grid"]["h_cam_mm"] = None
        rec["grid"]["h_tip_mm"] = None
        rec["grid"]["error_mm"] = None

    rec["est_ok"] = bool(rec["grid"]["ok"])

    if _STATE.get("make_png"):
        piece = rec.get("piece")
        g = rec["grid"]
        est = g.get("h_tip_mm")
        est_cam = g.get("h_cam_mm")
        err = g.get("error_mm")
        est_txt = "  --  " if est is None else f"{est:6.1f}"
        err_txt = "  -- " if err is None else f"{err:+5.1f}"
        cam_txt = "  --  " if est_cam is None else f"{est_cam:6.1f}"
        cap = [
            f"{square} [{pass_name}] {piece or 'empty'}  target {target_mm:.1f} mm  "
            f"step {index + 1}/{n_steps}",
            f"cmd {z_cmd:6.1f}  TRUE {truth_tip:6.1f}  est {est_txt}  "
            f"err {err_txt} mm   (FK {fk_sim:6.1f})",
            f"cam true {truth_cam:6.1f} est {cam_txt}  pitch {g.get('pitch_px')}  "
            f"A{g.get('lines_A')}/B{g.get('lines_B')}  rms {g.get('hom_rms_px')}",
        ]
        if caption_extra:
            cap.append(caption_extra)
        colour_frame = frame if distorted is None else np.dstack([distorted] * 3)
        ann = S4.annotate(colour_frame, r, cap)
        fdir = Path(_STATE["framedir"]); fdir.mkdir(parents=True, exist_ok=True)
        path = fdir / f"{tag}_{square}_{int(index):02d}.png"
        cv2.imwrite(str(path), ann)
        rec["png"] = str(path)

    rec["seconds"] = round(time.perf_counter() - started, 2)
    rec["rss_mb"] = S3._rss_mb()
    return rec


# ------------------------------------------------------------------ phase A
def run_square_a(task: tuple) -> dict:
    square, pass_name = task
    env = S3._STATE["env"]
    chess = S3._STATE["chess"]
    rec = {"phase": "A", "square": square, "pass": pass_name,
           "classes": S3.CLASSES.get(square, [])}
    started = time.perf_counter()
    try:
        piece = env.position.piece_at(chess.parse_square(square))
        piece_name = piece.symbol().lower() if piece else None
        target = S3.grasp_height_mm(PIECE_OF.get(piece_name))
        rec.update(piece=piece_name, target_mm=round(float(target), 3),
                   worker_build_s=S3._STATE.get("build_s"))
        ladder = D.geometric_ladder(TIP_TOP_MM, target, N_STEPS)
        rec["ladder_mm"] = [round(z, 4) for z in ladder]
        rec["step_sizes_mm"] = D.step_sizes(ladder)
        steps = []
        for i, z in enumerate(ladder):
            steps.append(_measure(square, z, pass_name, f"stage5a_{pass_name}",
                                  i, len(ladder), target))
        rec["steps"] = steps
        rec["status"] = "ok"
    except Exception as error:
        rec["status"] = "error"
        rec["error"] = f"{type(error).__name__}: {error}"
        rec["traceback"] = traceback.format_exc()[-1200:]
        rec.setdefault("steps", [])
    rec["seconds"] = round(time.perf_counter() - started, 2)
    rec["rss_mb"] = S3._rss_mb()
    return rec


# ------------------------------------------------------------------ phase B
def run_square_b(task: tuple) -> dict:
    square = task[0]
    env = S3._STATE["env"]
    chess = S3._STATE["chess"]
    rec = {"phase": "B", "square": square, "pass": "clean"}
    started = time.perf_counter()
    try:
        piece = env.position.piece_at(chess.parse_square(square))
        piece_name = piece.symbol().lower() if piece else None
        target = float(S3.grasp_height_mm(PIECE_OF.get(piece_name)))
        rec.update(piece=piece_name, target_mm=round(target, 3),
                   worker_build_s=S3._STATE.get("build_s"))

        steps, prev_est, prev_cmd = [], None, None
        cmd = float(TIP_TOP_MM)
        misses = 0
        decision = D.StopDecision("continue", "start")
        index = 0
        while True:
            if index >= MAX_DESCENT_STEPS:
                decision = D.StopDecision("abort", "step_budget_exhausted", confirmed=False)
                break
            row = _measure(square, cmd, "clean", "stage5b",
                           index, MAX_DESCENT_STEPS, target)
            row["cmd_tip_mm"] = round(cmd, 3)
            row["under_drive_violation"] = not D.under_drive(cmd, target)
            steps.append(row)
            est = row["grid"].get("h_tip_mm") if row.get("est_ok") else None
            decision = D.stop_rule(est, target, prev_est_mm=prev_est,
                                   prev_cmd_mm=prev_cmd, cmd_mm=cmd, misses=misses)
            if decision.retry:
                # re-measure the same pose; the retry is recorded as its own step
                misses += 1
                index += 1
                continue
            if decision.action != "continue":
                break
            misses = 0
            nxt = D.next_command_z(cmd, target, MAX_STEP_MM)
            if abs(nxt - cmd) < 1e-9:
                # already at the target command and the estimate still disagrees
                decision = D.StopDecision(
                    "stop", "target_command_reached_estimate_disagrees", confirmed=False)
                break
            prev_est, prev_cmd = est, cmd
            cmd = nxt
            index += 1

        last = steps[-1] if steps else {}
        landing_true = last.get("truth_tip_mm")
        rec["steps"] = steps
        rec["n_rendered"] = len(steps)
        rec["final_cmd_mm"] = round(float(cmd), 3)
        rec["stop_reason"] = decision.reason
        rec["stop_action"] = decision.action
        rec["stop_confirmed"] = bool(decision.confirmed)
        rec["landing_true_tip_mm"] = landing_true
        rec["landing_error_mm"] = (None if landing_true is None
                                   else round(float(landing_true) - target, 3))
        rec["min_cmd_below_target_mm"] = round(
            float(max((target - r["cmd_tip_mm"]) for r in steps)), 3) if steps else None
        # FK contrast, replayed from the same trajectory (no extra rendering)
        for key in ("fk_chain_mm", "fk_sim_mm"):
            hit = D.fk_stop(steps, target, key)
            rec[f"fk_stop_{key}"] = None if hit is None else {
                "step": hit["step"], "cmd_tip_mm": hit["cmd_tip_mm"],
                "height_mm": hit.get(key), "true_tip_mm": hit.get("truth_tip_mm"),
                "landing_error_mm": (None if hit.get("truth_tip_mm") is None
                                     else round(float(hit["truth_tip_mm"]) - target, 3)),
            }
        rec["status"] = "ok"
    except Exception as error:
        rec["status"] = "error"
        rec["error"] = f"{type(error).__name__}: {error}"
        rec["traceback"] = traceback.format_exc()[-1200:]
        rec.setdefault("steps", [])
    rec["seconds"] = round(time.perf_counter() - started, 2)
    rec["rss_mb"] = S3._rss_mb()
    return rec


def run_parity(task: tuple) -> dict:
    """One grasp-height frame, measured by both pitch policies.

    This is the regression check on the Stage-5 pitch selection: at the pose
    Stage 4 validated, the new policy must reproduce Stage 4's numbers.  One
    render, two analyses.
    """
    square = task[0]
    env = S3._STATE["env"]
    chess = S3._STATE["chess"]
    Camera = S3._STATE["Camera"]
    const = S3._STATE["constants"]
    K = _STATE["K"]
    camera_in_tool = np.asarray(const["camera_in_tool"], float)
    mount_delta = np.asarray(const["mount_delta_tool_mm"], float)
    rec = {"square": square}
    try:
        piece = env.position.piece_at(chess.parse_square(square))
        piece_name = piece.symbol().lower() if piece else None
        grasp = S3.grasp_height_mm(PIECE_OF.get(piece_name))
        rec.update(piece=piece_name, grasp_mm=round(float(grasp), 3))
        res = S3._goto(square, grasp)
        st = S3._state()
        frame = env.render(camera=Camera.WRIST)
        gray = cv2.cvtColor(np.asarray(frame, np.uint8), cv2.COLOR_RGB2GRAY)
        truth_cam = float((st["cam"][2] - env.board.top) * 1000.0)
        truth_tip = float((st["tip"][2] - env.board.top) * 1000.0)
        rec.update(truth_tip_mm=round(truth_tip, 3), truth_cam_mm=round(truth_cam, 3),
                   ik_error_mm=round(float(res.position_error) * 1000.0, 3))
        for policy in ("stage4", "stage4_first"):
            r = M.measure_grid5(gray, K, pitch_policy=policy)
            entry = {"ok": bool(r.get("ok")), "reason": r.get("reason"),
                     "pitch_px": r.get("pitch_px"), "pitch_method": r.get("pitch_method"),
                     "lines_A": (r.get("lattice_A") or {}).get("n_lines"),
                     "lines_B": (r.get("lattice_B") or {}).get("n_lines"),
                     "rms_px": (r.get("homography") or {}).get("rms_px")}
            if r.get("ok"):
                h_cam = float(r["plane_distance_mm"])
                h_tip = S3._tip_height_from_camera_height(h_cam, st["R_tip"],
                                                          camera_in_tool, mount_delta)
                entry.update(h_cam_mm=round(h_cam, 3), h_tip_mm=round(float(h_tip), 3),
                             error_mm=round(float(h_tip - truth_tip), 3))
            rec[policy] = entry
        rec["status"] = "ok"
    except Exception as error:
        rec["status"] = "error"
        rec["error"] = f"{type(error).__name__}: {error}"
        rec["traceback"] = traceback.format_exc()[-1200:]
    rec["rss_mb"] = S3._rss_mb()
    return rec


def _dispatch(task):
    if task[0] == "A":
        return run_square_a(task[1:])
    if task[0] == "P":
        return run_parity(task[1:])
    return run_square_b(task[1:])


# ------------------------------------------------------------------ gates
def evaluate_a(records: list[dict]) -> dict:
    """Phase A gates, computed exactly as declared before the run."""
    failures, errors, final_rows, per_square = [], [], [], {}
    for rec in records:
        sq, ps = rec["square"], rec["pass"]
        key = f"{sq}/{ps}"
        if rec.get("status") != "ok":
            failures.append({"square": sq, "pass": ps, "step": None,
                             "reason": rec.get("error", "square failed")})
            continue
        steps = rec.get("steps", [])
        per_square.setdefault(sq, {})[ps] = {
            "n_steps": len(steps),
            "pitch_px": [s["grid"].get("pitch_px") for s in steps],
        }
        for s in steps:
            if not s.get("est_ok"):
                failures.append({"square": sq, "pass": ps, "step": s["step"],
                                 "reason": s["grid"].get("reason") or "no estimate"})
            else:
                errors.append(s["grid"]["error_mm"])
        if steps:
            last = steps[-1]
            final_rows.append({"square": sq, "pass": ps, "step": last["step"],
                               "cmd_tip_mm": last["cmd_tip_mm"],
                               "truth_tip_mm": last["truth_tip_mm"],
                               "h_tip_mm": last["grid"].get("h_tip_mm"),
                               "error_mm": last["grid"].get("error_mm"),
                               "est_ok": last.get("est_ok")})
    acc = D.stats(errors)
    a2 = GATES["A2_accuracy"]
    a3 = GATES["A3_grasp_band"]
    final_errs = [r["error_mm"] for r in final_rows if r["error_mm"] is not None]
    a1_ok = not failures
    a2_ok = acc["n"] > 0 and acc["p95"] <= a2["p95_mm"] and acc["max"] <= a2["max_mm"]
    a3_ok = (len(final_errs) == len(final_rows) and len(final_rows) > 0
             and max(abs(e) for e in final_errs) <= a3["final_step_max_mm"])

    trends = {}
    for sq in sorted(per_square):
        for ps, info in per_square[sq].items():
            rows = [{"pitch_px": s["grid"].get("pitch_px"),
                     "h_cam_mm": s["truth_cam_mm"]}
                    for s in next(r for r in records
                                  if r["square"] == sq and r["pass"] == ps).get("steps", [])]
            trends[f"{sq}/{ps}"] = D.pitch_trend(rows)
    a4_ok = all(t["monotonic"] and t["n_slips"] == 0 for t in trends.values()) and bool(trends)
    return {
        "A1_coverage": {"pass": a1_ok, "n_failures": len(failures),
                        "n_steps_measured": acc["n"],
                        "failures": failures[:40]},
        "A2_accuracy": {"pass": a2_ok, "stats": acc, "gate": a2},
        "A3_grasp_band": {"pass": a3_ok, "gate": a3, "final_steps": final_rows},
        "A4_no_index_slip": {"pass": a4_ok,
                             "n_sequences": len(trends),
                             "sequences": {k: {"monotonic": v["monotonic"],
                                               "n_slips": v["n_slips"],
                                               "slips": v["slips"],
                                               "max_slip_ratio": v["max_slip_ratio"],
                                               "n_steps": v["n_steps"],
                                               "n_skipped": v["n_skipped"]}
                                           for k, v in trends.items()}},
        "verdict": "pass" if (a1_ok and a2_ok and a3_ok and a4_ok) else "fail",
    }


#: Abort reasons the B6 gate permits: they are the declared detectors doing their
#: job, not the loop failing.
NAMED_DETECTOR_ABORTS = ("no_estimate_after_2_retries",
                         "estimate_rose_while_commanded_down",
                         "estimate_jumped_more_than_30pct")


def evaluate_b(records: list[dict]) -> dict:
    b5 = GATES["B5_landing"]
    b6 = GATES["B6_no_under_drive"]
    rows, aborts = [], []
    for rec in records:
        if rec.get("status") != "ok":
            aborts.append({"square": rec["square"], "reason": rec.get("error", "failed")})
            continue
        rows.append({
            "square": rec["square"], "piece": rec.get("piece"),
            "target_mm": rec["target_mm"],
            "landing_true_tip_mm": rec["landing_true_tip_mm"],
            "landing_error_mm": rec["landing_error_mm"],
            "stop_reason": rec["stop_reason"],
            "stop_action": rec.get("stop_action"),
            "stop_confirmed": rec["stop_confirmed"],
            "n_rendered": rec["n_rendered"],
            "final_cmd_mm": rec["final_cmd_mm"],
            "min_cmd_below_target_mm": rec["min_cmd_below_target_mm"],
            "fk_chain_stop": rec.get("fk_stop_fk_chain_mm"),
            "fk_sim_stop": rec.get("fk_stop_fk_sim_mm"),
        })
        if rec["stop_action"] == "abort":
            aborts.append({"square": rec["square"], "reason": rec["stop_reason"],
                           "named_detector": rec["stop_reason"] in NAMED_DETECTOR_ABORTS})
    landed = [r for r in rows if r["stop_action"] == "stop"]
    errs = [r["landing_error_mm"] for r in landed if r["landing_error_mm"] is not None]
    n_within = sum(1 for e in errs if abs(e) <= 1.5)
    worst = max((abs(e) for e in errs), default=None)
    # B5 as declared: at least 5 of 6 squares land within +/-1.5 mm and no square
    # is worse than 3.0 mm.  A square that aborted has no landing, so it cannot
    # satisfy "no square worse than 3.0" - the gate is scored as written.
    b5_ok = (len(rows) == b5["n_within_1p5_of_6"] and len(errs) == len(rows)
             and n_within >= b5["n_within_1p5_of_6"]
             and worst is not None and worst <= b5["worst_allowed_mm"])
    under = [r for r in rows if (r["min_cmd_below_target_mm"] or 0) > b6["max_below_target_mm"]]
    unnamed = [a for a in aborts if not a["named_detector"]]
    b6_ok = not under and not unnamed
    return {
        "B5_landing": {"pass": b5_ok, "n_within_1p5": n_within,
                       "n_squares": len(rows), "n_landed": len(landed),
                       "worst_abs_mm": None if worst is None else round(worst, 3),
                       "gate": b5, "per_square": rows},
        "B6_no_under_drive": {"pass": b6_ok,
                              "max_allowed_mm": b6["max_below_target_mm"],
                              "violations": under, "aborts": aborts,
                              "unnamed_aborts": unnamed,
                              "named_detector_aborts": NAMED_DETECTOR_ABORTS},
        "verdict": "pass" if (b5_ok and b6_ok) else "fail",
    }


# ------------------------------------------------------------------ io helpers
def _reach_probe(env, constants, camera_in_tool) -> dict:
    """Where can the arm actually put the tool at each square?  (Receipt.)"""
    import chess as _chess
    q0 = np.radians(np.asarray(env.home_pose(), float)[:5])
    cam = _STATE.get("cam")
    heights = (150.0, 140.0, 130.0, 120.0, 113.3, 100.0, 90.0, 70.0, 50.0,
               30.0, 20.0, 12.0, 10.0)
    rows = {}
    for sq in SQUARES:
        x, y = env.board.square_center(_chess.parse_square(sq))
        out = []
        for z in heights:
            target = np.array([x, y, env.board.top + z / 1000.0])
            res = env.ik.solve(env.data, target, offset=np.zeros(3), seed_q=q0)
            env.data.qpos[env._joint_qpos[:5]] = res.q
            import mujoco as _mj
            _mj.mj_forward(env.model, env.data)
            out.append({"cmd_tip_mm": z,
                        "ik_error_mm": round(float(res.position_error) * 1000.0, 2),
                        "true_tip_mm": round(float(
                            (env.data.site_xpos[env.ik.site][2] - env.board.top) * 1000.0), 2)})
        rows[sq] = {"points": out,
                    "reach_ceiling_mm": max([p["cmd_tip_mm"] for p in out
                                             if p["ik_error_mm"] <= 2.0], default=None)}
    return {"schema": "stage5-reach-probe/1", "ts": time.time(),
            "host": os.uname().nodename, "git": _git_rev(),
            "method": "S3._goto IK, seed = home pose, per square",
            "accepted_ik_error_mm": 2.0, "squares": rows}


def _parity_summary(records: list[dict]) -> dict:
    """Compare the two pitch policies at the pose Stage 4 validated."""
    stage4_json = ROOT / "reports" / "stage4_grid_metrology_20261130.json"
    stage4_err = {}
    if stage4_json.exists():
        doc = json.loads(stage4_json.read_text())
        for r in doc.get("records", []):
            if r.get("scene") == "full" and r.get("pass") == "clean" and r.get("grid", {}).get("ok"):
                stage4_err[r["square"]] = r["grid"].get("error_mm")
    rows = []
    for rec in records:
        if rec.get("status") != "ok":
            continue
        a, b = rec.get("stage4", {}), rec.get("stage4_first", {})
        rows.append({
            "square": rec["square"], "piece": rec.get("piece"),
            "truth_tip_mm": rec.get("truth_tip_mm"),
            "stage4_error_mm": a.get("error_mm"), "count_error_mm": b.get("error_mm"),
            "stage4_pitch_px": a.get("pitch_px"), "count_pitch_px": b.get("pitch_px"),
            "stage4_ok": a.get("ok"), "count_ok": b.get("ok"),
            "stage4_lines": [a.get("lines_A"), a.get("lines_B")],
            "count_lines": [b.get("lines_A"), b.get("lines_B")],
            "recorded_stage4_error_mm": stage4_err.get(rec["square"]),
        })
    e4 = [r["stage4_error_mm"] for r in rows if r["stage4_error_mm"] is not None]
    ec = [r["count_error_mm"] for r in rows if r["count_error_mm"] is not None]
    n4 = sum(1 for r in rows if r["stage4_ok"])
    nc = sum(1 for r in rows if r["count_ok"])
    worst = max((abs(r["count_error_mm"] - r["stage4_error_mm"]) for r in rows
                 if r["stage4_error_mm"] is not None and r["count_error_mm"] is not None),
                default=None)
    return {
        "n_squares": len(rows),
        "stage4_policy": {"n_ok": n4, "stats": D.stats(e4)},
        "count_policy": {"n_ok": nc, "stats": D.stats(ec)},
        "max_abs_shift_mm": None if worst is None else round(float(worst), 3),
        "rows": rows,
    }


def _git_rev() -> dict:
    import subprocess

    def run(*a):
        try:
            return subprocess.check_output(a, cwd=ROOT, text=True).strip()
        except Exception:
            return None
    return {"head": run("git", "rev-parse", "HEAD"),
            "subject": run("git", "log", "-1", "--pretty=%s")}


def _write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, default=float) + "\n")


def _run_pool(tasks, scene, constants, dist, make_png, framedir, workers, chunk,
              receipt: Path, label: str, serial=False, pitch_policy="stage4_first"):
    records, started = [], time.perf_counter()
    total = len(tasks)
    def note(batch, done):
        with receipt.open("a") as fh:
            for r in batch:
                fh.write(json.dumps(r, default=float) + "\n")
        print(f"[{label}] {done}/{total} ({time.perf_counter() - started:.0f}s) "
              f"statuses {[r.get('status') for r in batch]} "
              f"rss {[r.get('rss_mb') for r in batch]}", flush=True)
    if serial:
        _init_worker(scene, constants, dist, make_png, framedir, pitch_policy)
        for i in range(0, total, chunk):
            batch = [run_square_a(t[1:]) if t[0] == "A"
                     else (run_parity(t[1:]) if t[0] == "P" else run_square_b(t[1:]))
                     for t in tasks[i:i + chunk]]
            records.extend(batch)
            note(batch, len(records))
        return records
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=max(1, int(workers)),
                  initializer=_init_worker,
                  initargs=(scene, constants, dist, make_png, framedir,
                            pitch_policy)) as pool:
        for i in range(0, total, chunk):
            batch = pool.map(_dispatch, tasks[i:i + chunk])
            records.extend(batch)
            note(batch, len(records))
    return records


def main() -> int:
    global N_STEPS, TIP_TOP_MM, MAX_STEP_MM
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("a", "b", "both", "none"), default="both")
    ap.add_argument("--squares", default=None, help="comma subset for a smoke/ckpt run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--nsteps", type=int, default=N_STEPS)
    ap.add_argument("--top-mm", type=float, default=TIP_TOP_MM)
    ap.add_argument("--max-step-mm", type=float, default=MAX_STEP_MM)
    ap.add_argument("--scene", default="full", choices=("full", "empty"))
    ap.add_argument("--passes", default="clean,distorted")
    ap.add_argument("--png", action="store_true", help="write annotated frames (GIF source)")
    ap.add_argument("--framedir", default=str(ROOT / "reports" / "stage5_frames"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage5_descent_20261130.json"))
    ap.add_argument("--gif-dir", default=str(ROOT / "reports"))
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--pitch-policy", choices=("stage4_first", "validated", "stage4"),
                    default="stage4_first")
    ap.add_argument("--reach-probe", default=None,
                    help="write an IK-reach probe JSON (where the arm can actually be posed)")
    ap.add_argument("--gif-only", action="store_true",
                    help="rebuild both checkpoint GIFs from an existing JSON")
    ap.add_argument("--gates-only", action="store_true",
                    help="recompute the gate verdicts from an existing JSON and rewrite it")
    ap.add_argument("--parity", action="store_true",
                    help="measure every Stage-4 grasp-height pose with both pitch policies")
    ap.add_argument("--serial", action="store_true")
    args = ap.parse_args()

    N_STEPS, TIP_TOP_MM, MAX_STEP_MM = args.nsteps, args.top_mm, args.max_step_mm

    cal = json.loads(CALIBRATION.read_text())
    camera_in_tool = np.asarray(cal["camera_in_tool"], float)
    dist = np.asarray(cal.get("distortion", [0, 0, 0, 0, 0]), float)

    squares = list(SQUARES) if not args.squares else [s.strip() for s in args.squares.split(",")]
    passes = [p.strip() for p in args.passes.split(",") if p.strip()]

    import chess
    from chess_sim.config import EnvConfig
    from chess_sim.env import ChessSimEnv
    ref_env = ChessSimEnv(EnvConfig()); ref_env.reset(chess.STARTING_FEN)
    # The mount constants are identified at the reset ("parked") pose, exactly as
    # Stage 3 and Stage 4 did - the pose must not be moved before this call.
    constants = S3.reference_constants(ref_env, camera_in_tool)
    constants["camera_in_tool"] = camera_in_tool.tolist()
    parked_tip = float((ref_env.data.site_xpos[ref_env.ik.site][2] - ref_env.board.top) * 1000.0)
    # The arm's home pose is a different, much higher pose: measure it after.
    import mujoco as _mj
    ref_env.data.qpos[ref_env._joint_qpos[:5]] = np.radians(
        np.asarray(ref_env.home_pose(), float)[:5])
    _mj.mj_forward(ref_env.model, ref_env.data)
    home_tip = float((ref_env.data.site_xpos[ref_env.ik.site][2] - ref_env.board.top) * 1000.0)
    home_cam = float((ref_env.data.cam_xpos[
        _mj.mj_name2id(ref_env.model, _mj.mjtObj.mjOBJ_CAMERA, "wrist")][2]
                      - ref_env.board.top) * 1000.0)
    if args.reach_probe:
        probe = _reach_probe(ref_env, constants, camera_in_tool)
        probe_path = Path(args.reach_probe)
        _write_json(probe_path, probe)
        print(f"reach probe -> {probe_path}", flush=True)
    ref_env.close(); del ref_env

    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = out_path.with_suffix(".jsonl"); receipt.write_text("")
    framedir = Path(args.framedir)
    if args.png:
        framedir.mkdir(parents=True, exist_ok=True)

    document = {
        "schema": "stage5-descent-tracking/1",
        "ts": time.time(), "host": os.uname().nodename, "git": _git_rev(),
        "experiment": {
            "scene": args.scene, "passes": passes, "squares": squares,
            "n_steps": args.nsteps, "top_tip_mm": args.top_mm,
            "max_step_mm": args.max_step_mm, "gate_definitions": GATES,
            "intrinsics": list(np.asarray(G.camera_matrix()).ravel()[[0, 4, 2, 5]]),
            "square_mm": G.SQUARE_MM, "distortion": dist.tolist(),
            "home_pose_tip_mm": round(home_tip, 3),
            "home_pose_cam_mm": round(home_cam, 3),
            "parked_pose_tip_mm": round(parked_tip, 3),
            "workers": args.workers, "chunk": args.chunk,
            "pitch_policy": args.pitch_policy,
        },
        "constants": constants,
    }

    if args.gif_only:
        document = json.loads(out_path.read_text())
        _build_ckpt1(document, Path(args.gif_dir), Path(args.framedir))
        if "phase_b" in document:
            _build_ckpt2(document, Path(args.gif_dir), Path(args.framedir))
        return 0

    if args.gates_only:
        document = json.loads(out_path.read_text())
        if "records" in document.get("phase_a", {}):
            document["gates_A"] = evaluate_a(document["phase_a"]["records"])
        if "records" in document.get("phase_b", {}):
            document["gates_B"] = evaluate_b(document["phase_b"]["records"])
        document["gates_reevaluated_ts"] = time.time()
        _write_json(out_path, document)
        for key in ("gates_A", "gates_B"):
            if key in document:
                print(f"{key}: {document[key]['verdict']}", flush=True)
        return 0

    started = time.perf_counter()
    if args.parity:
        tasks = [("P", sq) for sq in S3.SQUARES]
        recs_p = _run_pool(tasks, args.scene, constants, dist, False, str(framedir),
                           args.workers, 4, receipt, "parity", args.serial,
                           pitch_policy=args.pitch_policy)
        document["grasp_parity"] = _parity_summary(recs_p)
        _write_json(out_path, document)
        print(f"parity done in {time.perf_counter() - started:.0f}s", flush=True)

    if args.phase in ("a", "both"):
        tasks = [("A", sq, ps) for ps in passes for sq in squares]
        recs_a = _run_pool(tasks, args.scene, constants, dist, args.png, str(framedir),
                           args.workers, args.chunk, receipt, "phase-a", args.serial,
                           pitch_policy=args.pitch_policy)
        document["gates_A"] = evaluate_a(recs_a)
        document["phase_a"] = {"records": recs_a}
        _write_json(out_path, document)
        print(f"phase A done in {time.perf_counter() - started:.0f}s -> {out_path} "
              f"({out_path.stat().st_size / 1024:.0f} KB)", flush=True)
        if not args.no_gif:
            _build_ckpt1(document, Path(args.gif_dir), framedir)
            document["artifacts"] = document.get("artifacts", {})
            document["artifacts"]["ckpt1_gif"] = str(Path(args.gif_dir) / "stage5_descent_ckpt1.gif")
            _write_json(out_path, document)

    if args.phase in ("b", "both"):
        tasks = [("B", sq) for sq in squares]
        recs_b = _run_pool(tasks, args.scene, constants, dist, args.png, str(framedir),
                           args.workers, 1, receipt, "phase-b", args.serial,
                           pitch_policy=args.pitch_policy)
        document["gates_B"] = evaluate_b(recs_b)
        document["phase_b"] = {"records": recs_b}
        _write_json(out_path, document)
        print(f"phase B done in {time.perf_counter() - started:.0f}s", flush=True)
        if not args.no_gif:
            _build_ckpt2(document, Path(args.gif_dir), framedir)
            document["artifacts"] = document.get("artifacts", {})
            document["artifacts"]["ckpt2_gif"] = str(Path(args.gif_dir) / "stage5_descent_ckpt2.gif")
            _write_json(out_path, document)

    if out_path.exists():
        print(f"\nwrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB) in "
              f"{time.perf_counter() - started:.0f}s", flush=True)
    for key in ("gates_A", "gates_B"):
        if key in document:
            print(f"{key}: {document[key]['verdict']}", flush=True)
    return 0


def _build_ckpt1(document, gif_dir: Path, framedir: Path) -> None:
    import stage5_descent_tracking_gif as GIF
    doc_a = document.get("gates_A", {})
    frames = []
    for sq in document["experiment"]["squares"]:
        frames += sorted(framedir.glob(f"stage5a_clean_{sq}_*.png"))
    card = GIF.card_a(doc_a, document["experiment"]["squares"])
    card_path = framedir / "_ckpt1_card.png"
    cv2.imwrite(str(card_path), card)
    out = gif_dir / "stage5_descent_ckpt1.gif"
    GIF.build_gif(frames + [card_path], out, fps=2, width=440, height=372, hold_last=3)
    print(f"ckpt1 gif -> {out}", flush=True)


def _landing_frame(rec, out_path: Path) -> bool:
    """Stamp the landing result onto the square's last closed-loop frame."""
    steps = rec.get("steps") or []
    if not steps or not steps[-1].get("png"):
        return False
    img = cv2.imread(steps[-1]["png"])
    if img is None:
        return False
    err = rec.get("landing_error_mm")
    band = np.full((34, img.shape[1], 3), 24, np.uint8)
    ok = err is not None and abs(err) <= 1.5
    colour = (0, 235, 0) if ok else (0, 165, 255)
    txt = (f"STOPPED: TRUE {rec.get('landing_true_tip_mm'):.2f} mm  "
           f"target {rec['target_mm']:.1f} mm  landing error {err:+.2f} mm")
    if rec.get("stop_action") != "stop":
        txt = f"ABORTED ({rec.get('stop_reason')})  at TRUE {rec.get('landing_true_tip_mm'):.2f} mm"
    cv2.putText(band, txt, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, colour, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), np.vstack([band, img]))
    return True


def _build_ckpt2(document, gif_dir: Path, framedir: Path) -> None:
    import stage5_descent_tracking_gif as GIF
    doc_b = document.get("gates_B", {})
    stamps = {}
    for rec in document.get("phase_b", {}).get("records", []):
        p = framedir / f"_landed_{rec['square']}.png"
        if _landing_frame(rec, p):
            stamps[rec["square"]] = p
    frames = []
    for sq in document["experiment"]["squares"]:
        # every third descent frame keeps the motion readable; the stamps and the
        # summary card must never be dropped by the size-trimming sampler, so the
        # thinning happens here, not inside build_gif
        frames += sorted(framedir.glob(f"stage5b_{sq}_*.png"))[::3]
        if sq in stamps:
            frames.append(stamps[sq])
    card = GIF.card_b(doc_b, document["experiment"]["squares"])
    card_path = framedir / "_ckpt2_card.png"
    cv2.imwrite(str(card_path), card)
    out = gif_dir / "stage5_descent_ckpt2.gif"
    GIF.build_gif(frames + [card_path], out, fps=2, width=440, height=372, hold_last=3)
    print(f"ckpt2 gif -> {out}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
