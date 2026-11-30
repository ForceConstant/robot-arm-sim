"""Stage 5b - handover-height descent, simulation only (BC-250).

Run::

    MUJOCO_GL=egl PYTHONPATH=. robot-arm-sim python tools/stage5b_handover_descent.py \
        --handover-tip-mm 60,35 --scene full --png

Stage 5 walked the arm from 113.3 mm tip down to pickup height measuring at
every step.  Five of six squares landed inside 0.31 mm; the sixth (`a1`)
aborted at step 2 because at 197 mm camera height the lattice estimate moved
*up* 6.75 mm while the tip moved down 5.97 mm - a three-lines-per-family fit
with no redundancy.  Below 180 mm that same square is inside 0.55 mm at every
step.

Brian's rule: height accuracy high up is irrelevant; it matters just above the
pieces and while lowering to grasp.  So this stage keeps the Stage 5 metrology,
the Stage 5 stop rule and the Stage 5 scene, and changes only the descent
policy: **descend blind above a declared handover height, close the loop below
it.**  Two handovers are run (tip 60 mm / camera ~147, tip 35 mm / camera ~122)
so the default is chosen from evidence.

Reused verbatim from Stage 5: ``stage5_descent_tracking._measure`` (one pose ->
render -> Stage-4/5 lattice -> estimate -> record), its worker init, the Stage-3
env/pose/FK helpers and ``stage5_descent_tracking_common.stop_rule``.  The
policy and its accounting are in ``stage5b_handover_common``.

Simulation only: no arm motion outside the simulator, no gripper, no /move, no
/scan, no deploy.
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
for _p in (str(ROOT), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage3_1dof_height as S3                       # noqa: E402  sim harness
import stage4_grid_metrology as S4                    # noqa: E402  annotate()
import stage4_grid_metrology_common as G              # noqa: E402  geometry
import stage5_descent_tracking as S5                  # noqa: E402  metrology reuse
import stage5_descent_tracking_common as D            # noqa: E402  stop rule
import stage5b_handover_common as HB                  # noqa: E402  the new policy

CALIBRATION = ROOT / ".private" / "phase11d" / "calibration.json"

SQUARES = ("h8", "g8", "a1", "b2", "d4", "e4")
PIECE_OF = {"p": "pawn", "r": "rook", "n": "knight",
            "b": "bishop", "q": "queen", "k": "king"}

#: Same top as Stage 5, so the two experiments are directly comparable.
TOP_TIP_MM = 113.3
#: Above the handover: bounded commanded increments, no estimate consumed.
BLIND_STEP_MM = 8.0
#: At/below the handover: bounded measured steps (Stage 5's Phase B value).
MEASURE_STEP_MM = 6.0
UNDER_DRIVE_MM = 2.0

HANDOVERS = (60.0, 35.0)

GATES = {
    "G1_landing": {"n_squares": 6, "within_mm": 1.5, "worst_allowed_mm": 3.0,
                   "rule": "final true tip within +/-1.5 mm on 6 of 6, none worse than 3.0 mm"},
    "G2_aborts": {"rule": "zero aborts other than a named detector failure; each named with step and reason",
                  "named": ("no_estimate_after_2_retries",
                            "estimate_rose_while_commanded_down",
                            "estimate_jumped_more_than_30pct")},
    "G3_no_trust_above_handover": {
        "rule": "no grid estimate consumed above the declared handover; machine-checked "
                "from the record (est_consumed rows), not asserted"},
    "G4_blind_drift": {"rule": "report achieved-vs-commanded drift for every blind leg "
                               "(max and p95) under the #27 accounting",
                       "min_dz_frac": 0.9, "tolerance_frac": 0.5},
    "G5_no_under_drive": {"rule": "nothing commanded below target by more than 2.0 mm",
                          "max_below_target_mm": UNDER_DRIVE_MM},
}

_STATE: dict = {}


def _init_worker(scene: str, constants: dict, dist, make_png: bool, framedir: str,
                 pitch_policy: str = "stage4_first"):
    S5._init_worker(scene, constants, dist, make_png, framedir, pitch_policy)


# ------------------------------------------------------------------ one square
def run_square(task: tuple) -> dict:
    """Descend one square at one handover setting, policy-driven."""
    handover, square = float(task[0]), task[1]
    env, chess = S3._STATE["env"], S3._STATE["chess"]
    tag = f"stage5b_h{int(round(handover))}"
    rec = {"handover_tip_mm": handover, "square": square,
           "classes": S3.CLASSES.get(square, [])}
    started = time.perf_counter()
    try:
        piece = env.position.piece_at(chess.parse_square(square))
        piece_name = piece.symbol().lower() if piece else None
        target = float(S3.grasp_height_mm(PIECE_OF.get(piece_name)))
        piece_label = piece_name or "empty"
        rec.update(piece=piece_name, piece_label=piece_label,
                   target_mm=round(target, 3),
                   worker_build_s=S3._STATE.get("build_s"))

        policy = HB.HandoverDescent(handover, target, top_tip_mm=TOP_TIP_MM,
                                    blind_step_mm=BLIND_STEP_MM,
                                    measure_step_mm=MEASURE_STEP_MM,
                                    under_drive_allow_mm=UNDER_DRIVE_MM,
                                    max_retries=2)
        rows: list[dict] = []
        plan = policy.start()
        while plan is not None:
            row = S5._measure(square, plan.cmd_mm, "clean", tag, plan.index,
                              HB.MAX_LEGS, target,
                              caption_extra=(f"{square} {piece_label}  "
                                             f"HANDOVER {handover:.0f} mm  "
                                             f"{plan.phase.upper()}"))
            row["phase"] = plan.phase
            row["leg_reason"] = plan.reason
            row["retry"] = bool(plan.retry)
            row["handover_tip_mm"] = handover
            est = row["grid"].get("h_tip_mm") if row.get("est_ok") else None
            if plan.phase == "blind":
                # measured only to *prove* it was not used; the policy is never
                # offered it (observe(None) below would raise on a number).
                row["shadow_est_mm"] = est
                row["est_mm"] = None
                row["est_consumed"] = False
                row["est_attempted"] = False
                policy.observe(None)
            else:
                row["shadow_est_mm"] = None
                row["est_mm"] = est
                row["est_consumed"] = est is not None
                row["est_attempted"] = True
                policy.observe(est)
            rows.append(row)
            nxt = policy.plan_next()
            if nxt is None:
                break
            plan = nxt

        decision = policy.decision or HB.Decision("abort", "no_decision", confirmed=False)
        last = rows[-1] if rows else {}
        landing = last.get("truth_tip_mm")
        rec["steps"] = rows
        rec["n_rendered"] = len(rows)
        rec["n_blind_legs"] = sum(1 for r in rows if r["phase"] == "blind")
        rec["n_measured_legs"] = sum(1 for r in rows if r["phase"] == "measured")
        rec["n_retries"] = sum(1 for r in rows if r.get("retry"))
        rec["final_cmd_mm"] = round(float(policy.cmd), 3) if policy.cmd is not None else None
        rec["stop_action"] = decision.action
        rec["stop_reason"] = decision.reason
        rec["stop_confirmed"] = bool(decision.confirmed)
        rec["stop_step"] = last.get("step")
        rec["landing_true_tip_mm"] = None if landing is None else round(float(landing), 3)
        rec["landing_error_mm"] = (None if landing is None
                                   else round(float(landing) - target, 3))
        # how far the deepest *command* sat below the pickup target (positive = below)
        rec["min_cmd_below_target_mm"] = round(
            max((target - float(r["cmd_tip_mm"]) for r in rows), default=0.0), 3)
        rec["deepest_cmd_mm"] = round(min((float(r["cmd_tip_mm"]) for r in rows),
                                          default=0.0), 3)
        rec["policy_audit"] = policy.audit()
        rec["consumption_audit"] = HB.audit_consumption(rows, handover)
        rec["blind_drift"] = HB.grade_blind_legs(rows,
                                                 tolerance_frac=0.5, min_dz_frac=0.9)
        rec["handover_offset"] = HB.handover_offset_mm(rows, handover)
        rec["status"] = "ok"
    except Exception as error:                                   # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(error).__name__}: {error}"
        rec["traceback"] = traceback.format_exc()[-1500:]
        rec.setdefault("steps", [])
    rec["seconds"] = round(time.perf_counter() - started, 2)
    rec["rss_mb"] = S3._rss_mb()
    return rec


def _dispatch(task):
    return run_square(task)


# ---------------------------------------------------------------------- gates
def evaluate(records: list[dict], handover: float, declared_squares) -> dict:
    g1 = GATES["G1_landing"]
    g2 = GATES["G2_aborts"]
    g5 = GATES["G5_no_under_drive"]
    rows, aborts, consumed, drifts = [], [], [], []
    for rec in records:
        if rec.get("status") != "ok":
            aborts.append({"square": rec.get("square"), "step": None,
                           "reason": rec.get("error", "square failed"),
                           "named_detector": False})
            continue
        rows.append({"square": rec["square"], "piece": rec.get("piece_label"),
                     "target_mm": rec["target_mm"],
                     "landing_true_tip_mm": rec["landing_true_tip_mm"],
                     "landing_error_mm": rec["landing_error_mm"],
                     "top_ik_error_mm": (rec["steps"][0]["ik_error_mm"] if rec["steps"] else None),
                     "final_ik_error_mm": (rec["steps"][-1]["ik_error_mm"] if rec["steps"] else None),
                     "stop_action": rec["stop_action"], "stop_reason": rec["stop_reason"],
                     "stop_confirmed": rec["stop_confirmed"], "stop_step": rec["stop_step"],
                     "n_rendered": rec["n_rendered"], "n_blind_legs": rec["n_blind_legs"],
                     "n_measured_legs": rec["n_measured_legs"],
                     "n_retries": rec["n_retries"], "final_cmd_mm": rec["final_cmd_mm"],
                     "min_cmd_below_target_mm": round(max(
                         (rec["target_mm"] - float(s["cmd_tip_mm"])
                          for s in rec.get("steps") or []), default=0.0), 3)})
        if rec["stop_action"] == "abort":
            aborts.append({"square": rec["square"], "step": rec["stop_step"],
                           "reason": rec["stop_reason"],
                           "named_detector": rec["stop_reason"] in g2["named"]})
        consumed.append({"square": rec["square"], **rec["consumption_audit"]})
        drifts.append((rec["square"], rec["blind_drift"], rec.get("handover_offset")))

    landed = [r for r in rows if r["stop_action"] == "stop"]
    errs = [r["landing_error_mm"] for r in landed if r["landing_error_mm"] is not None]
    n_within = sum(1 for e in errs if abs(e) <= g1["within_mm"])
    worst = max((abs(e) for e in errs), default=None)
    missing = [sq for sq in declared_squares if sq not in {r["square"] for r in rows}]
    g1_ok = (len(rows) == g1["n_squares"] and not missing
             and len(errs) == len(rows) and n_within == g1["n_squares"]
             and worst is not None and worst <= g1["worst_allowed_mm"])

    unnamed = [a for a in aborts if not a["named_detector"]]
    g2_ok = not unnamed

    above = sum(c["n_consumed_above_handover"] for c in consumed)
    n_consumed = sum(c["n_consumed"] for c in consumed)
    n_shadow = sum(c["n_shadow_estimates_refused"] for c in consumed)
    consumed_ok = all(c["all_numeric_measured_consumed"] for c in consumed)
    g3_ok = bool(above == 0 and n_consumed > 0 and consumed_ok)

    all_errors = [e for _, d, _ in drifts for e in
                  [abs(l["error_mm"]) for l in d["legs"]]]
    refusals = [{"square": sq, **r} for sq, d, _ in drifts for r in d["refusals"]]
    offsets = [{"square": sq, **(o or {})} for sq, _, o in drifts]
    drift_stats = D.stats(all_errors)

    under = [r for r in rows if (r["min_cmd_below_target_mm"] or 0) > g5["max_below_target_mm"]]
    g5_ok = not under

    return {
        "handover_tip_mm": handover,
        "G1_landing": {"pass": g1_ok, "n_within_1p5": n_within,
                       "n_squares": g1["n_squares"], "worst_abs_mm": None if worst is None else round(worst, 3),
                       "gate": g1, "missing_squares": missing, "per_square": rows},
        "G2_aborts": {"pass": g2_ok, "n_aborts": len(aborts), "aborts": aborts,
                      "unnamed_aborts": unnamed, "gate": g2},
        "G3_no_trust_above_handover": {
            "pass": g3_ok, "n_consumed": n_consumed,
            "n_consumed_above_handover": above,
            "n_shadow_estimates_refused": n_shadow,
            "all_numeric_measured_consumed": consumed_ok,
            "per_square": consumed, "gate": GATES["G3_no_trust_above_handover"]},
        "G4_blind_drift": {"n_legs": len(all_errors), "stats": drift_stats,
                           "n_outside_tolerance": sum(d["n_outside_tolerance"] for _, d, _ in drifts),
                           "n_below_min_dz_frac": len(refusals), "refusals": refusals,
                           "handover_offsets": offsets,
                           "per_square": {sq: d for sq, d, _ in drifts},
                           "gate": GATES["G4_blind_drift"]},
        "G5_no_under_drive": {"pass": g5_ok, "max_allowed_mm": g5["max_below_target_mm"],
                              "violations": under, "gate": g5},
        "verdict": "pass" if (g1_ok and g2_ok and g3_ok and g5_ok) else "fail",
    }


# ---------------------------------------------------------------- comparison
STAGE5_RECEIPT = ROOT / "reports" / "stage5_descent_20261130.json"


def _camera_check(gripper_kind: str) -> dict:
    """Does the rendered wrist camera match the intrinsics the metrology uses?

    Measured 2026-11-30 the hard way: the sim falls back to the *stock* tool
    (fovy 36 deg, f = 739 px) when ``ROBOT_GRIPPER`` is not ``cad_parallel``,
    while ``stage4_grid_metrology_common.camera_matrix`` carries the reference
    lens (f = 552 px, fovy 47 deg).  A 25 % focal mismatch does not fail - it
    returns a confident lattice at the wrong scale, so every height reads ~25 %
    low and the closed loop stops when the estimate says 16 mm at a true 36 mm.
    This compares the two numbers instead of trusting the banner.
    """
    import math

    import chess_sim.scene as SC
    K = np.asarray(G.camera_matrix(), float)
    f_intr = float(K[0, 0])
    fovy = float(SC.wrist_camera_fovy())
    f_render = 240.0 / math.tan(math.radians(fovy) / 2.0)
    ratio = f_intr / f_render
    return {"tool_kind": gripper_kind, "fovy_deg": round(fovy, 4),
            "f_intrinsics_px": round(f_intr, 3), "f_from_fovy_px": round(f_render, 3),
            "ratio": round(ratio, 5), "match": bool(abs(ratio - 1.0) <= 0.02)}


def _environment_check(constants: dict, parked_tip: float, home_tip: float,
                       home_cam: float) -> dict:
    """Does this tree render the same arm Stage 5 measured?

    Stage 5's receipt is read-only here.  If the arm's rendered geometry has
    moved, every height in this report is still a true height, but the six
    squares are no longer the six poses Stage 5 validated - and that has to be
    said before the gate table, not discovered in it.
    """
    mine = {"home_pose_tip_mm": round(home_tip, 3),
            "home_pose_cam_mm": round(home_cam, 3),
            "parked_pose_tip_mm": round(parked_tip, 3),
            "mount_gap_mm": constants.get("mount_gap_mm")}
    out = {"now": mine, "stage5": None, "delta": None, "same": None}
    try:
        doc = json.loads(STAGE5_RECEIPT.read_text())
        exp = doc.get("experiment", {})
        con = doc.get("constants", {})
        ref = {"home_pose_tip_mm": exp.get("home_pose_tip_mm"),
               "home_pose_cam_mm": exp.get("home_pose_cam_mm"),
               "parked_pose_tip_mm": exp.get("parked_pose_tip_mm"),
               "mount_gap_mm": con.get("mount_gap_mm"),
               "git": (doc.get("git") or {}).get("head")}
        delta = {k: (None if ref.get(k) is None or mine.get(k) is None
                     else round(float(mine[k]) - float(ref[k]), 3)) for k in mine}
        same = all(abs(v) < 0.2 for v in delta.values() if v is not None)
        out.update({"stage5": ref, "delta": delta, "same": bool(same)})
    except Exception as error:                                   # noqa: BLE001
        out["error"] = f"{type(error).__name__}: {error}"
    return out

def compare(runs: dict) -> dict:
    """Say which handover is better, on numbers, without averaging them."""
    out = {"by_handover": {}, "criteria": []}
    for key, run in runs.items():
        g = run["gates"]
        drift = g["G4_blind_drift"]
        offsets = [abs(o.get("offset_mm") or 0.0) for o in drift["handover_offsets"]]
        out["by_handover"][key] = {
            "verdict": g["verdict"],
            "n_within_1p5": g["G1_landing"]["n_within_1p5"],
            "worst_landing_mm": g["G1_landing"]["worst_abs_mm"],
            "n_aborts": g["G2_aborts"]["n_aborts"],
            "blind_legs": g["G4_blind_drift"]["n_legs"],
            "blind_drift_max_mm": g["G4_blind_drift"]["stats"]["max"],
            "blind_drift_p95_mm": g["G4_blind_drift"]["stats"]["p95"],
            "blind_legs_below_min_dz_frac": g["G4_blind_drift"]["n_below_min_dz_frac"],
            "worst_handover_offset_mm": round(max(offsets, default=0.0), 3),
            "max_consumed_cmd_mm": max((c.get("max_consumed_cmd_mm") or 0.0) for c in
                                       g["G3_no_trust_above_handover"]["per_square"]),
            "n_consumed_above_handover": g["G3_no_trust_above_handover"]["n_consumed_above_handover"],
            "n_measured_legs": sum(r["n_measured_legs"] for r in g["G1_landing"]["per_square"]),
            "n_rendered": sum(r["n_rendered"] for r in g["G1_landing"]["per_square"]),
        }
    return out


# ------------------------------------------------------------------- io/utils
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
              receipt: Path, label: str, serial: bool, pitch_policy: str):
    records, started = [], time.perf_counter()
    total = len(tasks)

    def note(batch, done):
        with receipt.open("a") as fh:
            for r in batch:
                fh.write(json.dumps(r, default=float) + "\n")
        print(f"[{label}] {done}/{total} ({time.perf_counter() - started:.0f}s) "
              f"{[(r.get('square'), r.get('status'), r.get('n_rendered')) for r in batch]} "
              f"rss {[r.get('rss_mb') for r in batch]}", flush=True)

    if serial:
        _init_worker(scene, constants, dist, make_png, framedir, pitch_policy)
        for i in range(0, total, chunk):
            batch = [run_square(t) for t in tasks[i:i + chunk]]
            records.extend(batch)
            note(batch, len(records))
        return records
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=max(1, int(workers)), initializer=_init_worker,
                  initargs=(scene, constants, dist, make_png, framedir, pitch_policy)) as pool:
        for i in range(0, total, chunk):
            batch = pool.map(_dispatch, tasks[i:i + chunk])
            records.extend(batch)
            note(batch, len(records))
    return records


# ----------------------------------------------------------------------- plots
PANEL_W, PANEL_H = 430, 250


def _panel(sq: str, run: dict, handover: float, top: float):
    rec = run["squares"].get(sq)
    img = np.full((PANEL_H, PANEL_W, 3), 18, np.uint8)
    cv2.rectangle(img, (0, 0), (PANEL_W - 1, 22), (32, 32, 32), -1)
    title = f"{sq}"
    if rec:
        title += f"  {rec.get('piece_label')}  target {rec['target_mm']:.1f}"
    cv2.putText(img, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1,
                cv2.LINE_AA)
    if not rec or rec.get("status") != "ok":
        cv2.putText(img, "no data", (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)
        return img
    l, r, t, b = 46, 12, 30, 26
    x0, x1, y0, y1 = l, PANEL_W - r, t, PANEL_H - b
    hmax = top + 6.0
    hmin = 0.0

    def px(step, h):
        n = max(1, rec["n_rendered"] - 1)
        x = x0 + (x1 - x0) * step / n
        y = y1 - (y1 - y0) * (float(h) - hmin) / (hmax - hmin)
        return int(round(x)), int(round(y))

    steps = rec["steps"]
    # blind band
    n_blind = rec["n_blind_legs"]
    if n_blind:
        bx, _ = px(n_blind - 1, 0)
        cv2.rectangle(img, (x0, y0), (bx, y1), (30, 24, 12), -1)
    # grid
    for hv, lab, col in ((handover, f"HANDOVER {handover:.0f}", (60, 60, 235)),
                         (rec["target_mm"], f"target {rec['target_mm']:.1f}", (60, 200, 60))):
        y = px(0, hv)[1]
        for xx in range(x0, x1, 8):
            cv2.line(img, (xx, y), (min(xx + 4, x1), y), col, 1)
        cv2.putText(img, lab, (x0 + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1,
                    cv2.LINE_AA)
    for hv in range(0, int(hmax), 20):
        y = px(0, hv)[1]
        cv2.line(img, (x0, y), (x1, y), (40, 40, 40), 1)
        cv2.putText(img, str(hv), (10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (120, 120, 120), 1)
    cv2.putText(img, "tip z (mm)", (8, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                (140, 140, 140), 1)

    cmd_pts = [px(r["step"], r["cmd_tip_mm"]) for r in steps]
    true_pts = [px(r["step"], r["truth_tip_mm"]) for r in steps]
    cv2.polylines(img, [np.array(cmd_pts, np.int32)], False, (110, 110, 110), 1, cv2.LINE_AA)
    cv2.polylines(img, [np.array(true_pts, np.int32)], False, (240, 240, 240), 2, cv2.LINE_AA)
    for r in steps:
        if r.get("phase") == "blind" and r.get("shadow_est_mm") is not None:
            cv2.circle(img, px(r["step"], r["shadow_est_mm"]), 2, (0, 170, 255), -1, cv2.LINE_AA)
        elif r.get("est_mm") is not None:
            cv2.circle(img, px(r["step"], r["est_mm"]), 3, (0, 235, 0), -1, cv2.LINE_AA)
    err = rec.get("landing_error_mm")
    colour = (0, 235, 0) if err is not None and abs(err) <= 1.5 else (0, 165, 255)
    cv2.putText(img, f"landing {err:+.2f} mm" if err is not None else "no landing",
                (x1 - 130, PANEL_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)
    cv2.putText(img, "true", (x0 + 4, PANEL_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                (240, 240, 240), 1)
    cv2.putText(img, "cmd", (x0 + 44, PANEL_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                (150, 150, 150), 1)
    cv2.putText(img, "est", (x0 + 84, PANEL_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                (0, 235, 0), 1)
    cv2.putText(img, "shadow", (x0 + 118, PANEL_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                (0, 170, 255), 1)
    return img


def build_plots(document: dict, out_path: Path) -> dict:
    runs = document["runs"]
    keys = list(runs.keys())
    widths = [PANEL_W * len(SQUARES), PANEL_H * len(keys)]
    canvas = np.full((widths[1] + 30, widths[0], 3), 12, np.uint8)
    for r, key in enumerate(keys):
        run = runs[key]
        handover = float(run["handover_tip_mm"])
        for c, sq in enumerate(SQUARES):
            panel = _panel(sq, run, handover, document["experiment"]["top_tip_mm"])
            y = r * PANEL_H + 30
            x = c * PANEL_W
            canvas[y:y + PANEL_H, x:x + PANEL_W] = panel
            if c == 0:
                cv2.putText(canvas, f"handover tip {handover:.0f} mm", (6, y - 9),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)
    return {"path": str(out_path), "shape": list(canvas.shape[:2])}


# ------------------------------------------------------------------------- gif
STRIP_H = 74


def _strip(img, row, handover, target, idx, total):
    h = STRIP_H
    w = img.shape[1]
    strip = np.full((h, w, 3), 20, np.uint8)
    blind = row["phase"] == "blind"
    accent = (0, 170, 255) if blind else (0, 235, 0)
    cv2.rectangle(strip, (0, 0), (w - 1, h - 1), accent, 1)
    label = "BLIND - no estimate consumed" if blind else "MEASURED - looping on the lattice"
    cv2.putText(strip, f"{row['square']}  leg {idx + 1}/{total}  "
                       f"cmd {row['cmd_tip_mm']:6.1f}  true {row['truth_tip_mm']:6.1f}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(strip, label, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.44, accent, 1, cv2.LINE_AA)
    est = row.get("shadow_est_mm") if blind else row.get("est_mm")
    if est is None:
        est_txt = "est   --  "
        tail = "no estimate this frame"
    elif blind:
        est_txt = f"est {est:6.1f} (ignored)"
        tail = f"measured, refused - err vs true {est - row['truth_tip_mm']:+5.2f}"
    else:
        est_txt = f"est {est:6.1f}"
        tail = f"err vs true {est - row['truth_tip_mm']:+5.2f}"
    cv2.putText(strip, f"{est_txt}  {tail}", (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 235, 0) if not blind else (0, 170, 255), 1, cv2.LINE_AA)
    # height bar 0..top
    bx0, bx1, by = w - 300, w - 14, 52
    top = max(120.0, row["cmd_tip_mm"])
    span = 130.0
    cv2.line(strip, (bx0, by), (bx1, by), (90, 90, 90), 1)
    hx = lambda v: int(bx0 + (bx1 - bx0) * min(max(v, 0.0), span) / span)  # noqa: E731
    cv2.line(strip, (hx(handover), by - 7), (hx(handover), by + 7), (60, 60, 235), 2)
    cv2.putText(strip, f"H{handover:.0f}", (hx(handover) - 10, by - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (60, 60, 235), 1)
    cv2.circle(strip, (hx(row["truth_tip_mm"]), by), 4, (240, 240, 240), -1, cv2.LINE_AA)
    if est is not None:
        cv2.drawMarker(strip, (hx(est), by), (0, 235, 0) if not blind else (0, 170, 255),
                       cv2.MARKER_TRIANGLE_UP, 7, 1)
    cv2.line(strip, (hx(target), by - 5), (hx(target), by + 5), (60, 200, 60), 1)
    return np.vstack([img, strip])


def _card(document: dict, width=920, height=470):
    img = np.zeros((height, width, 3), np.uint8)
    cv2.putText(img, "Stage 5b - handover-height descent (sim, full board, 6 squares)",
                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, "above the handover: blind, bounded commanded steps, no estimate consumed",
                (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 170, 255), 1)
    cv2.putText(img, "at/below the handover: measured each step, stop when the estimate says pickup",
                (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 235, 0), 1)
    y = 104
    for key, run in document["runs"].items():
        g = run["gates"]
        cv2.putText(img, f"handover tip {float(run['handover_tip_mm']):.0f} mm   "
                         f"verdict {g['verdict'].upper()}", (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 22
        lines = [
            (f"G1 landing  {g['G1_landing']['n_within_1p5']}/6 within +/-1.5, "
             f"worst {g['G1_landing']['worst_abs_mm']} mm", g["G1_landing"]["pass"]),
            (f"G2 aborts   {g['G2_aborts']['n_aborts']} "
             f"({len(g['G2_aborts']['unnamed_aborts'])} unnamed)", g["G2_aborts"]["pass"]),
            (f"G3 trust    {g['G3_no_trust_above_handover']['n_consumed_above_handover']} "
             f"estimates consumed above handover, "
             f"{g['G3_no_trust_above_handover']['n_shadow_estimates_refused']} refused",
             g["G3_no_trust_above_handover"]["pass"]),
            (f"G4 drift    max {g['G4_blind_drift']['stats']['max']}  "
             f"p95 {g['G4_blind_drift']['stats']['p95']} mm over "
             f"{g['G4_blind_drift']['n_legs']} blind legs", True),
            (f"G5 drive    max {max([r['min_cmd_below_target_mm'] or 0 for r in g['G1_landing']['per_square']] or [0]):.2f} mm below target",
             g["G5_no_under_drive"]["pass"]),
        ]
        for text, ok in lines:
            cv2.putText(img, ("PASS " if ok else "FAIL ") + text, (30, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                        (0, 235, 0) if ok else (0, 0, 255), 1)
            y += 19
        y += 8
    return img


def build_gif(document: dict, framedir: Path, out_path: Path) -> dict:
    import stage5_descent_tracking_gif as GIF
    frames = []
    for key, run in document["runs"].items():
        handover = float(run["handover_tip_mm"])
        for sq in SQUARES:
            rec = run["squares"].get(sq)
            if not rec or rec.get("status") != "ok":
                continue
            rows = rec["steps"]
            n = len(rows)
            first_measured = rec["n_blind_legs"]
            for i, row in enumerate(rows):
                # keep the handover frame and the landing frame whatever the thinning
                if i % 2 and i not in (0, n - 1, first_measured):
                    continue
                path = row.get("png")
                if not path or not Path(path).exists():
                    continue
                img = cv2.imread(path)
                if img is None:
                    continue
                frames.append(_strip(img, row, handover, rec["target_mm"], i, n))
    if not frames:
        raise FileNotFoundError("no frames for the GIF - run with --png")
    card = _card(document)
    card_path = framedir / "_stage5b_card.png"
    cv2.imwrite(str(card_path), card)
    frames = [card] + frames + [card]

    # Stage 5's build_gif takes *paths*; these frames are composed in memory, so
    # thin and encode here with the same encoder and the same 4 MB ceiling.
    keep = 1
    info = {"path": str(out_path), "bytes": None, "n_frames": len(frames),
            "dropped_every": 1, "fps": 3, "canvas": [560, 470]}
    for _ in range(6):
        subset = frames[::keep] if keep > 1 else frames
        if keep > 1 and subset[-1] is not frames[-1]:
            subset = subset + [frames[-1]]
        GIF._encode(subset, out_path, fps=3, width=560, height=470, hold_last=4)
        size = out_path.stat().st_size
        info.update({"bytes": size, "n_frames": len(subset), "dropped_every": keep})
        if size <= GIF.MAX_BYTES:
            return info
        keep += 1
    info["warning"] = f"still above {GIF.MAX_BYTES} bytes"
    return info


def _ffprobe(path: Path) -> dict:
    import subprocess
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=width,height,nb_read_frames,codec_name",
             "-show_entries", "format=duration,size", "-of", "json", str(path)],
            text=True)
        doc = json.loads(out)
        stream = (doc.get("streams") or [{}])[0]
        fmt = doc.get("format") or {}
        return {"width": stream.get("width"), "height": stream.get("height"),
                "n_frames": int(stream.get("nb_read_frames") or 0),
                "codec": stream.get("codec_name"),
                "duration_s": round(float(fmt.get("duration") or 0.0), 3),
                "bytes": int(fmt.get("size") or path.stat().st_size)}
    except Exception as error:                                   # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}", "bytes": path.stat().st_size}


# ---------------------------------------------------------------------- main
def main() -> int:
    global TOP_TIP_MM
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--handover-tip-mm", default="60,35",
                    help="one handover tip height, or a comma list to run both")
    ap.add_argument("--squares", default=None)
    ap.add_argument("--scene", default="full", choices=("full", "empty"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--png", action="store_true", help="keep annotated frames (GIF source)")
    ap.add_argument("--framedir", default=str(ROOT / "reports" / "stage5b_frames"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage5b_handover_20261130.json"))
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--pitch-policy", default="stage4_first",
                    choices=("stage4_first", "validated", "stage4"))
    ap.add_argument("--top-mm", type=float, default=TOP_TIP_MM)
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild gates, plots, md and gif from an existing JSON")
    ap.add_argument("--allow-stock-tool", action="store_true",
                    help="run with the stock gripper anyway (the intrinsics will not match)")
    ap.add_argument("--allow-fov-mismatch", action="store_true",
                    help="run even though the render FOV and the metrology intrinsics disagree")
    args = ap.parse_args()

    TOP_TIP_MM = float(args.top_mm)
    handovers = [float(s) for s in str(args.handover_tip_mm).split(",") if s.strip()]
    squares = list(SQUARES) if not args.squares else [s.strip() for s in args.squares.split(",")]

    out_path = Path(args.out)
    framedir = Path(args.framedir)
    report_md = out_path.with_suffix(".md")
    plots_png = out_path.parent / "stage5b_handover_plots.png"
    gif_path = out_path.parent / "stage5b_handover_ckpt1.gif"

    if args.report_only:
        document = json.loads(out_path.read_text())
        _finalise(document, out_path, report_md, plots_png, gif_path, framedir, args.no_gif)
        return 0

    cal = json.loads(CALIBRATION.read_text())
    camera_in_tool = np.asarray(cal["camera_in_tool"], float)
    dist = np.asarray(cal.get("distortion", [0, 0, 0, 0, 0]), float)

    import chess
    from chess_sim.config import EnvConfig
    from chess_sim.env import ChessSimEnv
    import chess_sim.gripper as GRIP

    camera_check = _camera_check(GRIP.KIND)
    print(f"camera check: tool {camera_check['tool_kind']}, fovy "
          f"{camera_check['fovy_deg']:.4f} deg -> f {camera_check['f_from_fovy_px']:.1f} px, "
          f"intrinsics {camera_check['f_intrinsics_px']:.1f} px, ratio "
          f"{camera_check['ratio']:.4f} ({'match' if camera_check['match'] else 'MISMATCH'})",
          flush=True)
    if not camera_check["match"] and not args.allow_fov_mismatch:
        raise SystemExit(
            "\nThe rendered wrist camera does not match the metrology intrinsics:\n"
            f"  tool {camera_check['tool_kind']}, fovy {camera_check['fovy_deg']:.2f} deg "
            f"-> f {camera_check['f_from_fovy_px']:.0f} px\n"
            f"  stage4_grid_metrology_common.camera_matrix -> f "
            f"{camera_check['f_intrinsics_px']:.0f} px (ratio {camera_check['ratio']:.3f})\n"
            "Every height would read off by that ratio and the loop would stop early,\n"
            "confidently.  Run with the B5 reference tool, as Stage 3/4/5 did:\n"
            "  ROBOT_GRIPPER=cad_parallel \\\n"
            "  ROBOT_GRIPPER_ASSETS=$HOME/robot-arm-sim/.private/gripper-assets-5y\n"
            "(the v5 pack; `.private/gripper-assets` is the older mount and gives\n"
            "mount_gap 141.8 mm against the receipts' 158.745 mm)\n"
            "(or pass --allow-fov-mismatch to measure the mismatch itself).\n")

    ref_env = ChessSimEnv(EnvConfig()); ref_env.reset(chess.STARTING_FEN)
    constants = S3.reference_constants(ref_env, camera_in_tool)
    constants["camera_in_tool"] = camera_in_tool.tolist()
    parked_tip = float((ref_env.data.site_xpos[ref_env.ik.site][2] - ref_env.board.top) * 1000.0)
    # The arm's home pose is a different, much higher pose: measure it after, the
    # same way Stage 5 did, so the two receipts' geometry can be compared.
    import mujoco as _mj
    ref_env.data.qpos[ref_env._joint_qpos[:5]] = np.radians(
        np.asarray(ref_env.home_pose(), float)[:5])
    _mj.mj_forward(ref_env.model, ref_env.data)
    home_tip = float((ref_env.data.site_xpos[ref_env.ik.site][2] - ref_env.board.top) * 1000.0)
    home_cam = float((ref_env.data.cam_xpos[
        _mj.mj_name2id(ref_env.model, _mj.mjtObj.mjOBJ_CAMERA, "wrist")][2]
                      - ref_env.board.top) * 1000.0)
    ref_env.close(); del ref_env
    print(f"constants: mount gap {constants['mount_gap_mm']} mm, "
          f"parked tip {parked_tip:.1f} mm, home tip {home_tip:.1f} mm", flush=True)

    env_check = _environment_check(constants, parked_tip, home_tip, home_cam)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = out_path.with_suffix(".jsonl"); receipt.write_text("")
    if args.png:
        framedir.mkdir(parents=True, exist_ok=True)

    document = {
        "schema": "stage5b-handover-descent/1",
        "ts": time.time(), "host": os.uname().nodename, "git": _git_rev(),
        "experiment": {
            "scene": args.scene, "squares": squares,
            "handovers_tip_mm": handovers,
            "top_tip_mm": TOP_TIP_MM,
            "blind_step_mm": BLIND_STEP_MM, "measure_step_mm": MEASURE_STEP_MM,
            "under_drive_allow_mm": UNDER_DRIVE_MM, "max_retries": 2,
            "gate_definitions": GATES,
            "intrinsics": list(np.asarray(G.camera_matrix()).ravel()[[0, 4, 2, 5]]),
            "square_mm": G.SQUARE_MM, "distortion": dist.tolist(),
            "parked_pose_tip_mm": round(parked_tip, 3),
            "home_pose_tip_mm": round(home_tip, 3),
            "home_pose_cam_mm": round(home_cam, 3),
            "workers": args.workers, "chunk": args.chunk,
            "pitch_policy": args.pitch_policy,
            "reuse": "stage5_descent_tracking._measure + stage5 metrology + "
                     "stage5_descent_tracking_common.stop_rule",
        },
        "constants": constants,
        "env_check": env_check,
        "camera_check": camera_check,
        "runs": {},
    }

    started = time.perf_counter()
    for handover in handovers:
        print(f"=== handover tip {handover:.1f} mm ===", flush=True)
        tasks = [(handover, sq) for sq in squares]
        records = _run_pool(tasks, args.scene, constants, dist, args.png, str(framedir),
                            args.workers, args.chunk, receipt, f"h{int(handover)}",
                            args.serial, args.pitch_policy)
        key = f"{handover:g}"
        document["runs"][key] = {
            "handover_tip_mm": handover,
            "squares": {r["square"]: r for r in records},
            "gates": evaluate(records, handover, squares),
        }
        _write_json(out_path, document)
        print(f"handover {handover:.0f}: {document['runs'][key]['gates']['verdict']} "
              f"({time.perf_counter() - started:.0f}s) -> {out_path}", flush=True)

    document["comparison"] = compare(document["runs"])
    document["elapsed_s"] = round(time.perf_counter() - started, 1)
    _write_json(out_path, document)
    _finalise(document, out_path, report_md, plots_png, gif_path, framedir, args.no_gif)
    print(f"\nwrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB) in "
          f"{time.perf_counter() - started:.0f}s", flush=True)
    return 0


def _finalise(document, out_path, report_md, plots_png, gif_path, framedir, no_gif):
    document.setdefault("comparison", compare(document["runs"]))
    for key, run in document["runs"].items():
        run["gates"] = evaluate(list(run["squares"].values()),
                                float(run["handover_tip_mm"]),
                                document["experiment"]["squares"])
    document["artifacts"] = {}
    document["artifacts"]["plots"] = build_plots(document, plots_png)
    if not no_gif:
        try:
            document["artifacts"]["gif"] = build_gif(document, framedir, gif_path)
            document["artifacts"]["gif"]["ffprobe"] = _ffprobe(gif_path)
        except FileNotFoundError as error:
            document["artifacts"]["gif"] = {"error": str(error)}
            print(f"gif skipped: {error}", flush=True)
    document["comparison"] = compare(document["runs"])
    _write_json(out_path, document)
    import stage5b_handover_report as R
    R.write_report(document, report_md)
    print(f"report -> {report_md}", flush=True)
    for key, run in document["runs"].items():
        g = run["gates"]
        print(f"handover {key}: {g['verdict']}  G1 {g['G1_landing']['n_within_1p5']}/6 "
              f"worst {g['G1_landing']['worst_abs_mm']}  G2 aborts {g['G2_aborts']['n_aborts']}  "
              f"G3 above {g['G3_no_trust_above_handover']['n_consumed_above_handover']}  "
              f"G4 max {g['G4_blind_drift']['stats']['max']}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
