"""Stage 4 - square-lattice metrology from edges, on the BC-250 simulator.

Measures the wrist camera's height above the printed board from the board's own
square lattice (28 mm cells) using **edges only**: no marker decode and no
ChArUco corners.  The geometry lives in ``stage4_grid_metrology_common``; this
module is the simulator harness - it reuses Stage 3's worker/pose machinery so
the results are directly comparable, and it renders the two required passes
(clean, and synthetic C270 barrel distortion + undistort).

Two scenes (``full`` = 32 pieces, ``empty`` control), the same 23 squares as
Stage 3, two passes.  Bounded workers, chunked with an incremental receipt per
chunk, RSS logged.  Simulation only: no arm motion outside the simulator, no
gripper, no /move, no /scan.

Pre-declared gates (written before the run, not moved afterwards):
    * pass 1 (clean) height accuracy: p50 <= 1.0, p95 <= 2.0, max <= 3.0 mm;
    * pass 2 (distorted) the same numbers, reported separately;
    * coverage: an estimate at every one of the 23 squares, in both scenes;
    * per-square lattice integrity table; and
    * a naive median-spacing baseline on the same squares for contrast.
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

import stage3_1dof_height as S3          # reuse the sim harness verbatim
import stage4_grid_metrology_common as G

CALIBRATION = ROOT / ".private" / "phase11d" / "calibration.json"

# ------------------------------------------------------------------ gates
GATES = {
    "height_accuracy": {"p50_mm": 1.0, "p95_mm": 2.0, "max_mm": 3.0},
    "coverage": "a height estimate at every one of the 23 squares, in both scenes",
    "lattice_integrity": "per square: segments, VP rejections, lines/family, "
                         "index span, spacing regularity, homography RMS, gap detected",
    "honesty": "naive median-spacing baseline reported on the same squares",
}

SQUARES = S3.SQUARES
CLASSES = S3.CLASSES
PIECE_OF = {"p": "pawn", "r": "rook", "n": "knight",
            "b": "bishop", "q": "queen", "k": "king"}

#: The tool is posed at a piece grasp height, so a correct tip estimate must land
#: in this hardware envelope (empty-square nominal 16 mm, tallest king 38.3 mm).
#: A grossly wrong lattice (e.g. a 3x pitch error) shows up here and is rejected
#: with its value recorded, rather than silently reported as a real height.
PLAUSIBLE_TIP_MM = (-10.0, 60.0)

_STATE: dict = {}


def _init_worker(scene: str, constants: dict, dist, make_png: bool, framedir: str):
    S3._init_worker(scene, constants)
    _STATE.update(K=np.asarray(G.camera_matrix(), float),
                  dist=np.asarray(dist, float),
                  make_png=bool(make_png), framedir=framedir)


# ------------------------------------------------------------------ drawing
def _draw_line(img, l, colour, thick=1):
    a, b, c = l
    h, w = img.shape[:2]
    if abs(b) >= abs(a):
        pts = [(int(x), int(round(-(a * x + c) / b))) for x in (0, w - 1)]
    else:
        pts = [(int(round(-(b * y + c) / a)), int(y)) for y in (0, h - 1)]
    cv2.line(img, pts[0], pts[1], colour, thick, cv2.LINE_AA)


def annotate(frame_rgb, res, caption):
    img = cv2.cvtColor(np.asarray(frame_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR).copy()
    dbg = res.get("_debug")
    if dbg:
        segs = dbg["segments"]
        for k in dbg["family_A"]:
            s = segs[k]
            cv2.line(img, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (0, 200, 0), 1, cv2.LINE_AA)
        for k in dbg["family_B"]:
            s = segs[k]
            cv2.line(img, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (255, 120, 0), 1, cv2.LINE_AA)
        for k in dbg["rejected"]:
            s = segs[k]
            cv2.line(img, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (120, 120, 210), 1, cv2.LINE_AA)
        for idx, cl, _r in dbg["lines_A"]:
            _draw_line(img, cl.line, (0, 255, 255), 1)
        for idx, cl, _r in dbg["lines_B"]:
            _draw_line(img, cl.line, (0, 255, 255), 1)
        # reprojected lattice intersections
        for ia, cla, _ in dbg["lines_A"]:
            for ib, clb, _ in dbg["lines_B"]:
                p = G._intersect(cla.line, clb.line)
                if p is None:
                    continue
                x, y = int(round(p[0])), int(round(p[1]))
                if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                    cv2.drawMarker(img, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
    pad = 6
    strip = np.zeros((max(int(14 * len(caption) + 2 * pad), 1), img.shape[1], 3), np.uint8)
    for i, line in enumerate(caption):
        cv2.putText(strip, line, (pad, pad + 12 + i * 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([strip, img])


# ------------------------------------------------------------------ one square
def run_square(task: tuple) -> dict:
    scene, square, pass_name = task
    env = S3._STATE["env"]
    chess = S3._STATE["chess"]
    Camera = S3._STATE["Camera"]
    const = S3._STATE["constants"]
    K = _STATE["K"]
    dist = _STATE["dist"]
    camera_in_tool = np.asarray(const["camera_in_tool"], float)
    mount_delta = np.asarray(const["mount_delta_tool_mm"], float)

    started = time.perf_counter()
    rec = {"scene": scene, "square": square, "pass": pass_name,
           "classes": CLASSES.get(square, []), "parity": S3.H.parity(square)}
    try:
        piece = env.position.piece_at(chess.parse_square(square))
        piece_name = piece.symbol().lower() if piece else None
        grasp = S3.grasp_height_mm(PIECE_OF.get(piece_name))
        rec.update(piece=piece_name, grasp_mm=grasp,
                   worker_build_s=S3._STATE.get("build_s"))

        res = S3._goto(square, grasp)
        st = S3._state()
        frame = env.render(camera=Camera.WRIST)
        gray = cv2.cvtColor(np.asarray(frame, np.uint8), cv2.COLOR_RGB2GRAY)
        truth_cam = (st["cam"][2] - env.board.top) * 1000.0
        truth_tip = (st["tip"][2] - env.board.top) * 1000.0

        if pass_name == "distorted":
            distorted = G.distort_image(gray, K, dist)
            det_gray = G.undistort_image(distorted, K, dist)
        else:
            distorted = None
            det_gray = gray

        r = G.measure_grid(det_gray, K)
        naive = G.naive_median_spacing(det_gray, K)

        rec.update(
            ik_error_mm=round(res.position_error * 1000.0, 3),
            truth_tip_mm=round(float(truth_tip), 3),
            truth_cam_mm=round(float(truth_cam), 3),
        )
        # method result
        rec["grid"] = {
            "ok": bool(r.get("ok")),
            "reason": r.get("reason"),
            "plane_distance_mm": r.get("plane_distance_mm"),
            "rejected_plane_distance_mm": r.get("rejected_plane_distance_mm"),
            "pitch_px": r.get("pitch_px"),
            "pitch_method": (r.get("pitch_pooled") or {}).get("method"),
            "pitch_agreement": r.get("pitch_agreement"),
            "n_segments": r.get("n_segments"),
            "n_family_A": r.get("n_family_A"),
            "n_family_B": r.get("n_family_B"),
            "n_vp_rejected": r.get("n_vp_rejected"),
            "vp": r.get("vp"),
            "lattice_A": r.get("lattice_A"),
            "lattice_B": r.get("lattice_B"),
            "homography": {k: v for k, v in (r.get("homography") or {}).items()
                           if k in ("ok", "reason", "rms_px", "n_points", "n_inliers")},
        }
        rec["naive"] = naive
        # height conversion (camera distance -> tip height), Stage-3 rule
        if r.get("ok"):
            h_cam = float(r["plane_distance_mm"])
            rec["grid"]["h_cam_mm"] = round(h_cam, 3)
            rec["grid"]["h_cam_error_mm"] = round(h_cam - truth_cam, 3)
            h_tip = S3._tip_height_from_camera_height(h_cam, st["R_tip"],
                                                      camera_in_tool, mount_delta)
            rec["grid"]["h_tip_mm"] = round(float(h_tip), 3)
            rec["grid"]["error_mm"] = round(float(h_tip - truth_tip), 3)
            lo, hi = PLAUSIBLE_TIP_MM
            if not (lo <= h_tip <= hi):
                # Hardware-envelope sanity: this cannot be a grasp-pose tip height.
                rec["grid"]["ok"] = False
                rec["grid"]["reason"] = (f"implausible tip height {h_tip:.1f} mm "
                                         f"(outside {lo:.0f}..{hi:.0f})")
                rec["grid"]["rejected_tip_mm"] = round(float(h_tip), 3)
        else:
            rec["grid"]["h_tip_mm"] = None
            rec["grid"]["error_mm"] = None
        if naive.get("ok") and naive.get("plane_distance_mm") is not None:
            h_tip_n = S3._tip_height_from_camera_height(
                float(naive["plane_distance_mm"]), st["R_tip"], camera_in_tool, mount_delta)
            naive["h_tip_mm"] = round(float(h_tip_n), 3)
            naive["error_mm"] = round(float(h_tip_n - truth_tip), 3)

        if _STATE.get("make_png"):
            lines_used = None
            if r.get("ok"):
                la = r["lattice_A"]["n_lines"]; lb = r["lattice_B"]["n_lines"]
                lines_used = f"lines A{la}/B{lb}"
            cap = [
                f"{square} [{scene}/{pass_name}] {piece_name or 'empty'} grasp {grasp:.1f} mm",
                f"truth tip {truth_tip:6.1f} mm  est {rec['grid']['h_tip_mm']}  "
                f"err {rec['grid']['error_mm']} mm",
                (f"seg {rec['grid']['n_segments']} rej {rec['grid']['n_vp_rejected']} "
                 f"{lines_used} rms {rec['grid']['homography'].get('rms_px')} "
                 f"gaps A{rec['grid']['lattice_A'].get('n_gaps') if rec['grid']['lattice_A'] else '-'}"
                 f"/B{rec['grid']['lattice_B'].get('n_gaps') if rec['grid']['lattice_B'] else '-'}"),
            ]
            colour_frame = frame if distorted is None else np.dstack([distorted] * 3)
            ann = annotate(colour_frame, r, cap)
            fdir = Path(_STATE["framedir"]); fdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(fdir / f"stage4_{pass_name}_{scene}_{square}.png"), ann)
            if pass_name == "distorted" and distorted is not None:
                # before/after undistortion comparison frame
                before = np.dstack([distorted] * 3)
                after = cv2.cvtColor(np.asarray(det_gray, np.uint8), cv2.COLOR_GRAY2BGR)
                both = np.hstack([before, after])
                cv2.putText(both, "distorted", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.putText(both, "undistorted", (before.shape[1] + 10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imwrite(str(fdir / f"stage4_beforeafter_{scene}_{square}.png"), both)
            rec["png"] = str(fdir / f"stage4_{pass_name}_{scene}_{square}.png")

        rec["status"] = "ok"
    except Exception as error:                       # never lose a square silently
        rec["status"] = "error"
        rec["error"] = f"{type(error).__name__}: {error}"
        rec["traceback"] = traceback.format_exc()[-1200:]
    rec["rss_mb"] = S3._rss_mb() if hasattr(S3, "_rss_mb") else None
    rec["seconds"] = round(time.perf_counter() - started, 2)
    return rec


def _dispatch(task):
    return run_square(task)


# ------------------------------------------------------------------ aggregation
def stats(values):
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) == 0:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}
    return {"n": int(len(v)), "p50": round(float(np.percentile(v, 50)), 3),
            "p95": round(float(np.percentile(v, 95)), 3),
            "max": round(float(np.max(np.abs(v))), 3),
            "mean": round(float(np.mean(v)), 3)}


def summarise(records, scene, pass_name):
    sub = [r for r in records if r["scene"] == scene and r["pass"] == pass_name]
    ok = [r for r in sub if r.get("status") == "ok" and r["grid"]["ok"]]
    errs = [r["grid"]["error_mm"] for r in ok]
    naive_errs = [r["naive"].get("error_mm") for r in sub
                  if r["naive"].get("ok") and r["naive"].get("error_mm") is not None]
    failures = [{"square": r["square"], "reason": r["grid"].get("reason")}
                for r in sub if not (r.get("status") == "ok" and r["grid"]["ok"])]
    st = stats(errs)
    gate = GATES["height_accuracy"]
    passed = (st["n"] > 0 and st["p50"] <= gate["p50_mm"] and st["p95"] <= gate["p95_mm"]
              and st["max"] <= gate["max_mm"])
    return {
        "scene": scene, "pass": pass_name, "n_squares": len(sub),
        "n_estimates": len(ok),
        "coverage_ok": len(ok) == len(sub) and len(sub) > 0,
        "failures": failures,
        "stats": st,
        "gate_height_accuracy": "pass" if passed else "fail",
        "naive": {"stats": stats(naive_errs), "n": len(naive_errs)},
        "per_square": [{
            "square": r["square"], "piece": r.get("piece"),
            "truth_tip_mm": r.get("truth_tip_mm"),
            "h_tip_mm": r["grid"].get("h_tip_mm"), "error_mm": r["grid"].get("error_mm"),
            "segments": r["grid"].get("n_segments"),
            "vp_rejected": r["grid"].get("n_vp_rejected"),
            "lines_A": (r["grid"].get("lattice_A") or {}).get("n_lines"),
            "lines_B": (r["grid"].get("lattice_B") or {}).get("n_lines"),
            "span_A": (r["grid"].get("lattice_A") or {}).get("index_span"),
            "span_B": (r["grid"].get("lattice_B") or {}).get("index_span"),
            "reg_A": (r["grid"].get("lattice_A") or {}).get("spacing_regularity_px"),
            "reg_B": (r["grid"].get("lattice_B") or {}).get("spacing_regularity_px"),
            "gaps_A": (r["grid"].get("lattice_A") or {}).get("n_gaps"),
            "gaps_B": (r["grid"].get("lattice_B") or {}).get("n_gaps"),
            "hms_rms_px": (r["grid"].get("homography") or {}).get("rms_px"),
            "pitch_px": r["grid"].get("pitch_px"),
            "pitch_method": r["grid"].get("pitch_method"),
            "naive_error_mm": r["naive"].get("error_mm"),
        } for r in sub],
    }


def _git_rev():
    import subprocess
    def run(*a):
        try:
            return subprocess.check_output(a, cwd=ROOT, text=True).strip()
        except Exception:
            return None
    return {"head": run("git", "rev-parse", "HEAD"),
            "subject": run("git", "log", "-1", "--pretty=%s")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", choices=("full", "empty", "both"), default="both")
    ap.add_argument("--pass", dest="pass_name", choices=("clean", "distorted", "both"),
                    default="both")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--squares", default=None, help="comma subset for a smoke/ckpt run")
    ap.add_argument("--png", action="store_true", help="write annotated frames (GIF source)")
    ap.add_argument("--framedir", default=str(ROOT / "reports" / "stage4_frames"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage4_grid_metrology_20261130.json"))
    ap.add_argument("--context", choices=("spawn", "fork"), default="spawn")
    ap.add_argument("--serial", action="store_true")
    args = ap.parse_args()

    cal = json.loads(CALIBRATION.read_text())
    camera_in_tool = np.asarray(cal["camera_in_tool"], float)
    dist = np.asarray(cal.get("distortion", [0, 0, 0, 0, 0]), float)

    squares = SQUARES if not args.squares else [s.strip() for s in args.squares.split(",")]
    scenes = ["full", "empty"] if args.scene == "both" else [args.scene]
    passes = ["clean", "distorted"] if args.pass_name == "both" else [args.pass_name]

    # reference constants in a throwaway process (mount calibration, once)
    import chess
    from chess_sim.config import EnvConfig
    from chess_sim.env import ChessSimEnv
    ref_env = ChessSimEnv(EnvConfig()); ref_env.reset(chess.STARTING_FEN)
    constants = S3.reference_constants(ref_env, camera_in_tool)
    constants["camera_in_tool"] = camera_in_tool.tolist()
    ref_env.close(); del ref_env

    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = out_path.with_suffix(".jsonl"); receipt_path.write_text("")
    records, started = [], time.perf_counter()
    context = mp.get_context(args.context)

    for scene in scenes:
        tasks = [(scene, sq, ps) for ps in passes for sq in squares]
        total_done = 0
        if args.serial:
            _init_worker(scene, constants, dist, args.png, args.framedir)
            for i in range(0, len(tasks), args.chunk):
                batch = [run_square(t) for t in tasks[i:i + args.chunk]]
                records.extend(batch); total_done += len(batch)
                with receipt_path.open("a") as fh:
                    for r in batch:
                        fh.write(json.dumps(r, default=float) + "\n")
                print(f"[{scene}] chunk {i // args.chunk + 1}: {total_done}/{len(tasks)} "
                      f"({time.perf_counter() - started:.0f}s) "
                      f"statuses {[r.get('status') for r in batch]}", flush=True)
            continue
        with context.Pool(processes=max(1, args.workers), initializer=_init_worker,
                          initargs=(scene, constants, dist, args.png, args.framedir)) as pool:
            for i in range(0, len(tasks), args.chunk):
                batch = pool.map(_dispatch, tasks[i:i + args.chunk])
                records.extend(batch); total_done += len(batch)
                with receipt_path.open("a") as fh:
                    for r in batch:
                        fh.write(json.dumps(r, default=float) + "\n")
                print(f"[{scene}] chunk {i // args.chunk + 1}: {total_done}/{len(tasks)} "
                      f"({time.perf_counter() - started:.0f}s) "
                      f"statuses {[r.get('status') for r in batch]} "
                      f"rss {[r.get('rss_mb') for r in batch]}", flush=True)

    summaries = [summarise(records, sc, ps) for sc in scenes for ps in passes]
    document = {
        "schema": "stage4-grid-metrology/1",
        "ts": time.time(), "host": os.uname().nodename, "git": _git_rev(),
        "experiment": {
            "scenes": scenes, "passes": passes, "squares": squares,
            "classes": CLASSES, "gates": GATES,
            "intrinsics": list(G.camera_matrix().ravel()[[0, 4, 2, 5]]),
            "square_mm": G.SQUARE_MM,
            "distortion": dist.tolist(),
            "workers": args.workers, "chunk": args.chunk,
        },
        "constants": constants,
        "summaries": summaries,
        "records": records,
    }
    out_path.write_text(json.dumps(document, indent=2, default=float) + "\n")
    print(f"\nwrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB) in "
          f"{time.perf_counter() - started:.0f}s", flush=True)
    for s in summaries:
        st = s["stats"]
        print(f"[{s['scene']}/{s['pass']}] n={st['n']} p50={st['p50']} p95={st['p95']} "
              f"max={st['max']} coverage={s['coverage_ok']} gate={s['gate_height_accuracy']} "
              f"| naive p50={s['naive']['stats']['p50']} max={s['naive']['stats']['max']}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
