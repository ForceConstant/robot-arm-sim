"""Stage 5 - report and plots from reports/stage5_descent_20261130.json.

Writes:
    reports/stage5_descent_plots.png   one panel per square (true / grid / FK)
                                       plus a pooled error-vs-range panel
    reports/stage5_descent_20261130.md gates, tables, trend, recommendation

The analysis prose lives in reports/stage5_descent_20261130_analysis.md and is
spliced in verbatim, so the numbers in the tables stay machine-generated and the
prose stays honest about what the numbers do and do not show.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import stage5_descent_tracking_common as D  # noqa: E402

BAND_EDGES = [90, 100, 115, 130, 145, 160, 175, 190, 205]


# ------------------------------------------------------------------ plots
def _series(ax_w, ax_h, xs, ys, colour, thick=1, dash=False):
    pts = []
    for x, y in zip(xs, ys):
        if x is None or y is None:
            continue
        pts.append((x, y))
    if len(pts) > 1:
        cv2.polylines(ax_w, [np.array(pts, np.int32)], False, colour, thick,
                      cv2.LINE_AA)


def panel(w, h, title, series, ylim, ylabel, target=None, xticks=None):
    img = np.full((h, w, 3), 18, np.uint8)
    L, R, T, B = 46, 10, 22, 26
    pw, ph = w - L - R, h - T - B
    y0, y1 = ylim

    def X(i):
        return int(L + (pw - 1) * i / max(1, (xticks or 14) - 1))

    def Y(v):
        v = min(max(v, y0), y1)
        return int(T + (ph - 1) * (1.0 - (v - y0) / max(1e-6, (y1 - y0))))

    cv2.putText(img, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    # grid
    for k in range(5):
        yy = Y(y0 + (y1 - y0) * k / 4.0)
        cv2.line(img, (L, yy), (w - R, yy), (48, 48, 48), 1)
        lab = f"{y0 + (y1 - y0) * k / 4.0:5.0f}"
        cv2.putText(img, lab, (4, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 150, 150), 1, cv2.LINE_AA)
    if target is not None and y0 <= target <= y1:
        cv2.line(img, (L, Y(target)), (w - R, Y(target)), (0, 0, 180), 1)
    for i in range(0, (xticks or 14), 3):
        cv2.line(img, (X(i), T), (X(i), T + ph), (34, 34, 34), 1)
        cv2.putText(img, str(i), (X(i) - 3, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(img, ylabel, (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (120, 120, 120), 1, cv2.LINE_AA)
    for xs, ys, colour, thick in series:
        _series(img, xs, ys, colour, thick)
        for x, y in zip(xs, ys):
            if x is not None and y is not None and y0 <= y <= y1:
                cv2.circle(img, (X(x), Y(y)), 2, colour, -1, cv2.LINE_AA)
    return img


def build_plots(doc, out_path: Path):
    squares = doc["experiment"]["squares"]
    pa = {(r["square"], r["pass"]): r for r in doc["phase_a"]["records"]}
    pw, ph = 430, 250
    panels = []
    for sq in squares:
        rec = pa.get((sq, "clean"))
        if not rec:
            continue
        steps = rec["steps"]
        xs = [s["step"] for s in steps]
        series = [
            (xs, [s["truth_tip_mm"] for s in steps], (240, 240, 240), 2),
            (xs, [s["grid"].get("h_tip_mm") for s in steps], (80, 240, 80), 1),
            (xs, [s.get("fk_chain_mm") for s in steps], (60, 170, 255), 1),
        ]
        ymax = max([s["truth_tip_mm"] for s in steps] + [5]) + 8
        panels.append(panel(pw, ph, f"{sq}  (clean)  target {rec['target_mm']:.1f} mm",
                            series, (0, ymax), "mm", target=rec["target_mm"],
                            xticks=len(steps)))
    while len(panels) < 6:
        panels.append(np.full((ph, pw, 3), 18, np.uint8))
    row1 = np.hstack(panels[0:3])
    row2 = np.hstack(panels[3:6])

    # pooled error vs true camera height
    wide_w = pw * 3
    wid = np.full((ph + 30, wide_w, 3), 18, np.uint8)
    L, R, T, B = 50, 14, 30, 30
    pw2, ph2 = wide_w - L - R, ph + 30 - T - B
    xlim = (90.0, 210.0)
    ylim = (-8.0, 8.0)

    def X(v):
        return int(L + (pw2 - 1) * (v - xlim[0]) / (xlim[1] - xlim[0]))

    def Y(v):
        v = min(max(v, ylim[0]), ylim[1])
        return int(T + (ph2 - 1) * (1.0 - (v - ylim[0]) / (ylim[1] - ylim[0])))

    cv2.putText(wid, "tip-height error vs TRUE camera height, all six squares, all steps",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    for k in range(5):
        yy = Y(ylim[0] + (ylim[1] - ylim[0]) * k / 4.0)
        cv2.line(wid, (L, yy), (wide_w - R, yy), (48, 48, 48), 1)
        cv2.putText(wid, f"{ylim[0] + (ylim[1] - ylim[0]) * k / 4.0:+5.1f}",
                    (6, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150, 150, 150), 1, cv2.LINE_AA)
    for v in range(90, 215, 20):
        cv2.line(wid, (X(v), T), (X(v), T + ph2), (34, 34, 34), 1)
        cv2.putText(wid, str(v), (X(v) - 6, ph + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                    (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(wid, "true camera height, mm", (wide_w - 190, ph + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (160, 160, 160), 1, cv2.LINE_AA)
    for ps, colour in (("clean", (80, 240, 80)), ("distorted", (255, 160, 60))):
        for rec in doc["phase_a"]["records"]:
            if rec["pass"] != ps:
                continue
            pts = [(X(s["truth_cam_mm"]), Y(s["grid"]["error_mm"]))
                   for s in rec["steps"] if s["grid"].get("error_mm") is not None]
            for p in pts:
                cv2.circle(wid, p, 3, colour, -1, cv2.LINE_AA)
    cv2.putText(wid, "clean", (L + 6, T + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 240, 80), 1, cv2.LINE_AA)
    cv2.putText(wid, "C270-distorted", (L + 60, T + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 160, 60), 1, cv2.LINE_AA)
    cv2.putText(wid, "true tip  (white)   grid estimate (green)   FK chain (orange)   target (red)",
                (8, ph + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (170, 170, 170), 1, cv2.LINE_AA)

    canvas = np.vstack([row1, row2, wid])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


# ------------------------------------------------------------------ tables
def band_table(records):
    bands = {}
    for rec in records:
        for s in rec.get("steps", []):
            if not s.get("est_ok"):
                continue
            h = s["truth_cam_mm"]
            for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:]):
                if lo <= h < hi:
                    bands.setdefault((rec["pass"], lo, hi), []).append(s["grid"]["error_mm"])
                    break
    lines = ["| camera height band (mm) | pass | n | p50 | p95 | max |",
             "| --- | --- | --- | --- | --- | --- |"]
    for ps in ("clean", "distorted"):
        for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:]):
            vals = bands.get((ps, lo, hi))
            if not vals:
                continue
            st = D.stats(vals)
            lines.append(f"| {lo}-{hi} | {ps} | {st['n']} | {st['p50']:+.2f} | "
                         f"{st['p95']:.2f} | {st['max']:.2f} |")
    return "\n".join(lines)


def per_square_table(records, passes):
    lines = ["| square | piece | target mm | pass | n est | p50 | p95 | max | "
             "final step truth | final est | final err |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    index = {(r["square"], r["pass"]): r for r in records}
    squares = []
    for r in records:
        if r["square"] not in squares:
            squares.append(r["square"])
    for sq in squares:
        for ps in passes:
            rec = index.get((sq, ps))
            if not rec:
                continue
            errs = [s["grid"]["error_mm"] for s in rec["steps"] if s.get("est_ok")]
            st = D.stats(errs)
            last = rec["steps"][-1] if rec["steps"] else {}
            lines.append(
                f"| {sq} | {rec.get('piece') or 'empty'} | {rec['target_mm']:.1f} | {ps} | "
                f"{st['n']}/{len(rec['steps'])} | {st['p50']:+.2f} | {st['p95']:.2f} | "
                f"{st['max']:.2f} | {last.get('truth_tip_mm'):.2f} | "
                f"{last.get('grid', {}).get('h_tip_mm')} | "
                f"{last.get('grid', {}).get('error_mm')} |")
    return "\n".join(lines)


def ffprobe(path: Path) -> dict:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=width,height,nb_read_frames,duration,codec_name",
             "-of", "json", str(path)], text=True)
        st = json.loads(out)["streams"][0]
        return {"width": int(st["width"]), "height": int(st["height"]),
                "frames": int(st.get("nb_read_frames", 0)),
                "duration_s": round(float(st.get("duration", 0.0)), 2),
                "codec": st.get("codec_name"),
                "bytes": path.stat().st_size}
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(ROOT / "reports" / "stage5_descent_20261130.json"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage5_descent_20261130.md"))
    ap.add_argument("--plots", default=str(ROOT / "reports" / "stage5_descent_plots.png"))
    ap.add_argument("--analysis", default=str(ROOT / "reports" /
                                              "stage5_descent_20261130_analysis.md"))
    args = ap.parse_args()

    doc = json.loads(Path(args.json).read_text())
    exp = doc["experiment"]
    passes = exp["passes"]
    plots = build_plots(doc, Path(args.plots))

    parts = []
    parts.append(f"""# Stage 5 - descent tracking from approach height to pickup height (2026-11-30)

Brian:

> "How about a test where it demonstrates going from home height to pickup height
> and compares the actual sim height and calculated height from grid"

Simulation only on the BC-250 (CachyOS).  No arm motion outside the simulator, no
gripper, no `/move`, no `/scan`.

* host `{doc['host']}`, tree at `{doc['git']['head'][:7]}` - {doc['git']['subject']}
* scene `{exp['scene']}` (32 pieces), squares {", ".join(exp['squares'])}
* ladder: {exp['n_steps']} geometric steps from {exp['top_tip_mm']:.1f} mm tip
  (camera ~199 mm) down to each square's pickup height
  (`docs/hardware.md`); Phase B steps down by <= {exp['max_step_mm']:.0f} mm
* passes: {", ".join(passes)} (the second is a synthetic C270 barrel distortion,
  undistorted with the same coefficients)
* render intrinsics f={exp['intrinsics'][0]:.1f} px, cx={exp['intrinsics'][2]:.0f},
  cy={exp['intrinsics'][3]:.0f}, 640x480
* the arm's home pose sits at {exp['home_pose_tip_mm']:.1f} mm tip
  ({exp.get('home_pose_cam_mm', 0):.1f} mm camera); the mount constants are
  identified at the parked pose ({exp.get('parked_pose_tip_mm', 0):.1f} mm tip),
  as in Stage 3/4.  The ladder starts at {exp['top_tip_mm']:.1f} mm - see below

## What was measured

At every step: commanded tip z, **true** tip z and true camera height from the
simulator, the **grid** camera height from Stage 4's edge-lattice metrology (no
markers decoded), the grid tip height after the Stage-3 mount correction, the
error, FK tip height (simulator kinematic FK and the rig's calibration-chain FK),
and the full lattice-integrity record (segments, VP rejections, lines per family,
index span, gaps, spacing regularity, homography RMS, pitch).
""")

    probe_path = ROOT / "reports" / "stage5_reach_probe_20261130.json"
    if probe_path.exists():
        probe = json.loads(probe_path.read_text())
        parts.append(f"""## Why the ladder starts at {exp['top_tip_mm']:.1f} mm, not at home

The home pose is {exp['home_pose_tip_mm']:.1f} mm tip / {exp.get('home_pose_cam_mm', 0):.1f} mm
camera.  The arm cannot hold a pose anywhere near there over the board: asked to
place the tool at each height, IK saturates on the far rank long before that
(`reports/stage5_reach_probe_20261130.json`, IK error <= 2 mm):

| square | highest commanded tip height held to <= 2 mm |
| --- | --- |""")
        for sq, v in probe["squares"].items():
            parts.append(f"| {sq} | {v['reach_ceiling_mm']} mm |")
        parts.append("")
        parts.append(f"""So the descent starts at {exp['top_tip_mm']:.1f} mm tip, which puts the
camera at ~199 mm above the face - the ~200 mm top of the range the brief asks
about - and five of six squares hold it with < 1.5 mm IK error.  `g8` physically
cannot raise its camera above ~190 mm at that rank; its IK miss is recorded at
every step (`cmd_vs_true_mm`, `ik_error_mm`) and is never scored as estimator
error.
""")

    par = doc.get("grasp_parity")
    if par:
        s4 = par["stage4_policy"]["stats"]
        mix = par["count_policy"]["stats"]
        parts.append(f"""## Parity check before trusting any descent number

The same frames, measured with Stage 4's pitch-selection rule and with the
Stage-5 rule (below).  At the pose Stage 4 validated, the Stage-5 pipeline must
reproduce Stage 4's published numbers.

| policy | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| Stage 4 rule | {s4['n']} | {s4['p50']:+.2f} | {s4['p95']:.2f} | {s4['max']:.2f} |
| Stage 5 rule (as run) | {mix['n']} | {mix['p50']:+.2f} | {mix['p95']:.2f} | {mix['max']:.2f} |

Recorded Stage 4 (`stage4_grid_metrology_20261130.json`, full/clean) was p50
-0.03, p95 0.44, max 2.02 mm on the same 23 squares.  Largest shift between the
two policies on any square: **{par['max_abs_shift_mm']} mm**.
""")

    ga = doc.get("gates_A")
    if ga:
        a1, a2, a3, a4 = (ga["A1_coverage"], ga["A2_accuracy"], ga["A3_grasp_band"],
                          ga["A4_no_index_slip"])
        parts.append("## Phase A - open-loop descent ladder\n")
        parts.append("| gate | criterion | measured | verdict |")
        parts.append("| --- | --- | --- | --- |")
        parts.append(f"| A1 coverage | an estimate at every step of every square, both passes "
                     f"| {a1['n_steps_measured']} estimates, {a1['n_failures']} missing "
                     f"| {'PASS' if a1['pass'] else 'FAIL'} |")
        parts.append(f"| A2 accuracy | p95 <= 2.0 mm, max <= 4.0 mm | p95 {a2['stats']['p95']:.2f}, "
                     f"max {a2['stats']['max']:.2f}, p50 {a2['stats']['p50']:+.2f} "
                     f"| {'PASS' if a2['pass'] else 'FAIL'} |")
        finals = [r for r in a3["final_steps"] if r["error_mm"] is not None]
        worst_final = max((abs(r["error_mm"]) for r in finals), default=None)
        parts.append(f"| A3 grasp band | final step <= 3.0 mm on every square | worst "
                     f"{worst_final} mm | {'PASS' if a3['pass'] else 'FAIL'} |")
        slips = sum(v["n_slips"] for v in a4["sequences"].values())
        nonmono = [k for k, v in a4["sequences"].items() if not v["monotonic"]]
        parts.append(f"| A4 no index slip | pitch rises monotonically with height; ~2x jump "
                     f"reported | {slips} slips, {len(nonmono)} non-monotonic sequences "
                     f"| {'PASS' if a4['pass'] else 'FAIL'} |")
        parts.append("")
        if a1["failures"]:
            parts.append("Named coverage failures:")
            for f in a1["failures"]:
                parts.append(f"* `{f['square']}` / {f['pass']} / step {f['step']}: {f['reason']}")
            parts.append("")
        parts.append("### Per square\n")
        parts.append(per_square_table(doc["phase_a"]["records"], passes))
        parts.append("")
        parts.append("### Error against range - the trend that matters\n")
        parts.append(band_table(doc["phase_a"]["records"]))
        parts.append("")

    gb = doc.get("gates_B")
    if gb:
        b5, b6 = gb["B5_landing"], gb["B6_no_under_drive"]
        parts.append("## Phase B - closed loop on the measured height\n")
        parts.append("| gate | criterion | measured | verdict |")
        parts.append("| --- | --- | --- | --- |")
        parts.append(f"| B5 landing | within +/-1.5 mm on >= 5 of 6, none worse than 3.0 "
                     f"| {b5['n_within_1p5']}/{b5['n_squares']} within 1.5 mm, worst "
                     f"{b5['worst_abs_mm']} mm | {'PASS' if b5['pass'] else 'FAIL'} |")
        parts.append(f"| B6 no under-drive | never > 2.0 mm below target; no unnamed abort "
                     f"| max {max([r['min_cmd_below_target_mm'] or 0 for r in b5['per_square']] or [0]):.2f} mm below, "
                     f"{len(b6['aborts'])} aborts | {'PASS' if b6['pass'] else 'FAIL'} |")
        parts.append("")
        parts.append("| square | piece | target | TRUE landing | landing error | stop reason | "
                     "steps | FK-chain stop would land at |")
        parts.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in b5["per_square"]:
            fk = r.get("fk_chain_stop") or {}
            fk_txt = ("no stop (never believed it arrived)" if not fk
                      else f"{fk.get('true_tip_mm'):.2f} mm ({fk.get('landing_error_mm'):+.2f})")
            parts.append(f"| {r['square']} | {r.get('piece') or 'empty'} | {r['target_mm']:.1f} | "
                         f"{r['landing_true_tip_mm']:.2f} | {r['landing_error_mm']:+.2f} | "
                         f"{r['stop_reason']} | {r['n_rendered']} | {fk_txt} |")
        parts.append("")

    analysis = Path(args.analysis)
    if analysis.exists():
        parts.append(analysis.read_text())
    else:
        parts.append("<!-- analysis pending: write reports/stage5_descent_20261130_analysis.md -->")

    parts.append("## Artifacts\n")
    gifs = [ROOT / "reports" / "stage5_descent_ckpt1.gif",
            ROOT / "reports" / "stage5_descent_ckpt2.gif"]
    parts.append(f"* plot: `{Path(args.plots).name}` (one panel per square, plus pooled "
                 f"error vs range)")
    for g in gifs:
        if g.exists():
            pr = ffprobe(g)
            parts.append(f"* `{g.name}` - {pr.get('width')}x{pr.get('height')}, "
                         f"{pr.get('frames')} frames, {pr.get('duration_s')} s, "
                         f"{pr.get('bytes', 0) / 1e6:.2f} MB, {pr.get('codec')}")
        else:
            parts.append(f"* `{g.name}` - not built")
    parts.append(f"* `{Path(args.json).name}` - every step of every square")
    parts.append("* `tools/stage5_descent_tracking.py`, `_common.py`, `_gif.py`, "
                 "`stage5_metrology.py`; `tests/test_stage5_descent_tracking.py`")
    parts.append("")

    Path(args.out).write_text("\n".join(parts) + "\n")
    print("wrote", args.out, "and", plots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
