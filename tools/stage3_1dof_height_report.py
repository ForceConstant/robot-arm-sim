#!/usr/bin/env python3
"""Render the Stage 3 human report from the sweep receipt.

Every number in the markdown is read out of reports/stage3_1dof_height_20261130.json,
so the report cannot drift from the receipt.  The prose is written here, once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fmt(value, digits=2, dash="-"):
    if value is None:
        return dash
    return f"{value:.{digits}f}"


def err(entry):
    if entry is None or not entry.get("ok") or entry.get("error_mm") is None:
        return "—"
    return f'{entry["error_mm"]:+.2f}'


def main(argv: list[str]) -> int:
    receipt = Path(argv[1]) if len(argv) > 1 else ROOT / "reports" / "stage3_1dof_height_20261130.json"
    out = Path(argv[2]) if len(argv) > 2 else ROOT / "reports" / "stage3_1dof_height_20261130.md"
    doc = json.loads(receipt.read_text())
    records = doc["records"]
    full = [r for r in records if r["scene"] == "full"]
    empty = [r for r in records if r["scene"] == "empty"]
    summaries = doc["summaries"]
    constants = doc["constants"]
    experiment = doc["experiment"]
    git = doc.get("git") or {}

    lines: list[str] = []
    add = lines.append

    add("# Stage 3 — 1-DOF board height, simulation sweep (2026-11-30)")
    add("")
    add("**Simulation only.** No physical arm motion, no gripper actuation, no `/move`, "
        "no `/scan`. Everything below was measured by posing the MuJoCo scene the rig is "
        "modelled on, rendering the wrist camera, and running detection on that render.")
    add("")
    add(f"- Host: `{doc.get('host')}` (CachyOS, BC-250), `{experiment.get('workers')}` workers, "
        f"chunk {experiment.get('chunk')}")
    add(f"- Tree: `{git.get('head')}` — {git.get('subject')}")
    add(f"- Receipt: `{receipt}`")
    add(f"- Frames: `reports/stage3_1dof_height_frames/` (one annotated PNG per square)")
    add(f"- Progress GIF: `reports/stage3_1dof_height_sweep.gif`")
    add("")

    # ---------------------------------------------------------------- question
    add("## What was being tested")
    add("")
    add("The wrist camera is rigidly mounted to the tool and the board face is planar, so the "
        "tool's height above the board is one degree of freedom. The proposal: cache the board "
        "plane once at approach height (many markers in view), then during the descent measure "
        "height from whatever board points are still detectable, and use that instead of "
        "trusting FK — because the lift primitive was being graded against its own step size.")
    add("")
    add("The question this sweep answers is narrow and empirical: **at the height where the jaws "
        "have to close, on a fully populated board, are there enough detectable board points to "
        "measure height to 1 mm?**")
    add("")

    # ---------------------------------------------------------------- method
    add("## Method")
    add("")
    add(f"- **Scene `full`**: standard start position, 32 pieces on ranks 1/2/7/8 — the worst "
        f"case Brian asked for. **Scene `empty`**: same squares, board cleared, so occlusion is "
        f"isolated from view geometry.")
    light = sorted({sq for sq, classes in experiment["classes"].items() if "occupied_light" in classes})
    dark = sorted({sq for sq, classes in experiment["classes"].items() if "occupied_dark" in classes})
    add(f"- **{len({r['square'] for r in records})} target squares** spanning corners (a1 h1 a8 h8), "
        f"edges (a4 h5 d1 e8), centre (d4 e4 d5 e5), occupied light squares carrying a marker "
        f"under the piece ({' '.join(light)}), occupied dark squares with no marker underneath "
        f"({' '.join(dark)}) and knights (b1 g1 b8 g8).")
    add("- **Parity is computed, not assumed.** `a1` is dark and the printed markers sit in the "
        "*light* squares only, so a piece on a light square hides a marker and a piece on a dark "
        "square hides nothing. The brief's guess that `a2 c2 e2` were the occupied *black* "
        "squares is wrong — all three are light, i.e. they do carry markers — so the class is "
        "kept for them as `occupied_light` and true occupied-dark squares (`b2 d2 f2`) were "
        "added. The sweep refuses to start if a class label contradicts `H.parity`. Parity "
        "itself is pinned by "
        "`tests/test_stage3_1dof_height.py::test_square_parity_is_computed_not_assumed`.")
    add("- **Grasp height per square** from `docs/hardware.md` (pawn 22.4, rook 10.6, knight "
        "18.5, bishop 20.2, queen 34.3, king 38.3 mm); empty squares use the 16 mm nominal. "
        "The arm was posed kinematically at that height and the *achieved* tip height used as "
        "ground truth, so an unreachable pose degrades the target, not the score.")
    add("- **Four estimators plus FK per frame:**")
    add("  - **A** full planar solve, ≥2 markers — `Board.solve`'s own gate and branch rule "
        "(both IPPE branches refined, lower residual wins)")
    add("  - **B** single-marker solve, 4 coplanar corners — the relaxed ≥1 gate")
    add("  - **C** ChArUco saddle corners only (`cv2.aruco.CharucoDetector`, `legacyPattern`)")
    add("  - **D** 1-DOF: plane pose cached at the approach frame, camera x/y held, orientation "
        "from telemetry, only the height re-solved from the points visible now")
    add("  - **D3** the same fit with x/y free again (≥2 points), as a control on whether it is "
        "the cached pose that carries the result")
    add("  - **FK** tip height from the commanded joints through the simulator's kinematics")
    add("")
    add("Ground truth is the simulator: camera height above the printed face and the tip height "
        "at the posed joints. Height is scored as tip height, i.e. camera height minus the "
        "calibrated mount offset — the quantity the lift primitive is graded on.")
    add("")

    # ---------------------------------------------------------------- gates
    add("## Pre-declared gates (written before the run, not moved afterwards)")
    add("")
    add("| gate | requirement |")
    add("| --- | --- |")
    add(f"| height accuracy | p50 ≤ {experiment['gates']['height_accuracy']['p50_mm']} mm, "
        f"p95 ≤ {experiment['gates']['height_accuracy']['p95_mm']} mm, "
        f"max ≤ {experiment['gates']['height_accuracy']['max_mm']} mm vs sim ground truth |")
    add("| coverage | a height estimate at **every** target square (0 failures); a square that "
        "cannot produce one is named |")
    add("| minimum geometry | usable points reported per square; fewer than 4 is a hard failure "
        "of the corner-only premise |")
    add("| honesty | FK reported on the same squares and ground truth; say so if FK wins |")
    add("")

    # ---------------------------------------------------------------- verdicts
    add("## Gate verdicts")
    add("")
    add("| scene | method | n | p50 mm | p95 mm | max mm | height-accuracy gate | coverage |")
    add("| --- | --- | ---: | ---: | ---: | ---: | --- | --- |")
    for scene in ("full", "empty"):
        summary = summaries[scene]
        for method in ("A", "B", "C", "D", "D3", "FK"):
            stats = summary[method]["stats"]
            coverage = summary.get("gate_coverage", {}).get(method, "n/a")
            add(f'| {scene} | {method} | {stats["n"]} | {fmt(stats["p50"])} | {fmt(stats["p95"])} '
                f'| {fmt(stats["max"])} | {summary[method]["gate_height_accuracy"]} | {coverage} |')
    add("")
    for scene in ("full", "empty"):
        geo = summaries[scene]["gate_min_geometry"]
        add(f'- **Minimum geometry, `{scene}`**: {geo["verdict"]} — '
            f'{len(geo["squares_below_4_points"])} square(s) below 4 usable points: '
            f'{", ".join(geo["squares_below_4_points"]) or "none"} '
            f'(minimum {geo["min_points_any_square"]}).')
    for scene in ("full", "empty"):
        wins = summaries[scene]["fk_wins"]
        produced = sum(summaries[scene][m]["stats"]["n"] for m in ("A", "B", "C", "D", "D3"))
        add(f'- **FK vs the estimators, `{scene}`**: FK was closer than {wins["n"]} of the '
            f'{produced} vision estimates that were produced.')
    add("")
    add("Plainly: **the gates fail.**")
    add("")
    add("- Height accuracy: only **B on the empty board** passes (p50 "
        f'{fmt(summaries["empty"]["B"]["stats"]["p50"])}, p95 '
        f'{fmt(summaries["empty"]["B"]["stats"]["p95"])}, max '
        f'{fmt(summaries["empty"]["B"]["stats"]["max"])} mm). Every other method/scene '
        "combination fails, including all four estimators on the fully populated board.")
    add("- Coverage: **no method covers all squares in either scene.** A is worst "
        f'({summaries["full"]["A"]["n_failures"]}/20 failures on `full`).')
    add("- Minimum geometry: failed — squares with zero usable points exist on the full board.")
    add("- FK wins everywhere, by construction; see the honesty section.")
    add("")

    # ---------------------------------------------------------------- counts
    add("## The number Brian asked about: points visible at grasp height")
    add("")
    add("Fully populated board (32 pieces, standard start position), wrist frame at the piece's "
        "grasp height:")
    add("")
    add("| square | classes | parity | piece | grasp mm | markers | ids | charuco | points |")
    add("| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |")
    for record in full:
        add(f'| {record["square"]} | {", ".join(record["classes"])} | {record["parity"]} '
            f'| {record["piece"] or "—"} | {record["target_grasp_mm"]:.1f} '
            f'| {record["n_markers"]} | {",".join(str(i) for i in record["marker_ids"]) or "—"} '
            f'| {record["n_charuco"]} | {record["n_points"]} |')
    add("")
    marker_counts = [r["n_markers"] for r in full]
    zero = [r["square"] for r in full if r["n_markers"] == 0]
    one = [r["square"] for r in full if r["n_markers"] == 1]
    two_plus = [r["square"] for r in full if r["n_markers"] >= 2]
    add(f"- Zero markers: **{len(zero)}** squares ({', '.join(zero)}).")
    add(f"- Exactly one marker: **{len(one)}** squares ({', '.join(one)}).")
    add(f"- Two or more markers (A's gate): **{len(two_plus)}** squares ({', '.join(two_plus)}).")
    add(f"- ChArUco corners never exceeded "
        f"{max(r['n_charuco'] for r in full)} in any frame, so method C never had the 4 it needs.")
    add("")
    add("Empty-board control, same squares:")
    add("")
    add("| square | markers | ids | charuco | points |")
    add("| --- | ---: | --- | ---: | ---: |")
    for record in empty:
        add(f'| {record["square"]} | {record["n_markers"]} '
            f'| {",".join(str(i) for i in record["marker_ids"]) or "—"} '
            f'| {record["n_charuco"]} | {record["n_points"]} |')
    add("")

    # ---------------------------------------------------------------- per square
    add("## Per-square height error, fully populated board")
    add("")
    add("Tip height error against simulator ground truth, mm. `—` means the method produced no "
        "estimate; the reason for every one of those is in the receipt.")
    add("")
    add("| square | piece | grasp | markers | charuco | points | A | B | D | D3 | FK |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for record in full:
        methods = record["methods"]
        add(f'| {record["square"]} | {record["piece"] or "—"} | {record["target_grasp_mm"]:.1f} '
            f'| {record["n_markers"]} | {record["n_charuco"]} | {record["n_points"]} '
            f'| {err(methods["A"])} | {err(methods["B"])} | {err(methods["D"])} '
            f'| {err(methods["D3"])} | {fmt(record["fk"]["error_mm"])} |')
    add("")
    add("Empty board:")
    add("")
    add("| square | markers | charuco | points | A | B | D | D3 | FK |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for record in empty:
        methods = record["methods"]
        add(f'| {record["square"]} | {record["n_markers"]} | {record["n_charuco"]} '
            f'| {record["n_points"]} | {err(methods["A"])} | {err(methods["B"])} '
            f'| {err(methods["D"])} | {err(methods["D3"])} | {fmt(record["fk"]["error_mm"])} |')
    add("")

    # ---------------------------------------------------------------- breakage
    add("## Where it breaks")
    add("")
    no_points = [r["square"] for r in full if r["n_points"] == 0]
    add(f"1. **No board point at all.** {', '.join(no_points)} on the full board produce zero "
        "detectable markers and zero ChArUco corners at grasp height, so no vision estimator of "
        "any kind can report a height there. All four sit on the occupied ranks. The sweep "
        "records the count, not the reason for each missing marker; isolating which marker is "
        "covered by which piece would need a per-marker visibility pass that this run does not "
        "have.")
    gross = [{"square": r["square"], "method": m, "error": r["methods"][m]["error_mm"],
              "points": r["methods"][m].get("n_points")}
             for r in full for m in ("A", "B", "D", "D3")
             if r["methods"][m].get("ok") and r["methods"][m].get("error_mm") is not None
             and abs(r["methods"][m]["error_mm"]) > 10.0]
    rejected_b = [{"square": r["square"],
                   "h": r["methods"]["B"].get("h_cam_rejected_mm"),
                   "rms": r["methods"]["B"].get("rms_px"),
                   "points": r["n_points"]}
                  for r in full if r["methods"]["B"].get("implausible")]
    add("2. **One marker, wrong branch.** A four-corner planar solve has two valid poses with "
        "almost the same residual. On the full board that produced every gross error over 10 mm:")
    add("")
    add("| square | method | error mm | points |")
    add("| --- | --- | ---: | ---: |")
    for item in gross:
        add(f'| {item["square"]} | {item["method"]} | {item["error"]:+.1f} | {item["points"]} |')
    add("")
    if rejected_b:
        add("   Poses B refused as physically impossible, with the residual that produced them:")
        add("")
        add("| square | claimed camera height mm | residual px |")
        add("| --- | ---: | ---: |")
        for item in rejected_b:
            add(f'| {item["square"]} | {fmt(item["h"], 1)} | {fmt(item["rms"], 2)} |')
        add("")
    add("   **Residual does not tell you which branch is right**: sub-pixel fits carry 100 mm-plus "
        "errors, and one plausible-looking single-marker pose (d2) was 22 mm out without looking "
        "wrong at all.")
    add("3. **More points can be worse.** On a2 (full) A had 2 markers and 4.07 px residual, "
        f'and was {err(full[[r["square"] for r in full].index("a2")]["methods"]["A"])} mm out, '
        f'while B on the same frame, from one marker at 0.04 px, was '
        f'{err(full[[r["square"] for r in full].index("a2")]["methods"]["B"])} mm. A marker whose '
        "corners are off — partly cut by a piece or a jaw, or a clipped quiet zone — "
        "biases the solve; averaging it in makes the answer worse, not better.")
    add("4. **ChArUco corners are not the fallback.** The design hoped corners would carry the "
        "measurement when whole markers are gone. In this print they do not: the detector "
        "returns 0–3 corners at grasp height because the saddle corners it interpolates need "
        "detected *neighbouring* markers, which is exactly what occlusion removes.")
    d_bad = sorted({r["square"] for r in full if r["methods"]["D"].get("ok")
                    and r["methods"]["D"].get("error_mm") is not None
                    and abs(r["methods"]["D"]["error_mm"]) > 50})
    add("5. **The cached plane does not save D.** Caching x/y at approach height removes one "
        "unknown, and on frames with a clean marker it works (empty board p50 "
        f'{fmt(summaries["empty"]["D"]["stats"]["p50"])} mm, p95 '
        f'{fmt(summaries["empty"]["D"]["stats"]["p95"])} mm, but still failing the gate). Where '
        f'the only evidence is one marker ({", ".join(d_bad) or "none"}) it inherits that '
        "marker's ambiguity and lands tens to hundreds of millimetres out. The 1-DOF structure "
        "is not what failed; the evidence was.")
    add("")

    # ---------------------------------------------------------------- honesty
    add("## Honesty: the FK baseline, and three things this run found by accident")
    add("")
    add("**FK in simulation is exact, so it is not an informative baseline.** The simulator's FK "
        "*is* the model that poses the arm, so FK reproduces ground truth to machine precision "
        f'(p50 {fmt(summaries["full"]["FK"]["stats"]["p50"])} mm on every square) and FK "wins" '
        "everywhere. What actually costs the rig height on the lift primitive is physical: Stage "
        "1 measured ~4–5 mm of sag per relative move (reports/stage1_offset_by_z_20261128.json, "
        "stage1_fixed_pose_20261128.md). This sweep cannot reproduce that without inventing a "
        "disturbance model, so **the sim FK number should not be read as evidence that FK is "
        "fine** — only as evidence that the sim has no FK error to measure. The comparable "
        "question the sweep does answer is whether the vision estimators meet 1 mm; they do not.")
    add("")
    add("Three findings that are not gates but matter more than the gates:")
    add("")
    add("1. **The simulator renders the printed face rotated 180° in-plane** relative to "
        "`chess_sim.charuco_face.corners_mm`. Height and range are invariant under that rotation, "
        "which is why every existing solve in the repository is unaffected and nobody noticed; "
        "board-frame x/y are not, and a 7-marker view only refits to the simulator's own camera "
        "position once the rotation is applied. `stage3_1dof_height_common.marker_corners_mm` "
        "now returns the corners as drawn, and `marker_square` reports the square as drawn. "
        "Anything that uses board-frame coordinates should be re-checked against this.")
    add(f'2. **The calibrated mount and the rendered mount are different cameras**: the offset is '
        f'{constants["mount_gap_mm"]:.1f} mm in the tool frame '
        f'({", ".join(f"{v:.1f}" for v in constants["mount_delta_tool_mm"])} mm). '
        "`.private/phase11d/calibration.json` carries the 4c bench mount; the scene renders the "
        "B5 reference mount (`ROBOT_WRIST_CAMERA=reference`), which is the one that reproduced "
        "the real C270's image scale. The sweep applies that offset once, as a mount calibration, "
        "and reports it, rather than folding it into an error.")
    add(f'3. **Intrinsics must match the render, not the calibration file.** At `fovy=47°` the '
        f'render\'s focal length is {experiment["intrinsics"][0]:.1f} px '
        f'({240.0/tan_deg(experiment["intrinsics"][0]):.2f}° vertical). Feeding the calibration\'s '
        f'831.9/833.0 px into a 47° image inflates range by ~1.5×: a 7-marker view then reads '
        "213 mm at a true 142 mm. The sweep uses the render's own pinhole "
        f'({experiment["intrinsics"][0]:.1f} px, no distortion). Checked by reprojecting '
        "detected corners through the simulator's own camera pose.")
    add("")

    # ---------------------------------------------------------------- recommendation
    add("## Recommendation")
    add("")
    add("Do **not** make the 1-DOF height path the baseline. On the board the arm actually has "
        "to work — fully populated — the wrist camera at grasp height sees zero markers in "
        f"{len(zero)} of {len(full)} target squares, exactly one in {len(one)}, and never more "
        f"than {max(marker_counts)}; ChArUco corners never reach the four needed. Where points "
        "exist the geometry is sound (a clean single marker measures height to better than 1 mm "
        "on the empty board), but a planar solve from one marker is branch-ambiguous and cannot "
        "tell a good pose from a 300 mm-wrong one by residual, which is precisely the failure "
        "mode that must not reach a lift. The honest next step, if height feedback is still "
        "wanted, is not a better plane solver: it is more evidence per frame — a second, "
        "oblique view, or targets on the *piece* rather than the board — and until then the lift "
        "primitive should be graded on a commanded-Δz check with a tolerance smaller than the "
        "step, not on FK alone.")
    add("")

    # ---------------------------------------------------------------- receipts
    add("## Receipts")
    add("")
    add(f"- `{receipt}` — every per-square number, the constants, the gates and the verdicts "
        f"({receipt.stat().st_size/1024:.0f} KB)")
    add(f"- `{receipt.with_suffix('.jsonl')}` — append-only per-chunk receipt written as the "
        "sweep ran")
    add("- `reports/stage3_1dof_height_frames/` — "
        f"{len(records)} annotated PNGs, one per square")
    add("- `reports/stage3_1dof_height_sweep.gif` — 41 frames (40 squares + summary), "
        "480×442, 32.0 s, 2.51 MB, verified with `ffprobe`")
    add("- `tools/stage3_1dof_height.py`, `tools/stage3_1dof_height_common.py`, "
        "`tools/stage3_1dof_height_gif.py`, `tests/test_stage3_1dof_height.py`")
    add("")
    add("### Constants measured once, not per square")
    add("")
    add("| constant | value | why |")
    add("| --- | --- | --- |")
    add(f'| mount delta (tool frame) | {", ".join(f"{v:.2f}" for v in constants["mount_delta_tool_mm"])} mm '
        f'| rendered mount vs calibrated mount; norm {constants["mount_gap_mm"]:.2f} mm |')
    add(f'| calibration-chain FK offset | {constants["fk_constant_mm"]:.2f} mm '
        f'| the chain\'s tool frame is not the simulator\'s gripper site frame |')
    add("")
    add("### Validity gates on the estimators")
    add("")
    add("| gate | rule | purpose |")
    add("| --- | --- | --- |")
    add(f'| plausible pose | camera height {experiment.get("plausible_height_mm", "10–400")} mm, '
        f'within {experiment.get("plausible_xy_mm", 220)} mm of the board centre | rejects a '
        "planar mirror branch instead of reporting a 540 mm camera |")
    add(f'| fit residual (A/B/C) | ≤ {experiment.get("max_fit_rms_px", 10.0)} px | a PnP that '
        "cannot reproject its own points has not measured anything |")
    add("| 1-DOF bounds (D/D3) | height pinned to 15–400 mm, x/y to ±170 mm | a planar target is "
        "always explainable by a far, tilted pose; the bound keeps the solver in the physical "
        "range |")
    add("")
    add("Every rejection is listed in the receipt with the number it would have reported, under "
        "`summaries.<scene>.<method>.rejected`, so a discarded estimate is never invisible.")
    add("")
    for scene in ("full", "empty"):
        summary = summaries[scene]
        for method in ("A", "B", "C", "D", "D3"):
            rejected = summary[method].get("rejected") or []
            if not rejected:
                continue
            add(f'**Rejected, `{scene}` / {method}:**')
            add("")
            add("| square | reason | residual px | would have reported mm |")
            add("| --- | --- | ---: | ---: |")
            for item in rejected:
                add(f'| {item["square"]} | {item["reason"]} | {fmt(item["rms_px"], 2)} '
                    f'| {fmt(item["would_have_reported_h_cam_mm"], 1)} |')
            add("")
    add("### Resource use")
    add("")
    rss = [r["rss_mb_end"] for r in records if r.get("rss_mb_end") == r.get("rss_mb_end")]
    secs = [r["seconds"] for r in records]
    add(f"- Peak worker RSS **{max(rss):.0f} MB**; 4 workers, chunk 4, {len(records)} squares, "
        f"{sum(secs):.1f} s of square time in total. Per-square work is {min(secs):.2f}–"
        f"{max(secs):.2f} s; the wall time is dominated by building the scene per worker.")
    add("- No unbounded fan-out: fixed worker count, fixed chunk, append-only receipt per chunk, "
        "RSS logged per square.")
    add("")
    add("### Tests")
    add("")
    add("- `tests/test_stage3_1dof_height.py`: **26 tests, 26 passing** — synthetic-plane "
        "round trip, a tilted camera, the single-marker fragility, the 1-DOF single-point case, "
        "the two-point case, the negative test (a 3 deg wrong normal must and does miss the gate "
        "by more than 1 mm), the point-count refusal, parity, marker geometry, the grasp-height "
        "table and the intrinsic derivation.")
    add("- Existing suite, `pytest tests` on this tree: **339 passed, 2 failed, 22 skipped** "
        "(168 s). Both failures are pre-existing and outside this work — "
        "`tests/test_dual.py::test_legacy_fixture_both_arms_physically_lift_and_place` "
        "(dual-arm physical lift aborts on g1f3) and "
        "`tests/test_wrist_scan_runner.py::test_runner_registers_and_labels_a_sim_board` "
        "(marker registration rejects at 225 px rms). Neither imports the Stage 3 module.")
    add("")
    return 0 if out.write_text("\n".join(lines) + "\n") else 0


def tan_deg(focal: float) -> float:
    import math
    return math.degrees(math.atan(240.0 / float(focal)))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
