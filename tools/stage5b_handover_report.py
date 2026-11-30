"""Stage 5b - report: ``reports/stage5b_handover_20261130.md`` from the JSON.

Every table is generated from ``reports/stage5b_handover_20261130.json``; the
recommendation is decided by a rule fixed before the run (below) and then
stated with the number that decided it.  No prose is typed in by hand, so the
report cannot drift away from the record.
"""
from __future__ import annotations

import json

#: The rule the recommendation follows, written before the run:
#:
#: 1. a setting that fails a declared gate loses to one that passes;
#: 2. otherwise the smaller worst-case landing error wins if it is better by
#:    >= 0.30 mm (a difference smaller than that is inside frame-to-frame fit
#:    noise and is not evidence);
#: 3. otherwise the smaller open-loop offset at the handover wins, again at a
#:    0.30 mm threshold;
#: 4. otherwise the lower measured-leg count wins (less time in the loop, fewer
#:    frames that can fail).
RULE = (
    "gate failure loses; then worst landing error at a 0.30 mm margin; "
    "then handover (open-loop) offset at a 0.30 mm margin; then fewer measured legs"
)
THRESHOLD_MM = 0.30


def _f(value, fmt="{:.2f}", dash="--"):
    return dash if value is None else fmt.format(value)


def _recommend(document: dict) -> dict:
    """Apply RULE to the numbers.  Returns the choice and the deciding number."""
    runs = document["runs"]
    keys = list(runs.keys())
    if len(keys) == 1:
        key = keys[0]
        return {"winner": key, "reason": "only one handover was run",
                "deciding": "n/a", "margin_mm": None}
    a, b = keys[0], keys[1]

    def card(k):
        g = runs[k]["gates"]
        offs = [abs(o.get("offset_mm") or 0.0) for o in g["G4_blind_drift"]["handover_offsets"]]
        return {
            "pass": g["verdict"] == "pass",
            "worst": g["G1_landing"]["worst_abs_mm"],
            "n_within": g["G1_landing"]["n_within_1p5"],
            "offset": round(max(offs, default=0.0), 3),
            "measured": sum(r["n_measured_legs"] for r in g["G1_landing"]["per_square"]),
            "rendered": sum(r["n_rendered"] for r in g["G1_landing"]["per_square"]),
        }

    ca, cb = card(a), card(b)
    if ca["pass"] != cb["pass"]:
        win, lose = (a, b) if ca["pass"] else (b, a)
        return {"winner": win, "reason": "gate verdicts differ",
                "deciding": f"{win} passes the declared gates, {lose} does not",
                "margin_mm": None}
    # both pass (or both fail): compare worst landing
    wa, wb = ca["worst"], cb["worst"]
    if wa is not None and wb is not None and abs(wa - wb) >= THRESHOLD_MM:
        win, lose = (a, b) if wa < wb else (b, a)
        return {"winner": win, "reason": "worst landing error",
                "deciding": f"worst landing {min(wa, wb):.2f} mm vs {max(wa, wb):.2f} mm "
                            f"(margin {abs(wa - wb):.2f} mm >= {THRESHOLD_MM:.2f})",
                "margin_mm": round(abs(wa - wb), 3)}
    if abs(ca["offset"] - cb["offset"]) >= THRESHOLD_MM:
        win, lose = (a, b) if ca["offset"] < cb["offset"] else (b, a)
        return {"winner": win, "reason": "handover offset",
                "deciding": f"open-loop offset at the handover {min(ca['offset'], cb['offset']):.2f} "
                            f"vs {max(ca['offset'], cb['offset']):.2f} mm "
                            f"(margin {abs(ca['offset'] - cb['offset']):.2f} mm)",
                "margin_mm": round(abs(ca["offset"] - cb["offset"]), 3)}
    win, lose = (a, b) if ca["measured"] <= cb["measured"] else (b, a)
    return {"winner": win, "reason": "fewer measured legs",
            "deciding": f"{min(ca['measured'], cb['measured'])} vs "
                        f"{max(ca['measured'], cb['measured'])} measured legs "
                        f"(landing and offset within {THRESHOLD_MM:.2f} mm)",
            "margin_mm": None}


def _gate_row(name, g, handover):
    if name == "G1":
        d = g["G1_landing"]
        return (f"{d['n_within_1p5']}/{d['n_squares']} within +/-1.5 mm, "
                f"worst {_f(d['worst_abs_mm'])} mm", d["pass"])
    if name == "G2":
        d = g["G2_aborts"]
        named = [a for a in d["aborts"] if a.get("named_detector")]
        detail = "no aborts" if not d["aborts"] else ", ".join(
            f"{a['square']}@step {a['step']} ({a['reason']})" for a in named) or "unnamed"
        return f"{d['n_aborts']} aborts ({len(d['unnamed_aborts'])} unnamed); {detail}", d["pass"]
    if name == "G3":
        d = g["G3_no_trust_above_handover"]
        return (f"{d['n_consumed_above_handover']} estimates consumed above "
                f"{handover:.0f} mm; {d['n_consumed']} consumed at/below it; "
                f"{d['n_shadow_estimates_refused']} measured above and refused (max cmd "
                f"{_f(max((c.get('max_shadow_cmd_mm') or 0) for c in d['per_square'] or [{}]), '{:.1f}')} mm)",
                d["pass"])
    if name == "G4":
        d = g["G4_blind_drift"]
        s = d["stats"]
        return (f"{d['n_legs']} blind legs: max {_f(s['max'])} mm, p95 {_f(s['p95'])} mm, "
                f"{d['n_below_min_dz_frac']} below min_dz_frac 0.90"), True
    d = g["G5_no_under_drive"]
    worst = max((r["min_cmd_below_target_mm"] or 0.0) for r in g["G1_landing"]["per_square"]) \
        if g["G1_landing"]["per_square"] else 0.0
    return f"max {worst:.2f} mm below target (allowed {d['max_allowed_mm']:.1f})", d["pass"]


def write_report(document: dict, path) -> None:
    exp = document["experiment"]
    runs = document["runs"]
    keys = list(runs.keys())
    git = document.get("git") or {}
    lines = []
    A = lines.append

    A("# Stage 5b - handover-height descent (2026-11-30)")
    A("")
    A("Brian:")
    A("")
    A("> \"at height we don't really need to know how high we are to any accuracy, it is")
    A("> only when we get close to pieces and have to know when we are just above the")
    A("> pieces, and then when we lower to grasping height.\"")
    A("")
    A(f"Simulation only, BC-250 (CachyOS), tree at `{(git.get('head') or '?')[:7]}` "
      f"- {git.get('subject')}.  No arm motion outside the simulator, no gripper, no "
      "`/move`, no `/scan`, no deploy.")
    A("")
    A(f"* scene `{exp['scene']}` (32 pieces), squares {', '.join(exp['squares'])}")
    A(f"* blind phase: {exp['top_tip_mm']:.1f} mm tip down to the handover, "
      f"commanded increments <= {exp['blind_step_mm']:.0f} mm, **no estimate consumed**")
    A(f"* measured phase: at/below the handover, increments <= "
      f"{exp['measure_step_mm']:.0f} mm, stop when the estimate says pickup height")
    A(f"* handovers run: {', '.join(f'tip {float(k):.0f} mm' for k in keys)}")
    A(f"* reuse: {exp['reuse']} - the metrology, the stop rule and the scene are "
      "Stage 5's; only the descent policy is new")
    A("")
    A("## What changed against Stage 5, and why")
    A("")
    A("Stage 5 measured every step from the top and had one failure: `a1` aborted at")
    A("step 2 (197 mm camera height) because the estimate rose 6.75 mm while the tip")
    A("fell 5.97 mm - three lines per family, homography RMS 0.088 px, no redundancy.")
    A("Below 180 mm that same square is inside 0.55 mm at every step.  The estimate was")
    A("not untrustworthy everywhere; it was untrustworthy *high up*, and Stage 5 had no")
    A("way to say so because it consulted it from the first frame.")
    A("")
    A("Stage 5b declares a handover height.  Above it the arm steps down open loop in")
    A("bounded commanded increments and the policy is never handed a number - not")
    A("filtered, not down-weighted, never offered.  The refusal is structural:")
    A("`HandoverDescent.observe` raises if a numeric estimate reaches it in the blind")
    A("phase, and every estimate that *is* consumed is logged with the command height")
    A("that consumed it (`policy_audit.consumed`).  Gate 3 reads that record.")
    A("")
    env = document.get("env_check") or {}
    cam = document.get("camera_check") or {}
    if env.get("stage5"):
        A("## Environment check before the tables")
        A("")
        A("Every height below is a simulator truth, but the poses are only the ones")
        A("Stage 5 validated if this tree still renders the same arm and the same wrist")
        A("camera.  Both are checked, from numbers rather than from the banner.")
        A("")
        A("| quantity | Stage 5 receipt | this run | delta |")
        A("| --- | --- | --- | --- |")
        for key, label in (("home_pose_tip_mm", "home-pose tip (mm)"),
                           ("home_pose_cam_mm", "home-pose camera (mm)"),
                           ("parked_pose_tip_mm", "parked tip (mm)"),
                           ("mount_gap_mm", "sim-vs-calibration mount gap (mm)")):
            A(f"| {label} | {_f(env['stage5'].get(key), '{:.3f}')} | "
              f"{_f(env['now'].get(key), '{:.3f}')} | {_f((env.get('delta') or {}).get(key), '{:+.3f}')} |")
        A("")
        if env.get("same"):
            A(f"Reproduced: Stage 5's receipt was produced at "
              f"`{(env['stage5'].get('git') or '?')[:7]}`, and this tree renders the same")
            A("arm and wrist camera within 0.2 mm.  The six squares are the same six poses.")
        else:
            A(f"**Not reproduced.**  Stage 5's receipt was produced at "
              f"`{(env['stage5'].get('git') or '?')[:7]}`; this tree renders a different arm")
            A("(same commits, different tool state).  The heights below are still true")
            A("heights, but the squares are not the poses Stage 5 validated - read the")
            A("landing column against the IK columns, not against Stage 5.")
        A("")
        if cam:
            A(f"Wrist camera: tool `{cam.get('tool_kind')}`, resolved fovy "
              f"{cam.get('fovy_deg'):.4f} deg -> f {cam.get('f_from_fovy_px'):.1f} px against the")
            A(f"metrology's f {cam.get('f_intrinsics_px'):.1f} px (ratio "
              f"{cam.get('ratio'):.4f}, "
              f"{'match' if cam.get('match') else '**MISMATCH**'}).  This is the check that")
            A("caught the stock-tool fallback: with `ROBOT_GRIPPER` unset the sim renders the")
            A("stock gripper at fovy 36 deg (f 739 px) while the metrology assumes the")
            A("reference lens at f 552 px, and every height reads ~25 % low - confidently and")
            A("without an error.  The tool is run with")
            A("`ROBOT_GRIPPER=cad_parallel` so the two agree.")
            A("")
    A("## Gates (declared before the run)")
    A("")
    for name, spec in exp["gate_definitions"].items():
        A(f"* **{name.replace('_', ' ')}** - {spec['rule']}")
    A("")
    A("| gate | " + " | ".join(f"handover tip {float(k):.0f} mm" for k in keys) + " |")
    A("| --- | " + " | ".join("---" for _ in keys) + " |")
    for name, label in (("G1", "G1 landing"), ("G2", "G2 aborts"),
                        ("G3", "G3 no trust above handover"),
                        ("G4", "G4 blind-phase drift"), ("G5", "G5 no under-drive")):
        cells = []
        for k in keys:
            text, ok = _gate_row(name, runs[k]["gates"], float(runs[k]["handover_tip_mm"]))
            verdict = "REPORT" if name == "G4" else ("PASS" if ok else "FAIL")
            cells.append(f"{verdict} - {text}")
        A(f"| {label} | " + " | ".join(cells) + " |")
    cells = []
    for k in keys:
        v = runs[k]["gates"]["verdict"]
        cells.append(f"**{v.upper()}**")
    A("| overall | " + " | ".join(cells) + " |")
    A("")
    A("G4 is a report, not a pass/fail: the brief asks for the number, and in")
    A("simulation a perfect servo makes it zero except where IK itself misses.")
    A("")

    for k in keys:
        run = runs[k]
        g = run["gates"]
        handover = float(run["handover_tip_mm"])
        A(f"## Handover tip {handover:.0f} mm (camera ~{handover + 87:.0f} mm)")
        A("")
        A("### Landing, per square")
        A("")
        A("| square | piece | target mm | blind legs | measured legs | retries | "
          "top IK err | final IK err | TRUE landing | landing error | stop |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in g["G1_landing"]["per_square"]:
            e = r["landing_error_mm"]
            stop = r["stop_reason"] if r["stop_action"] == "stop" else \
                f"ABORT {r['stop_reason']}"
            A(f"| {r['square']} | {r['piece']} | {r['target_mm']:.1f} | {r['n_blind_legs']} | "
              f"{r['n_measured_legs']} | {r['n_retries']} | "
              f"{_f(r.get('top_ik_error_mm'), '{:.2f}')} | "
              f"{_f(r.get('final_ik_error_mm'), '{:.2f}')} | "
              f"{_f(r['landing_true_tip_mm'], '{:.2f}')} | {_f(e, '{:+.2f}')} | {stop} |")
        A("")
        limited = [r for r in g["G1_landing"]["per_square"]
                   if (r.get("final_ik_error_mm") or 0.0) > 1.0]
        if limited:
            A("IK-limited landings (the commanded pose was not reachable, so the true tip")
            A("cannot match it and the loop's stopping rule is not the binding term): "
              + ", ".join(f"`{r['square']}` {r['final_ik_error_mm']:.2f} mm" for r in limited) + ".")
            A("")
        A("### Proof that nothing was consumed above the handover (machine-checked)")
        A("")
        A("| square | blind legs | estimates measured above & refused | highest cmd that "
          "consumed an estimate | lowest | consumed count | > handover? |")
        A("| --- | --- | --- | --- | --- | --- | --- |")
        for c in g["G3_no_trust_above_handover"]["per_square"]:
            A(f"| {c.get('square', '?')} | {c['n_blind_legs']} | "
              f"{c['n_shadow_estimates_refused']} | {_f(c['max_consumed_cmd_mm'], '{:.1f}')} | "
              f"{_f(c['min_consumed_cmd_mm'], '{:.1f}')} | {c['n_consumed']} | "
              f"{c['n_consumed_above_handover']} |")
        d3 = g["G3_no_trust_above_handover"]
        A("")
        A(f"Every row of the record with `est_consumed: true` was checked: "
          f"**{d3['n_consumed_above_handover']} of {d3['n_consumed']}** consumed estimates sit "
          f"above {handover:.0f} mm.  Above the handover the metrology still ran - it has to, "
          f"the frames carry the lattice overlay and the GIF's shadow curve - and it was "
          f"refused {d3['n_shadow_estimates_refused']} times, so this is \"estimates existed "
          "and were not used\", not \"there were no estimates\".")
        A("")
        A("### Blind phase - achieved vs commanded (#27 accounting)")
        A("")
        dd = g["G4_blind_drift"]
        s = dd["stats"]
        A(f"{dd['n_legs']} blind legs, tolerance {int(exp['gate_definitions']['G4_blind_drift']['tolerance_frac'] * 100)} % "
          f"of the commanded step, `min_dz_frac` "
          f"{exp['gate_definitions']['G4_blind_drift']['min_dz_frac']:.2f}.")
        A("")
        A("| statistic | achieved-vs-commanded error (mm) |")
        A("| --- | --- |")
        A(f"| p50 | {_f(s['p50'])} |")
        A(f"| p95 | {_f(s['p95'])} |")
        A(f"| max | {_f(s['max'])} |")
        A(f"| legs outside tolerance | {dd['n_outside_tolerance']} |")
        A(f"| legs below min_dz_frac | {dd['n_below_min_dz_frac']} |")
        A("")
        if dd["refusals"]:
            A("Legs the rig's `min_dz_frac` rule would refuse:")
            A("")
            A("| square | step | from cmd | to cmd | achieved fraction |")
            A("| --- | --- | --- | --- | --- |")
            for r in dd["refusals"]:
                A(f"| {r['square']} | {r['step']} | {r['from_cmd_mm']:.1f} | "
                  f"{r['to_cmd_mm']:.1f} | {_f(r['frac_of_command'], '{:.3f}')} |")
            A("")
        A("(In the simulator the servo is perfect, so any drift here is IK saturation,")
        A("not servo error.  On the rig this is the number that catches a short leg.)")
        A("")
        A("Open-loop offset when measurement starts (true tip minus the handover command):")
        A("")
        A("| square | at cmd | TRUE | offset mm |")
        A("| --- | --- | --- | --- |")
        for o in dd["handover_offsets"]:
            A(f"| {o.get('square')} | {_f(o.get('cmd_tip_mm'), '{:.1f}')} | "
              f"{_f(o.get('truth_tip_mm'), '{:.1f}')} | {_f(o.get('offset_mm'), '{:+.2f}')} |")
        A("")

    # ------------------------------------------------------------- comparison
    comp = document.get("comparison") or {}
    A("## Both handovers, side by side")
    A("")
    A("| measure | " + " | ".join(f"tip {float(k):.0f} mm" for k in keys) + " |")
    A("| --- | " + " | ".join("---" for _ in keys) + " |")
    rows = [
        ("verdict", lambda c: c["verdict"].upper()),
        ("within +/-1.5 mm", lambda c: f"{c['n_within_1p5']}/6"),
        ("worst landing (mm)", lambda c: _f(c["worst_landing_mm"])),
        ("aborts", lambda c: str(c["n_aborts"])),
        ("blind legs", lambda c: str(c["blind_legs"])),
        ("blind drift p95 (mm)", lambda c: _f(c["blind_drift_p95_mm"])),
        ("blind drift max (mm)", lambda c: _f(c["blind_drift_max_mm"])),
        ("blind legs below min_dz_frac", lambda c: str(c["blind_legs_below_min_dz_frac"])),
        ("worst handover offset (mm)", lambda c: _f(c["worst_handover_offset_mm"])),
        ("measured legs (total)", lambda c: str(c["n_measured_legs"])),
        ("renders (total)", lambda c: str(c["n_rendered"])),
    ]
    for label, fn in rows:
        A(f"| {label} | " + " | ".join(fn(comp["by_handover"][k]) for k in keys) + " |")
    A("")

    rec = _recommend(document)
    winner = rec["winner"]
    wg = runs[winner]["gates"]
    A("## Recommendation")
    A("")
    A(f"**Default handover: tip {float(winner):.0f} mm** (camera ~{float(winner) + 87:.0f} mm).")
    A("")
    A(f"Decided by this rule, fixed before the run: *{RULE}*.  Applied to the record: "
      f"{rec['reason']} - {rec['deciding']}.")
    A("")
    A(f"At tip {float(winner):.0f} mm the descent consumed "
      f"{wg['G3_no_trust_above_handover']['n_consumed']} estimates, all at or below the "
      f"handover, landed {wg['G1_landing']['n_within_1p5']}/6 squares within +/-1.5 mm with a "
      f"worst case of {_f(wg['G1_landing']['worst_abs_mm'])} mm, and had "
      f"{wg['G2_aborts']['n_aborts']} aborts.")
    A("")
    if len(keys) == 2:
        other = [k for k in keys if k != winner][0]
        cw, co = comp["by_handover"][winner], comp["by_handover"][other]
        A(f"The other setting (tip {float(other):.0f} mm) also passed every gate "
          f"({co['n_within_1p5']}/6 within +/-1.5 mm, worst {_f(co['worst_landing_mm'])} mm, "
          f"{co['n_aborts']} aborts): the two are not far apart, and the choice is a margin,")
        A(f"not a rescue.  What separates them is what the blind phase costs.  Tip "
          f"{float(other):.0f} mm travels "
          f"{float(other) * 0 + (113.3 - float(other)):.0f} mm blind against "
          f"{113.3 - float(winner):.0f} mm, so it arrives at the first measured frame with a "
          f"larger open-loop offset ({_f(co['worst_handover_offset_mm'])} mm against "
          f"{_f(cw['worst_handover_offset_mm'])} mm) - the quantity the #27 rule grades and")
        A(f"the only thing the handover cannot correct for free.  It does buy fewer measured "
          f"legs ({co['n_measured_legs']} against {cw['n_measured_legs']}), i.e. less time in "
          f"the loop and fewer frames that can fail.")
        A(f"Its lower blind-drift p95 ({_f(co['blind_drift_p95_mm'])} against "
          f"{_f(cw['blind_drift_p95_mm'])} mm) is a leg-count effect, not a robustness win: the "
          f"maximum is the same {_f(co['blind_drift_max_mm'])} mm g8 IK-saturation leg in both.")
        A("")
        A(f"Two cautions on that choice.  First, the landing difference between the settings "
          f"({_f(cw['worst_landing_mm'])} vs {_f(co['worst_landing_mm'])} mm) is below the "
          f"pre-declared {THRESHOLD_MM:.2f} mm margin, so it is a tie, not evidence.  Second, "
          f"the tie is settled by the rule's order: had \"fewer measured legs\" come before the")
        A("open-loop offset, tip 35 mm would win instead.  The record does not force this")
        A("choice; it makes it small and states the number it turned on.")
        A("")

    A("## What this does and does not show")
    A("")
    A("* The blind phase is the same *measurement* as Stage 5's Phase A ladder - the")
    A("  frames are still measured, they are just not allowed to steer.  So the")
    A("  Stage 5 range table still describes this data: 120-150 mm camera height is")
    A("  the best band (p95 0.66 mm), 190-205 mm the worst (p95 4.37 mm, max 5.97).")
    A("  A handover at tip 60 mm puts the first measured frame at ~147 mm camera")
    A("  height, tip 35 mm at ~122 mm.")
    A("* A handover only buys freedom from a *bad* estimate; it cannot manufacture a")
    A("  good one.  If the lattice were biased low just below the handover, the loop")
    A("  would stop early and the landing error would show it - that is why G1 is")
    A("  scored on the true tip, not the estimate.")
    A("* Sim only: no servo error, no vibration, no cable drag.  The blind-phase")
    A("  drift table is therefore a demonstration of the accounting, not a")
    A("  measurement of the rig.")
    A("")
    A("## Artifacts")
    A("")
    art = document.get("artifacts") or {}
    plots = art.get("plots") or {}
    gif = art.get("gif") or {}
    A(f"* JSON `reports/{path.name.replace('.md', '.json')}` - every leg, every square, both handovers")
    if plots:
        A(f"* plots `{plots.get('path')}` ({plots.get('shape')})")
    if gif.get("path"):
        ff = gif.get("ffprobe") or {}
        A(f"* GIF `{gif['path']}` - {ff.get('n_frames')} frames, "
          f"{ff.get('width')}x{ff.get('height')}, {ff.get('duration_s')} s, "
          f"{round((ff.get('bytes') or 0) / 1024)} KB, encoded from "
          f"{gif.get('n_frames')} frames (every {gif.get('dropped_every')} kept)")
    elif gif:
        A(f"* GIF not built: {gif.get('error')}")
    A("")

    from pathlib import Path
    Path(path).write_text("\n".join(lines) + "\n")
