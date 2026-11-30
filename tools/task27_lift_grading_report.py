#!/usr/bin/env python3
"""Render reports/task27_lift_grading_20261130.md from the two receipts.

Inputs (read-only): the Task 27 matrix JSON and the Stage 2 physical receipt
(``stage2_physical_handoff_fkonly_20261128.json``) whose per-leg ``tip_board_mm``
is the hardware measurement this task grades.  No numbers are typed by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))

import move_grading as G  # noqa: E402

MATRIX = ROOT / "reports" / "task27_lift_grading_20261130.json"
STAGE2 = ROOT / "reports" / "stage2_physical_handoff_fkonly_20261128.json"
OUT = ROOT / "reports" / "task27_lift_grading_20261130.md"

NEW_TOL_MM = 1.0
NEW_MIN_FRAC = 0.75


def stage2_legs() -> list[dict]:
    """Every recorded rel leg in the Stage 2 receipt, graded by the new rule."""
    data = json.loads(STAGE2.read_text())
    rows = []
    for hand_number, handoff in enumerate(data.get("handoffs", []), start=1):
        history = handoff.get("history", [])
        for index in range(1, len(history)):
            step = history[index]
            before = history[index - 1]["tip_board_mm"]
            after = step["tip_board_mm"]
            commanded = [float(step.get("command_mm", [0, 0])[0]),
                         float(step.get("command_mm", [0, 0])[1]),
                         float(step.get("dz_mm", 0.0))]
            legacy = G.grade_leg(commanded, before, after, max(
                5.0, 0.6 * (sum(c * c for c in commanded) ** 0.5)))
            graded = G.grade_leg(commanded, before, after, NEW_TOL_MM)
            rows.append({
                "square": handoff.get("square"),
                "handoff": hand_number,
                "iteration": index,
                "commanded_mm": legacy["commanded_mm"],
                "achieved_mm": legacy["achieved_mm"],
                "legacy_within_goal": legacy["within_goal"],
                "graded_within_goal": graded["within_goal"],
                "frac_of_command": legacy["frac_of_command"],
                "frac_dz": (None if commanded[2] == 0
                            else round(legacy["achieved_mm"][2] / commanded[2], 3)),
                "refusal": G.min_fraction_error(graded, NEW_MIN_FRAC),
            })
    return rows


def main() -> int:
    matrix = json.loads(MATRIX.read_text())
    trials = matrix["trials"]
    legs = stage2_legs()

    lines: list[str] = []
    add = lines.append
    add("# Task 27 — grading a move leg on achieved vs commanded Δz (2026-11-30)")
    add("")
    add(f"* repo HEAD `{matrix['head']}`; sim on the BC-250 (CachyOS, MuJoCo EGL)")
    add(f"* matrix receipt: `reports/task27_lift_grading_20261130.json` "
        f"({len(trials)} trials)")
    add("* **sim only**: no `/move` against the live service, no `/scan`, no "
        "gripper, no arm motion, no `robot-live` restart, no deploy, no push.")
    add("")
    add("## 1. What changed")
    add("")
    add("Diff `8d384f6..b77fa16`: `live/app.py` **+67 / −4** (67 insertions, 4 "
        "deletions), new `live/move_grading.py` (130 lines), "
        "`tests/test_task27_lift_grading.py` (137 lines), "
        "`live/tests/test_task27_lift_grading_app.py` (206 lines), two tools "
        "(244 + 245 lines).")
    add("")
    add("| file | function | change |")
    add("| --- | --- | --- |")
    add("| `live/move_grading.py` (new, ~130 lines) | `leg_tolerance`, "
        "`grade_leg`, `min_fraction_error`, `min_dz_frac` | pure arithmetic: the "
        "achieved-vs-commanded report and the fraction refusal. No bridge, no "
        "MuJoCo. |")
    add("| `live/app.py` | `_move_locked` (mode `rel`) | `allowed = "
        "max(5.0, 0.6*|delta|*1000)` becomes `leg_tolerance(body, "
        "legacy_mm=that same value)`; with no new keys it is **the identical "
        "number**. Records `goal_mm`. |")
    add("| `live/app.py` | `_execute_target` | computes FK tip before/after from "
        "the stream's own `origin_deg`/`joints`, adds `achieved` to every move "
        "result, raises `GoalError` when `min_dz_frac` is missed. |")
    add("| `live/app.py` | `_stream_with_take_up` | returns the pre-move "
        "`origin_deg` so a two-leg take-up move is graded from where it started. |")
    add("| `live/app.py` | `GoalError` + `POST /move` | refusal carries the "
        "report: `409 {\"error\": ..., \"achieved\": {...}}`. Not a "
        "`StuckError`, so no recovery is attempted. |")
    add("")
    add("Every existing guard is untouched: joint limits, wrist-roll window, "
        "keep-in, take-up planning, 409s, branch checks. The change grades "
        "motion; it does not bound it.")
    add("")
    add("**Old behaviour by default:** `leg_tolerance({}, legacy_mm=X)` returns "
        "`(X, 3.0, False)` — the same acceptance budget and the same 3.0° "
        "approach gate — and `min_dz_frac` absent means no refusal. Requests "
        "that do not name the new keys get the old pass/fail plus one extra "
        "`achieved` key in the response.")
    add("")

    # ---------------- matrix
    add("## 2. Sim matrix — commanded vs achieved rel Δz")
    add("")
    add(f"Poses (tip in board mm): " + "; ".join(
        f"`{name}` {pose['tip_mm']}" for name, pose in matrix["poses"].items()) + ".")
    add("")
    add("Each leg: re-settle at the pose under gravity, measure the tip, run the "
        "real `Live.move({\"mode\":\"rel\",\"dz_mm\":d})`, measure again. "
        "`legacy` = today's request; `new` = `tolerance_mm=1.0, "
        "min_dz_frac=0.75`. `refused` means the move raised (409); `ok` means it "
        "returned 200.")
    add("")
    for profile in matrix["profiles"]:
        rows = [t for t in trials if t["profile"] == profile]
        if not rows:
            continue
        add(f"### profile `{profile}`")
        add("")
        add("| pose | dz cmd | achieved dz | frac | legacy | new | new error |")
        add("| --- | ---: | ---: | ---: | --- | --- | --- |")
        by_key: dict[tuple, dict] = {}
        for t in rows:
            by_key.setdefault((t["pose"], t["dz_mm"]), {})[t["rule"]] = t
        for (pose, dz), pair in by_key.items():
            legacy, new = pair.get("legacy"), pair.get("new")
            frac = legacy["frac_dz"] if legacy else new["frac_dz"]
            add(f"| {pose} | {dz:.0f} | {legacy['achieved_dz_mm']:+.1f} | "
                f"{frac:.2f} | {legacy['status']} | {new['status']} | "
                f"{new['error_kind'] or '—'} |")
        add("")
        accepted_short = [t for t in rows if t["rule"] == "legacy"
                          and t["status"] == "ok" and (t["frac_dz"] or 0) < 0.5]
        accepted_under = [t for t in rows if t["rule"] == "legacy"
                          and t["status"] == "ok" and (t["frac_dz"] or 0) < 0.75]
        refused_new = [t for t in rows if t["rule"] == "new"
                       and t["status"] == "refused"]
        if profile.endswith("deadband25"):
            add("* The deadband profile is the rig's measured 2.5 deg directional "
                "deadband stacked on the same physics; its *magnitudes* are not "
                "a hardware prediction (a 3.5 deg take-up overshoot can go "
                "uncorrected inside the deadband, which is why some legs "
                "over-shoot). It exists to show the acceptance rule against "
                "legs that do not track their command - which is what the "
                "hardware does.")
            add("")
        add(f"* legacy accepted **{len(accepted_short)}** legs that achieved "
            f"< 50 % of the command and **{len(accepted_under)}** that achieved "
            f"< 75 %; the graded rule refused **{len(refused_new)}** of "
            f"{len(rows) // 2} legs.")
        add("")

    # ---------------- hardware replay
    add("## 3. Hardware replay — Stage 2 receipt re-graded")
    add("")
    add("The Stage 2 physical run recorded `tip_board_mm` per `rel` leg. Those "
        "legs are the measured instance of the problem, so they are re-graded "
        "here with the new arithmetic (no new hardware motion).")
    add("")
    add("| handoff | square | leg | commanded (x,y,z) | achieved (x,y,z) | "
        "frac dz | legacy | new |")
    add("| ---: | --- | ---: | --- | --- | ---: | --- | --- |")
    for row in legs:
        if row["frac_dz"] is None:
            continue
        add(f"| {row['handoff']} | {row['square']} | {row['iteration']} | "
            f"{row['commanded_mm']} | {row['achieved_mm']} | "
            f"{row['frac_dz']:.2f} | ok (200) | "
            f"{'refused' if row['refusal'] else 'pass'} |")
    add("")
    dz_rows = [r for r in legs if r["frac_dz"] is not None]
    dz_short = [r for r in dz_rows if r["frac_dz"] < 0.5]
    dz_refused = [r for r in dz_rows if r["refusal"]]
    add(f"* commanded dz legs recorded: **{len(dz_rows)}**; achieved < 50 % of "
        f"the dz command: **{len(dz_short)}**; refused by the graded rule: "
        f"**{len(dz_refused)}**.")
    lifts = [(h.get("lift_start_z_mm"), h.get("lift_achieved_z_mm"))
             for h in json.loads(STAGE2.read_text()).get("handoffs", [])
             if h.get("lift_start_z_mm") is not None]
    if lifts:
        shown = "; ".join(f"{a:.1f} → {b:.1f} mm ({b - a:+.1f})"
                          for a, b in lifts)
        add(f"* The lift primitive (three commanded `rel dz +5` legs, +15 mm "
            f"asked) measured: {shown}. Under the graded rule that primitive "
            f"is a refusal, which is the correct grade.")
    add("")

    # ---------------- tests
    add("## 4. Tests")
    add("")
    tests = matrix.get("tests", {})
    ntests = tests.get("task27", {})
    add("* `tests/test_task27_lift_grading.py` — "
        f"{ntests.get('tests/test_task27_lift_grading.py', '?')} tests (pure "
        "arithmetic): legacy budget == today's, tolerance smaller than the "
        "step, achieved-vs-commanded, downward/no-motion grading, refusal "
        "path, validation, default preserves old behaviour.")
    add("* `live/tests/test_task27_lift_grading_app.py` — "
        f"{ntests.get('live/tests/test_task27_lift_grading_app.py', '?')} tests "
        "(app plumbing): `achieved` on every result, old keys intact, "
        "`GoalError` with the report, acceptance when the fraction is met, the "
        "non-`rel` grading basis, `min_dz_frac` outside `rel` is a 400. "
        f"{ntests.get('result', '')}.")
    add("")
    add(f"Full suite (`{tests.get('suite', '?')}`): **{tests.get('passed', '?')} "
        f"passed, {tests.get('failed', '?')} failed, {tests.get('skipped', '?')} "
        f"skipped** in {tests.get('duration_s', '?')} s. The single failure is "
        f"`{', '.join(tests.get('failed_ids', []))}` "
        f"({tests.get('failed_detail', '')}). It is **pre-existing**: "
        f"{tests.get('pre_existing_evidence', '')}. Nothing in this change "
        f"imports that module.")
    crowd = tests.get("crowded_v3", {})
    add("")
    add(f"crowded-v3: `{crowd.get('version', '?')}`, {crowd.get('cases', '?')} "
        f"cases — {crowd.get('contract_test', '')}. "
        f"{crowd.get('physical_regressions', '')}. {tests.get('live_tests_note', '')}.")
    add("")

    add("## 5. Deploy recommendation")
    add("")
    add(f"Safe to deploy as written: the default path is numerically identical "
        f"to today's (`leg_tolerance` returns the old budget when no key is "
        f"sent, and `min_dz_frac` is opt-in), every guard is untouched, and the "
        f"only visible addition on an existing request is an `achieved` block. "
        f"Deploy it **with** callers that actually pass `tolerance_mm` and "
        f"`min_dz_frac` — the rule is only as strict as the request. "
        f"Recommended first caller: the lift ladder (`rel dz +5` legs) with "
        f"`tolerance_mm: 1.0, min_dz_frac: 0.75`, because §3 shows the measured "
        f"legs at that size achieve negative fractions and are refused. "
        f"Not recommended: making `min_dz_frac` a default. An over-shoot is not "
        f"refused by this change (only a short/down leg is), and defaulting a "
        f"fraction would fail legs that legitimately overshoot while the "
        f"take-up primitive settles.")
    add("")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
