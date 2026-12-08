#!/usr/bin/env python3
"""#53: wrist-roll continuity in the live mink ``solve_tip`` multi-start.

Reproduces the defect (task #38, measured 2026-12-08) and grades the fix:

  * a **warm** height sweep through the console entry point
    (``MoveSolver.solve_tip``, tip 120 -> 10 mm in 10 mm steps), c3 and e4,
    seeded from the previous step's solution -- exactly what a descent hands
    the solver;
  * the same sweep with ``prev_deg`` supplied, which is what the /move path now
    passes (the arm's measured posture).  Rows record the roll step delta and
    the continuity note the solver returns;
  * the no-``prev_deg`` run is also reported, so a caller that does not opt in
    keeps today's numbers;
  * the ``least_squares`` tables of ``reports/task38_solver_compare.json`` are
    recomputed and compared row-for-row, byte-identically.

No HTTP, no bridge, no hardware.  Simulation / CPU maths only.

    cd /home/brian/robot-arm-sim
    source .venv/bin/activate
    python tools/task53_mink_roll.py --label before --out reports/task53_mink_roll_20261208.json
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(ROOT / "tools"))

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("ROBOT_GRIPPER", "cad_parallel")
os.environ.setdefault("ROBOT_GRIPPER_ASSETS",
                      str(ROOT / ".private" / "gripper-assets-5y"))

import task38_solver_compare as t38  # noqa: E402
import solver as solver_mod  # noqa: E402

JOINTS = t38.JOINTS
HEIGHTS = t38.HEIGHTS
SQUARES = ("c3", "e4")
BASELINE = ROOT / "reports" / "task38_solver_compare.json"
ROLL_LIMIT_DEG = 2.0


def roll_step(rows: list[dict]) -> float | None:
    """Largest step-to-step |wrist_roll| change over the sweep."""
    changes = [abs(b["roll"] - a["roll"]) for a, b in zip(rows, rows[1:])]
    return None if not changes else round(max(changes), 3)


def max_step(rows: list[dict]) -> float | None:
    changes = [max(abs(x - y) for x, y in zip(a["joints_deg"][:5], b["joints_deg"][:5]))
               for a, b in zip(rows, rows[1:])]
    return None if not changes else round(max(changes), 3)


def console_sweep(kin, solver, tip_in_chain, square_xy, home_deg, square,
                  use_prev: bool) -> list[dict]:
    """Warm console sweep.  ``use_prev`` adds ``prev_deg`` when supported."""
    supports_prev = "prev_deg" in inspect.signature(solver.solve_tip).parameters
    x_mm, y_mm = square_xy(square)
    rows, prev = [], None
    for tip_mm in HEIGHTS:
        seed = list(home_deg) if prev is None else list(prev)
        point = kin.board_point(x_mm, y_mm, float(tip_mm))
        kwargs = {"prev_deg": seed} if (use_prev and supports_prev) else {}
        res, _goal = solver.solve_tip(point, seed, tip_in_chain, 0.0, **kwargs)
        joints = [float(res["joints_deg"][n]) for n in JOINTS]
        rows.append({
            "tip_mm": tip_mm,
            "joints_deg": [round(v, 3) for v in joints],
            "pan": joints[0], "lift": joints[1], "elbow": joints[2],
            "wrist_flex": joints[3], "roll": joints[4],
            "ik_error_mm": res["position_error_mm"],
            "approach_error_deg": res["approach_error_deg"],
            "starts": res.get("starts"),
            "continuity": res.get("continuity"),
        })
        prev = joints
    for i, row in enumerate(rows):
        row["roll_step_deg"] = (None if i == 0 else
                                round(abs(row["roll"] - rows[i - 1]["roll"]), 3))
        row["max_step_deg"] = (None if i == 0 else
                               round(max(abs(a - b) for a, b in zip(
                                   row["joints_deg"][:5], rows[i - 1]["joints_deg"][:5])), 3))
    return rows


def baseline_identity(kin, ls, tip_in_chain, square_xy, home_deg) -> dict:
    """Recompute the least_squares tables and diff them against the #38 json."""
    baseline = json.loads(BASELINE.read_text())
    expected = baseline["solvers"]["live_least_squares"]
    computed = {}
    for policy in ("home", "warm"):
        computed[policy] = t38.live_rows(kin, ls, tip_in_chain, square_xy,
                                         home_deg, policy)
        computed["console_" + policy] = t38.console_rows(
            kin, ls, tip_in_chain, square_xy, home_deg, policy)
    diffs = []
    for policy, rows in expected.items():
        mine = computed.get(policy)
        if mine is None:
            diffs.append({"policy": policy, "problem": "missing"})
            continue
        for a, b in zip(rows, mine):
            if a != b:
                diffs.append({"policy": policy, "tip_mm": a.get("tip_mm"),
                              "expected": a, "computed": b})
        if len(rows) != len(mine):
            diffs.append({"policy": policy, "problem": "length",
                          "expected": len(rows), "computed": len(mine)})
    return {"match": not diffs, "policies": sorted(expected), "diffs": diffs}


def legacy_mink_identity(kin, mk, tip_in_chain, square_xy, home_deg) -> dict:
    """Warm console mink table without prev_deg, against the #38 json.

    Only meaningful before the fix when the mink path is state-free for a
    fresh-process run; after the fix it is the explicit regression that the
    no-``prev_deg`` path still returns today's numbers.
    """
    baseline = json.loads(BASELINE.read_text())
    expected = baseline["solvers"]["live_mink"]["console_warm"]
    mine = t38.console_rows(kin, mk, tip_in_chain, square_xy, home_deg, "warm")
    diffs = [{"tip_mm": a.get("tip_mm"), "expected": a, "computed": b}
             for a, b in zip(expected, mine) if a != b]
    if len(expected) != len(mine):
        diffs.append({"problem": "length"})
    return {"match": not diffs, "diffs": diffs}


def merge(paths: list[Path], out: Path) -> dict:
    """Combine one before and one after run into the deliverable json."""
    before, after = (json.loads(p.read_text()) for p in paths)

    def summary(run: dict) -> dict:
        blocks = {}
        for square, per_square in run["squares"].items():
            blocks[square] = {
                key: {k: v for k, v in block.items() if k != "rows"}
                for key, block in per_square.items()}
        return {"change_present": run["change_present"],
                "squares": blocks,
                "least_squares_baseline_match":
                    run["least_squares_baseline"]["match"],
                "mink_legacy_c3_match": run["mink_legacy_c3"]["match"]}

    roll = {}
    for square in before["squares"]:
        roll[square] = {
            "before": before["squares"][square]["warm_console_continuity"][
                "roll_step_max_deg"],
            "after": after["squares"][square]["warm_console_continuity"][
                "roll_step_max_deg"],
            "limit_deg": ROLL_LIMIT_DEG,
            "pass": (after["squares"][square]["warm_console_continuity"][
                "roll_step_max_deg"] <= ROLL_LIMIT_DEG),
        }
    merged = {
        "task": 53,
        "date": "2026-12-08",
        "title": "live mink solve_tip roll continuity",
        "before": before,
        "after": after,
        "summary": {"before": summary(before), "after": summary(after)},
        "acceptance": {"roll_step": roll},
    }
    out.write_text(json.dumps(merged, indent=2) + "\n")
    return merged


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="reports/task53_mink_roll_20261208.json")
    ap.add_argument("--merge", nargs=2, metavar=("BEFORE", "AFTER"),
                    help="merge two saved runs into one deliverable json")
    args = ap.parse_args()

    if args.merge:
        path = Path(args.out)
        if not path.is_absolute():
            path = ROOT / path
        merged = merge([Path(args.merge[0]), Path(args.merge[1])], path)
        print(json.dumps(merged["acceptance"], indent=2))
        print("wrote", path)
        return 0

    from kinematics import square_xy

    kin, ls, mk, tip_in_chain, minfo = t38.build_live()
    cfg = json.loads((ROOT / "live" / "live_config.json").read_text())
    home_deg = [float(cfg["home_joints"][n]) for n in JOINTS]

    supports_prev = "prev_deg" in inspect.signature(mk.solve_tip).parameters
    out = {
        "task": 53,
        "date": "2026-12-08",
        "label": args.label,
        "host": "cachyos-x8664",
        "head": os.popen("git -C %s rev-parse --short HEAD" % ROOT).read().strip(),
        "change_present": supports_prev,
        "continuity_policy": {
            "bands_mm_deg": [getattr(solver_mod, "CONTINUITY_MM", None),
                             getattr(solver_mod, "CONTINUITY_DEG", None)],
            "rule": ("among candidates within the accuracy band of the best, "
                     "pick the wrist roll closest to prev_deg; no prev_deg "
                     "keeps the original cost-only multi-start"),
        },
        "limits_deg": {k: [round(v, 3) for v in val]
                       for k, val in kin.limits.items()},
        "home_deg": home_deg,
        "squares": {},
    }
    # Order matters: the mink QP carries a little state, so the no-prev_deg
    # sweep has to run first, as the first sweep in a fresh process, to be
    # comparable with the #38 json (which recorded it as the warm console row).
    out["mink_legacy_c3"] = legacy_mink_identity(
        kin, mk, tip_in_chain, square_xy, home_deg)
    out["least_squares_baseline"] = baseline_identity(
        kin, ls, tip_in_chain, square_xy, home_deg)

    for square in SQUARES:
        out["squares"][square] = {}
        for use_prev, key in ((False, "warm_console_legacy"),
                              (True, "warm_console_continuity")):
            rows = console_sweep(kin, mk, tip_in_chain, square_xy, home_deg,
                                 square, use_prev=use_prev)
            out["squares"][square][key] = {
                "use_prev": use_prev and supports_prev,
                "roll_step_max_deg": roll_step(rows),
                "max_joint_step_deg": max_step(rows),
                "ik_error_max_mm": round(max(r["ik_error_mm"] for r in rows), 3),
                "approach_error_max_deg": round(
                    max(r["approach_error_deg"] for r in rows), 3),
                "rows": rows,
            }
        print(square, "done")

    path = Path(args.out)
    if not path.is_absolute():
        path = ROOT / path
    path.write_text(json.dumps(out, indent=2) + "\n")
    for square in SQUARES:
        for key in ("warm_console_legacy", "warm_console_continuity"):
            block = out["squares"][square][key]
            print(f"{square} {key:24s} roll_step_max="
                  f"{block['roll_step_max_deg']} ik_max={block['ik_error_max_mm']}")
    print("ls baseline identical:", out["least_squares_baseline"]["match"])
    print("mink legacy c3 identical:", out["mink_legacy_c3"]["match"])
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
