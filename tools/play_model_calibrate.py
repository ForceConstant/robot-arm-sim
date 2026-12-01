#!/usr/bin/env python3
"""Task 45: measure the per-joint play and write ``live/play_model.json``.

The rig's small-move error is a mechanism constant: the same joint, told to reach
the same angle from opposite sides, lands on opposite sides of it.  This script
measures that directly and writes the calibration the motion path consumes.

Method, per joint: from a settled pose, drive the joint 8 deg BELOW the target,
settle, then command the target and record the landing; then drive 8 deg ABOVE,
settle, command the target, record.  The landing error in each direction is what
``play_model.compensate`` subtracts.  Four reps per direction, median taken, so a
single bad sample does not become a constant.

The 8 deg approach is deliberately larger than the joint's own play and larger
than the settle deadband, so the joint is genuinely travelling when it arrives.

Motion: small, every leg printed, home before the first and after the last leg.
No gripper.  Refuses to start unless the bridge is REMOTE, armed, no fault, no
e-stop - the same gate the other probes use.

    .venv/bin/python tools/play_model_calibrate.py --write
    .venv/bin/python tools/play_model_calibrate.py --dry-run   # measure, do not write

Re-run it when a servo is replaced, and commit the resulting JSON with the date.
"""
from __future__ import annotations

import argparse, json, statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import task26b_aim_pilot as P  # noqa: E402

TARGETS = {                      # a mid-range angle per joint, inside the keep-in
    "shoulder_pan": 0.0,
    "shoulder_lift": -55.0,
    "elbow_flex": 40.0,
    "wrist_flex": 39.0,
}
APPROACH_DEG = 8.0
REPS = 4
OUT = ROOT / "live" / "play_model.json"


def joints_now() -> dict:
    return P.get_state()["bridge"]["joints"]


def leg(name: str, angle: float) -> float:
    """One printed joint leg, returning the settled angle."""
    print(f"    {name:14s} -> {angle:+8.2f}", flush=True)
    # ``compensate: false`` - this script measures the servo's OWN landing error,
    # so it must not be corrected by the very model it is calibrating.
    res = P.post("/move", {"mode": "joint", "joints": {name: round(angle, 3)},
                           "compensate": False}, timeout=90)
    if res.get("_http"):
        raise SystemExit(f"REFUSED {name} {angle}: {str(res.get('_body'))[:160]}")
    return float(joints_now()[name])


def measure(name: str, target: float, reps: int) -> dict:
    below, above = [], []
    for _ in range(reps):
        leg(name, target - APPROACH_DEG)          # go under, then up to the target
        time.sleep(0.2)
        below.append(leg(name, target) - target)
        leg(name, target + APPROACH_DEG)          # go over, then down to the target
        time.sleep(0.2)
        above.append(leg(name, target) - target)
    return {"target_deg": target, "approach_deg": APPROACH_DEG, "reps": reps,
            "from_below_deg": [round(v, 3) for v in below],
            "from_above_deg": [round(v, 3) for v in above],
            "positive": round(st.median(below), 3),
            "negative": round(st.median(above), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default=",".join(TARGETS))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--write", action="store_true", help="write live/play_model.json")
    ap.add_argument("--dry-run", action="store_true", help="measure only")
    ap.add_argument("--out", default=str(ROOT / "reports" / "play_model_calibration.json"))
    args = ap.parse_args()
    if args.write and args.dry_run:
        raise SystemExit("pick --write or --dry-run")

    st0 = P.get_state()["bridge"]
    if st0["mode"] != "REMOTE" or st0.get("fault") or st0.get("estop"):
        print(f"REFUSING: mode={st0['mode']} fault={st0.get('fault')} estop={st0.get('estop')}")
        return 2

    P.post("/home", {}, timeout=120)
    report = {"measured_at": time.strftime("%Y-%m-%d"), "joints": {},
              "approach_deg": APPROACH_DEG, "reps": args.reps}
    for name in [j.strip() for j in args.joints.split(",") if j.strip()]:
        target = TARGETS[name]
        print(f"\n{name}: target {target:+.1f}, approach {APPROACH_DEG:+.1f}, {args.reps} reps")
        report["joints"][name] = measure(name, target, args.reps)

    P.post("/home", {}, timeout=120)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {args.out}")

    print(f"\n{'joint':>14} {'from below':>11} {'from above':>11} {'play':>8}")
    for name, r in report["joints"].items():
        print(f"{name:>14} {r['positive']:>11.3f} {r['negative']:>11.3f} "
              f"{r['positive'] - r['negative']:>8.3f}")

    if args.write:
        data = json.loads(OUT.read_text())
        data["measured_at"] = report["measured_at"]
        data["method"] = ("tools/play_model_calibrate.py: 8 deg approach from each side, "
                          f"{args.reps} reps, median; source {args.out}")
        for name, r in report["joints"].items():
            data.setdefault("constants_deg", {})[name] = {"positive": r["positive"],
                                                          "negative": r["negative"]}
        OUT.write_text(json.dumps(data, indent=2) + "\n")
        print(f"updated {OUT}")
    else:
        print("dry run: live/play_model.json untouched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
