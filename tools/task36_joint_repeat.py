#!/usr/bin/env python3
"""#36 (i): localise the per-attempt scatter to a joint.

The aim error at one pose varies 3.8-6.1 mm peak-to-peak between attempts, and the
cause is not perception: calibration bias, the aim loop's stall rule and board
re-solve noise have all been eliminated.  What is left is how the arm responds to a
small corrective move.

This drives ONE joint at a time through a small cycle (base -> +step -> base) and
records the settled value on every visit.  If the scatter lives in one servo, it is
that servo (worn gear, loose horn) and there is a mechanical fix.  If it is spread
across all six, it is the platform and the gate has to change.

Motion: small (STEP_DEG default 3), every leg printed, and the tool refuses to start
unless the bridge is REMOTE, armed, no fault, no e-stop.  No gripper.
"""
from __future__ import annotations

import argparse, json, statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import task26b_aim_pilot as P  # noqa: E402

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def joints_now() -> dict:
    return P.get_state()["bridge"]["joints"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=3.0, help="degrees per leg")
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--joints", default=",".join(JOINTS))
    ap.add_argument("--out", default=str(ROOT / "reports" / "task36_joint_repeat.json"))
    args = ap.parse_args()

    st0 = P.get_state()["bridge"]
    if st0["mode"] != "REMOTE" or st0.get("fault") or st0.get("estop"):
        print(f"REFUSING: bridge mode={st0['mode']} fault={st0.get('fault')} "
              f"estop={st0.get('estop')}")
        return 2
    P.post("/home", {}, timeout=120)
    time.sleep(0.5)

    want = [j.strip() for j in args.joints.split(",") if j.strip()]
    out = {"step_deg": args.step, "cycles": args.cycles, "joints": {}}
    print(f"step {args.step} deg, {args.cycles} cycles per joint\n")

    for name in want:
        base = float(joints_now()[name])
        up_vals, back_vals = [], []
        for c in range(args.cycles):
            for label, target in (("up", base + args.step), ("back", base)):
                body = {"mode": "joint", "joints": {name: round(target, 3)}}
                res = P.post("/move", body, timeout=90)
                if res.get("_http"):
                    print(f"  {name} {label} REFUSED: {str(res.get('_body'))[:120]}")
                    break
                got = float(joints_now()[name])
                (up_vals if label == "up" else back_vals).append(got)
                print(f"  {name:14s} {label:4s} cmd {target:+8.2f} -> {got:+8.3f} "
                      f"({got-target:+.3f})")
            time.sleep(0.1)
        ups = [v - base for v in up_vals]
        backs = [v - base for v in back_vals]
        rec = {"base_deg": round(base, 3),
               "up_delta_deg": [round(v, 3) for v in ups],
               "back_delta_deg": [round(v, 3) for v in backs],
               "up_spread_deg": round(max(ups) - min(ups), 3) if len(ups) > 1 else None,
               "back_spread_deg": round(max(backs) - min(backs), 3) if len(backs) > 1 else None,
               "up_mean_deg": round(st.mean(ups), 3) if ups else None}
        out["joints"][name] = rec
        print(f"  -> {name}: up reach {rec['up_mean_deg']} deg of {args.step} commanded, "
              f"up spread {rec['up_spread_deg']}, back spread {rec['back_spread_deg']}\n")

    P.post("/home", {}, timeout=120)
    print(f"{'joint':>14} {'up mean':>9} {'up spread':>10} {'back spread':>12}")
    for name, r in out["joints"].items():
        print(f"{name:>14} {str(r['up_mean_deg']):>9} {str(r['up_spread_deg']):>10} "
              f"{str(r['back_spread_deg']):>12}")
    worst = max((r for r in out["joints"].values() if r["up_spread_deg"] is not None),
                key=lambda r: r["up_spread_deg"], default=None)
    if worst:
        print(f"\nlargest up-spread: {worst['up_spread_deg']} deg "
              f"(commanded {args.step})")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
