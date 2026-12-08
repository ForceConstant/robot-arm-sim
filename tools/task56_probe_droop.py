#!/usr/bin/env python3
"""Task 56 probe 2: is the tip-z loss a joint DROOP that a residual re-command fixes?

Sequence at 40 mm: rel +3 x, measure; re-command the same joint target plus the
measured residual once, measure; then the same for rel +3 y.  Two extra joint
legs, no gripper, every leg dry-run + clearance checked.
"""
import json
import sys
from pathlib import Path

ROOT = Path("/home/brian/robot-arm-sim")
sys.path.insert(0, str(ROOT / "tools"))
import task56_irl_20261208 as D  # noqa: E402


def joint_target(body):
    dry = D.http_post(D.CONSOLE + "/move", dict(body, dry_run=True))
    if "http_error" in dry:
        raise SystemExit(f"dry run refused: {dry}")
    return {n: float(dry["target_joints"][n]) for n in D.JOINTS}


def droop_leg(target, label, residual):
    """Command the same joints pushed past the goal by the measured residual."""
    pushed = {n: target[n] + residual.get(n, 0.0) for n in D.JOINTS}
    body = {"mode": "joint", "joints": pushed}
    print(f"\n[leg] {label}: residual {json.dumps({k: round(v, 2) for k, v in residual.items()})}")
    return D.move_leg(body, label)


def main() -> int:
    D.home()
    D.move_leg({"mode": "xyz", "x_mm": 14.0, "y_mm": -14.0, "z_mm": 40.0,
                "tolerance_mm": 2.0}, "probe descend")
    rows = []
    try:
        for axis in ("x", "y"):
            body = {"mode": "rel", f"d{axis}_mm": 3.0}
            target = joint_target(body)
            leg = D.move_leg(body, f"rel +3 {axis}")
            measured = {n: float(leg["joints_deg"][n]) for n in D.JOINTS}
            residual = {n: target[n] - measured[n] for n in D.JOINTS}
            fix = droop_leg(target, f"droop re-command {axis}", residual)
            rows.append({"axis": axis, "rel": leg["tip_mm"],
                         "residual_deg": {k: round(v, 3) for k, v in residual.items()},
                         "after": fix["tip_mm"],
                         "fix_residual": fix.get("joints_deg")})
            print(f"  {axis}: z {leg['tip_mm'][2]} -> {fix['tip_mm'][2]}")
    finally:
        D.home()
    Path("/tmp/task56_probe2.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
