#!/usr/bin/env python3
"""Task 56 probe 4: can the arm raise the tip at all at 40 mm?

rel dz +5, +8, then -8, +8.  If a large up command moves and a small one does
not, the tip z-hold needs a deadband-crossing overshoot; if even +8 does not,
the posture cannot lift and no setpoint can hold the height there.
"""
import json
import sys
from pathlib import Path

ROOT = Path("/home/brian/robot-arm-sim")
sys.path.insert(0, str(ROOT / "tools"))
import task56_irl_20261208 as D  # noqa: E402


def main() -> int:
    D.home()
    D.move_leg({"mode": "xyz", "x_mm": 14.0, "y_mm": -14.0, "z_mm": 40.0,
                "tolerance_mm": 2.0}, "probe descend")
    rows = []
    try:
        for dz in (5.0, 8.0, -8.0, 8.0):
            leg = D.move_leg({"mode": "rel", "dz_mm": dz}, f"z {dz:+.1f}")
            rows.append({"dz": dz, "tip": leg["tip_mm"],
                         "hold": (leg.get("z_hold") or {}).get("total_error_mm")})
            print(f"  dz {dz:+.1f} -> z {leg['tip_mm'][2]:.2f}")
    finally:
        D.home()
    Path("/tmp/task56_probe4.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
