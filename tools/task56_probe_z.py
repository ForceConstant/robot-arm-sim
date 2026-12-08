#!/usr/bin/env python3
"""Task 56 probe 3: how accurate is a small pure-z leg in each direction?

At 40 mm, alternate ``rel dz -2`` / ``rel dz +2`` four times and record the
achieved tip z after a settle.  Six milliseconds of theory is worth one
measurement: the fix has to know whether "up" lands better than "down".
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
        for index, dz in enumerate([-2.0, 2.0, -2.0, 2.0, -3.0, 3.0]):
            leg = D.move_leg({"mode": "rel", "dz_mm": dz}, f"z {dz:+.1f}")
            rows.append({"dz": dz, "tip": leg["tip_mm"],
                         "z_hold": (leg.get("z_hold") or {}).get("total_error_mm")})
            print(f"  dz {dz:+.1f} -> z {leg['tip_mm'][2]:.2f} "
                  f"(hold err {(leg.get('z_hold') or {}).get('total_error_mm')})")
    finally:
        D.home()
    Path("/tmp/task56_probe3.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
