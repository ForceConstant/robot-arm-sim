#!/usr/bin/env python3
"""Task 56 probe: does the existing take-up primitive beat the deadband?

Four lateral legs at 40 mm: A/B with ``take_up: true``, C plain, D plain.  Tip z
is measured after a settle.  No gripper, every leg dry-run + clearance checked.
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
        for index, body in enumerate([
                {"mode": "rel", "dx_mm": 3.0, "take_up": True},
                {"mode": "rel", "dy_mm": 3.0, "take_up": True},
                {"mode": "rel", "dx_mm": 3.0},
                {"mode": "rel", "dy_mm": 3.0},
        ]):
            leg = D.move_leg(body, f"probe {index + 1}/4 {json.dumps(body)}")
            rows.append({"body": body, "tip_mm": leg["tip_mm"],
                         "take_up": leg.get("take_up")})
            print("  z:", leg["tip_mm"][2])
    finally:
        D.home()
    Path("/tmp/task56_probe.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
