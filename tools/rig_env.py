#!/usr/bin/env python3
"""Print the committed rig environment as shell assignments.

The launcher used to hardcode ``ROBOT_GRIPPER_ASSETS="$ROOT/.private/gripper-assets"``
- the *older* mount - whenever that directory existed, and never set
``ROBOT_GRIPPER`` at all, so every sim run silently rendered the stock tool.
This helper makes the launcher read the committed profile instead of a literal:

    eval "$(.../python tools/rig_env.py --export)"

Prints nothing but ``KEY=value`` lines on stdout; the human-readable note goes to
stderr so ``eval`` stays safe.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))

import rig_profile  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", action="store_true", help="KEY=value lines for eval")
    ap.add_argument("--keys", default="ROBOT_GRIPPER,ROBOT_GRIPPER_ASSETS,ROBOT_WRIST_CAMERA",
                    help="comma list; profile-derived where the profile defines them")
    args = ap.parse_args(argv)

    profile, _manifest = rig_profile.load_profile()
    values = {
        "ROBOT_GRIPPER": profile["tool"]["gripper"],
        "ROBOT_GRIPPER_ASSETS": str((ROOT / profile["tool"]["asset_pack"]).resolve()),
        "ROBOT_WRIST_CAMERA": profile["capture"]["camera_source"],
        "ROBOT_WRIST_FOVY": str(profile["capture"]["fovy_deg"]),
    }
    wanted = [k.strip() for k in args.keys.split(",") if k.strip()]
    missing = [k for k in wanted if k not in values]
    if missing:
        print(f"rig_env: no profile value for {', '.join(missing)}", file=sys.stderr)
        return 2
    for key in wanted:
        if args.export:
            print(f"{key}={values[key]!s}")
        else:
            print(json.dumps({key: values[key]}))
    print(f"rig_env: from rig_profile/static.json rev {profile['revision']} "
          f"({profile['name']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
