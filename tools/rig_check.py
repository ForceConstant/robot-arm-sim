#!/usr/bin/env python3
"""Preflight gate for every tool that builds or measures the rig.

    python tools/rig_check.py                 # resolve, print rows, exit 0/3
    python tools/rig_check.py --deep          # + one MuJoCo build for the mount gap
    python tools/rig_check.py --json          # machine-readable header only
    python tools/rig_check.py --mode warn     # report, never refuse

Exit 3 means the resolved static rig disagrees with ``rig_profile/static.json``;
the refusal names the expected and the resolved value for every mismatch.

Run it with the environment the tool will use.  A tool started with
``ROBOT_GRIPPER`` unset resolves ``stock`` and is refused here instead of
rendering fovy 36 deg (f = 739 px) against a 552 px metrology lens.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="enforce", choices=("enforce", "warn", "off"))
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--component", default="tools/rig_check.py")
    args = ap.parse_args(argv)

    # chess_sim.scene prints its banner at import; keep stdout clean so `--json`
    # is parseable.  The banner is not lost - it lands on stderr.
    real_stdout = sys.stdout
    header = None
    refusal = None
    with contextlib.redirect_stdout(sys.stderr):
        import rig_profile  # noqa: PLC0415
        try:
            header = rig_profile.enforce(mode=args.mode, component=args.component,
                                         deep=args.deep, emit=False)
        except rig_profile.RigProfileMismatch as exc:
            refusal = exc

    if refusal is not None:
        with contextlib.redirect_stdout(sys.stderr):
            text = rig_profile.format_refusal(refusal.header)
        print(text, file=sys.stderr)
        if args.json:
            print(json.dumps(refusal.header, indent=2, sort_keys=True), file=real_stdout)
        return 3

    if args.json:
        print(json.dumps(header, indent=2, sort_keys=True), file=real_stdout)
    else:
        for key, row in header["rows"].items():
            mark = ("DEEP" if row.get("deferred") else
                    "OK  " if row["static_ok"] else "DIFF")
            print(f"{mark} {key}: {row['resolved']!r}  <- {row['source']}")
        print(f"rig profile {header['profile']['name']} rev "
              f"{header['profile']['revision']} "
              f"canonical {header['profile']['canonical_sha256'][:16]} "
              f"ok={header['ok']}")
    return 0 if header["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
