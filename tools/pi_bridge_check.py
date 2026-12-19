#!/usr/bin/env python3
"""Report drift between the repo's copy of the Pi bridge and what is running.

The Pi is not a git checkout.  Its source files, its systemd unit and its drop-in
are installed by hand, so the only way to know the repo still describes the rig is
to compare them.  This does that and exits non-zero on any difference.

Run it from a host that can reach the Pi over SSH (the agent host has the key; the
BC-250 does not).

    .venv/bin/python tools/pi_bridge_check.py
    .venv/bin/python tools/pi_bridge_check.py --host pi@192.168.1.167

Files compared:

    /home/pi/so101-bridge/app.py                  live/pi_bridge/app.py
    /home/pi/so101-bridge/protocol.py             live/pi_bridge/protocol.py
    /home/pi/so101-bridge/camera_controls.json    live/pi_bridge/camera_controls.json
    /etc/systemd/system/so101-bridge.service      live/pi_bridge/so101-bridge.service
    .../so101-bridge.service.d/speed-cap.conf     live/pi_bridge/so101-bridge.service.d/

``token.txt`` is deliberately not compared and never committed: it is a secret
provisioned on the Pi alone.
"""
from __future__ import annotations

import argparse, hashlib, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAIRS = [
    ("/home/pi/so101-bridge/app.py", ROOT / "live/pi_bridge/app.py"),
    ("/home/pi/so101-bridge/protocol.py", ROOT / "live/pi_bridge/protocol.py"),
    ("/home/pi/so101-bridge/camera_controls.json", ROOT / "live/pi_bridge/camera_controls.json"),
    ("/etc/systemd/system/so101-bridge.service", ROOT / "live/pi_bridge/so101-bridge.service"),
    ("/etc/systemd/system/so101-bridge.service.d/speed-cap.conf",
     ROOT / "live/pi_bridge/so101-bridge.service.d/speed-cap.conf"),
    ("/etc/systemd/system/so101-bridge.service.d/camera.conf",
     ROOT / "live/pi_bridge/so101-bridge.service.d/camera.conf"),
]


def remote_sha(host: str, path: str) -> str | None:
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", host,
         f"sha256sum {path} 2>/dev/null || echo MISSING"],
        capture_output=True, text=True, timeout=30)
    out = (res.stdout or "").strip()
    if not out or "MISSING" in out:
        return None
    return out.split()[0]


def local_sha(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="pi@192.168.1.167")
    # --root lets this run anywhere with Pi access, including against a copy of
    # the repo (the BC-250 has no Pi key, so the check runs from the agent host).
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root)
    pairs = [(remote, root / rel.relative_to(ROOT))
             for remote, rel in DEFAULT_PAIRS]

    drift, missing = [], []
    for remote, local in pairs:
        r, l = remote_sha(args.host, remote), local_sha(local)
        name = remote.split("so101-bridge")[-1] or remote
        if r is None:
            missing.append((name, remote))
            print(f"  MISSING on the rig   {name}")
        elif l is None:
            missing.append((name, str(local)))
            print(f"  MISSING in the repo  {name}  ({local})")
        elif r != l:
            drift.append((name, remote, str(local)))
            print(f"  DIFFERS              {name}\n"
                  f"      rig  {r[:16]}\n      repo {l[:16]}")
        else:
            print(f"  identical            {name}")

    if not drift and not missing:
        print("\nrepo matches the running bridge")
        return 0
    print(f"\n{len(drift)} differing, {len(missing)} missing - the repo does not "
          f"describe the running rig")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
