#!/usr/bin/env python3
"""Sample /aim-point without moving at a low approach pose to see readout flips.

Moves open-jawed to e5 at z80 -> z60 -> z40, then records /aim-point and the
target overlay's marker/board fields once per ~0.25 s for a few seconds with
the arm motionless.  Homes in a finally block.  No close, no piece touched.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tools")]
_s = importlib.util.spec_from_file_location(
    "g", ROOT / "tools/task61_calibrated_grasp_gif_20261219.py")
g = importlib.util.module_from_spec(_s)
_s.loader.exec_module(g)
OUT = ROOT / "reports/task61_aim_readout_probe_20261219"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = g.bridge()
    print("START", b.get("mode"), b.get("fault"), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        print("ABORT bridge not ready")
        return 1
    g.post("/aim", {"x_mm": 14.0, "y_mm": 14.0, "z_mm": 15.0,
                    "label": "pawn@e5"})
    g.jaw(100.0, "open jaws")
    rows = []
    try:
        for z, floor in ((80.0, 35.0), (60.0, 35.0), (40.0, 28.0)):
            g.move_leg({"mode": "xyz", "x_mm": 14.0, "y_mm": 14.0, "z_mm": z,
                        "tolerance_mm": 3.0, "min_tip_z_mm": floor},
                       f"probe z{z:g}", min_path_z=floor - 2.0)
        print("PROBE POSE", g.pose()["tip_mm"], "joints", g.pose()["joints_deg"],
              flush=True)
        t0 = time.time()
        for i in range(24):
            ap = g.get("/aim-point")
            st = g.get("/state")
            tg = st.get("target") or {}
            bd = tg.get("board") or {}
            row = {
                "i": i, "t": round(time.time() - t0, 2),
                "aim_board_mm": ap.get("aim_board_mm"),
                "aim_pixel": ap.get("aim_pixel"),
                "square": ap.get("square"),
                "ok": ap.get("ok"),
                "frame_source": ap.get("frame_source"),
                "frame_age_s": ap.get("frame_age_s"),
                "n_markers": len(tg.get("markers") or []),
                "ids": [int(m.get("id")) for m in (tg.get("markers") or [])],
                "pose_source": bd.get("pose_source"),
                "n_in_view": bd.get("n_in_view"),
                "rms_px": bd.get("rms_px"),
                "max_px": bd.get("max_px"),
                "target_status": tg.get("status"),
                "piece": (tg.get("piece") or {}).get("label"),
                "tip_mm": st.get("tool_tip"),
            }
            rows.append(row)
            print("SAMPLE", json.dumps(row), flush=True)
            time.sleep(0.25)
    finally:
        (OUT / "samples.json").write_text(json.dumps(rows, indent=2) + "\n")
        try:
            p = subprocess.run([str(ROOT / ".venv/bin/python"),
                                str(ROOT / "tools/home_arm.py"),
                                "--reason", "task61 aim readout probe"],
                               cwd=str(ROOT), capture_output=True, text=True,
                               timeout=180)
            print((p.stdout + p.stderr).strip()[-300:], flush=True)
        except Exception as exc:
            print("home failed", exc, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
