#!/usr/bin/env python3
"""Approach the pawn on e5 with open jaws; save wrist-camera stills per height.

Uses the dual-laser calibrated aim at high pose, then descends with absolute
xyz targets (xy held) and captures one raw frame at each approach height.
Returns home at the end; the jaws stay open (no close).
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tools")]
_s = importlib.util.spec_from_file_location(
    "g", ROOT / "tools/task61_calibrated_grasp_gif_20261219.py")
g = importlib.util.module_from_spec(_s)
_s.loader.exec_module(g)
_sf = importlib.util.spec_from_file_location(
    "fin", ROOT / "tools/task61_calibrated_grasp_final_20261219.py")
fin = importlib.util.module_from_spec(_sf)
_sf.loader.exec_module(fin)

TARGET = np.array([14.0, 14.0])       # e5 centre, board mm
OUT = ROOT / "reports/task61_approach_e5_20261219"


def save_still(name: str, tip, entries: list):
    rgb, _ = g.t50.capture()
    rgb = np.asarray(rgb)
    path = OUT / f"{name}.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    entries.append({"name": name, "tip": [round(float(v), 2) for v in tip],
                    "pose": g.pose().get("joints_deg")})
    print("STILL", name, "tip", tip, flush=True)


def contact_sheet(names: list, entries: list):
    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans.ttf", 20)
        bold = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = bold = ImageFont.load_default()
    tiles = []
    for name in names:
        im = Image.open(OUT / f"{name}.jpg").convert("RGB")
        im = im.resize((480, 360), Image.Resampling.LANCZOS)
        e = next((x for x in entries if x["name"] == name), {})
        tiles.append((name, e, im))
    cols, rows = 3, 2
    sheet = Image.new("RGB", (cols * 480, rows * (360 + 42)), (12, 14, 18))
    dr = ImageDraw.Draw(sheet)
    for i, (name, e, im) in enumerate(tiles):
        x, y = (i % cols) * 480, (i // cols) * (360 + 42)
        sheet.paste(im, (x, y + 42))
        dr.text((x + 8, y + 8),
                f"{name}  tip=({e.get('tip', ['?'])[0]}, {e.get('tip', ['?'])[1]}, {e.get('tip', ['?'])[2]}) mm",
                fill=(235, 240, 245), font=bold)
    sheet.save(OUT / "approach_sheet.jpg", quality=90)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = g.bridge()
    print("START", b.get("mode"), b.get("fault"), b.get("joints"), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        print("ABORT bridge not ready")
        return 1
    g.jaw(100.0, "open jaws")
    entries = []
    try:
        ap = g.aim_to(TARGET, tol=1.5, max_steps=6)
        print("high aim", ap.get("aim_board_mm"), ap.get("final_error_mm"), flush=True)
        z_hold = round(float(g.pose()["tip_mm"][2]), 2)
        for i in range(3):
            P, info = fin.physical_aim(f"high_phys_{i}")
            print("physical high", None if P is None else P.round(2).tolist(),
                  info, flush=True)
            if P is None:
                break
            err = float(np.linalg.norm(P - TARGET))
            if err <= 2.5:
                break
            delta = (TARGET - P) * 0.8
            tip = g.pose()["tip_mm"]
            g.move_leg({"mode": "xyz",
                        "x_mm": round(float(tip[0] + delta[0]), 2),
                        "y_mm": round(float(tip[1] + delta[1]), 2),
                        "z_mm": z_hold, "tolerance_mm": 3.0,
                        "min_tip_z_mm": 20.0}, f"aim high {i}", min_path_z=20.0)
        tip = g.pose()["tip_mm"]
        hold_x, hold_y = round(float(tip[0]), 2), round(float(tip[1]), 2)
        save_still("0_aligned_high", tip, entries)
        for name, z, floor in (("1_z60", 60.0, 35.0), ("2_z40", 40.0, 28.0),
                               ("3_z25", 25.0, 18.0), ("4_z15", 15.0, 10.0)):
            print(f"\n[leg] descend z{z:g}", flush=True)
            g.move_leg({"mode": "xyz", "x_mm": hold_x, "y_mm": hold_y,
                        "z_mm": z, "tolerance_mm": 3.0,
                        "min_tip_z_mm": max(10.0, floor)},
                       f"descend z{z:g}", min_path_z=floor - 2.0)
            tip = g.pose()["tip_mm"]
            if z <= 40.0:
                hold_x, hold_y = round(float(tip[0]), 2), round(float(tip[1]), 2)
            save_still(name, tip, entries)
    except Exception as exc:                      # noqa: BLE001
        print("ABORT:", type(exc).__name__, exc, flush=True)
    finally:
        (OUT / "approach.json").write_text(json.dumps(entries, indent=2) + "\n")
        try:
            p = subprocess.run([str(ROOT / ".venv/bin/python"),
                                str(ROOT / "tools/home_arm.py"),
                                "--reason", "task61 approach stills"],
                               cwd=str(ROOT), capture_output=True, text=True,
                               timeout=180)
            print((p.stdout + p.stderr).strip()[-300:], flush=True)
        except Exception as exc:
            print("home failed", exc, flush=True)
        try:
            names = [e["name"] for e in entries]
            contact_sheet(names, entries)
            print("SHEET", OUT / "approach_sheet.jpg", flush=True)
        except Exception as exc:
            print("sheet failed", exc, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
