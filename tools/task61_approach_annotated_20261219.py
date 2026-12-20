#!/usr/bin/env python3
"""Approach the pawn on e5 with open jaws; save ANNOTATED /stream stills.

Same motion as task61_approach_stills_20261219.py, but each still is taken from
the live console /stream so it carries the overlay: the magenta *cmd* point
(POST /aim target) and the yellow aim-ray reticle (/aim-point).  The /aim
target is set to e5 before moving.  From z60 down, every descent step is
followed by a closed-loop XY servo on the live aim point: read
/aim-point aim_board_mm, translate the tool by (target - aim) with a rel
move (its z-hold trim crosses the servo deadband) and re-read until the
yellow aim reticle lands on the magenta cmd point (Brian, 2026-12-19:
final approach servos aim point to cmd point).  Jaws stay open;
arm homes at the end.
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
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
Z_GRASP = 15.0
OUT = ROOT / "reports/task61_approach_e5_servo_stable_20261219"


def grab_annotated(name: str, tip, entries: list) -> None:
    """One annotated frame from the console MJPEG stream."""
    tmp = Path("/tmp/openclaw/task61_grab")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    stop = tmp / "stream.stop"
    proc = subprocess.Popen(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "tools/stream_capture_child.py"),
         "--console", g.C, "--frames-dir", str(tmp / "frames"),
         "--manifest", str(tmp / "manifest.json"), "--stop-file", str(stop)],
        cwd=str(ROOT))
    frames = sorted((tmp / "frames").glob("f*.jpg")) if (tmp / "frames").exists() else []
    deadline = time.time() + 25.0
    while time.time() < deadline:
        frames = sorted((tmp / "frames").glob("f*.jpg"))
        if len(frames) >= 4:
            break
        time.sleep(0.2)
    stop.write_text("stop\n")
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    frames = sorted((tmp / "frames").glob("f*.jpg"))
    if not frames:
        print("NO STREAM FRAMES for", name, flush=True)
        return
    src = frames[-1]
    shutil.copyfile(src, OUT / f"{name}.jpg")
    ap = g.get("/aim-point")
    aim = g.get("/aim")
    entries.append({"name": name,
                    "tip": [round(float(v), 2) for v in tip],
                    "pose": g.pose().get("joints_deg"),
                    "stream_frames": len(frames),
                    "aim_set": aim,
                    "aim_point": {k: ap.get(k) for k in
                                  ("ok", "reason", "aim_pixel", "aim_board_mm",
                                   "tip_pixel", "offset_px")}})
    print("STILL", name, "tip", tip, "frames", len(frames),
          "aim_ok", ap.get("ok"), "aim_px", ap.get("aim_pixel"),
          "board", ap.get("aim_board_mm"), flush=True)


def stable_aim(max_age_s: float = 0.8, need: int = 3, agree_mm: float = 1.0,
               timeout: float = 6.0):
    """Aim readout that is same-frame, fresh and repeated-agreeing.

    A single /aim-point read right after a descent can be the carried prior
    marker solve from the previous pose (frame_carried=True, stale age); that
    is ~5 mm off in board y and made the servo accept a false convergence.
    Wait for `need` consecutive fresh same-frame readings within 1 mm.
    """
    t0 = time.time()
    got: list[dict] = []
    last = None
    while time.time() - t0 < timeout:
        ap = g.get("/aim-point")
        last = ap
        age = ap.get("frame_meas_age_s")
        fresh = (bool(ap.get("ok")) and bool(ap.get("aim_board_mm"))
                 and bool(ap.get("prior_measured"))
                 and not bool(ap.get("frame_carried", False))
                 and age is not None and float(age) <= max_age_s)
        if fresh:
            got.append(ap)
            if len(got) >= need:
                pts = [s["aim_board_mm"][:2] for s in got[-need:]]
                spread = max(math.hypot(a[0] - b[0], a[1] - b[1])
                             for i, a in enumerate(pts) for b in pts[i + 1:])
                if spread <= agree_mm:
                    return got[-1], {"ok": True, "spread_mm": round(spread, 2),
                                     "samples": len(got),
                                     "age_s": float(age),
                                     "frame_carried": False}
        else:
            got = []
        time.sleep(0.22)
    return None, {"ok": False, "reason": "no fresh agreeing aim read",
                  "last_aim": (last or {}).get("aim_board_mm"),
                  "last_carried": (last or {}).get("frame_carried"),
                  "last_age_s": (last or {}).get("frame_meas_age_s")}


def servo_aim(z_hold: float, floor: float, tol: float = 2.5, gain: float = 0.9,
              max_iters: int = 4) -> tuple[bool, list]:
    """Closed-loop XY servo: move the tool until aim_board_mm == TARGET."""
    rows = []
    for i in range(max_iters):
        ap, info = stable_aim()
        if ap is None:
            print("  servo: no stable fresh aim read", info, flush=True)
            rows.append({"iter": i, "read_failed": info})
            return False, rows
        ab = ap.get("aim_board_mm")
        ok = bool(ap.get("ok"))
        ex, ey = (float(TARGET[0]) - float(ab[0]),
                  float(TARGET[1]) - float(ab[1]))
        err = math.hypot(ex, ey)
        tip = g.pose()["tip_mm"]
        rows.append({"iter": i, "aim_mm": [round(float(ab[0]), 2), round(float(ab[1]), 2)],
                     "err_mm": round(err, 2), "ok": ok,
                     "tip": [round(float(v), 2) for v in tip],
                     "read": info,
                     "frame_age_s": ap.get("frame_age_s"),
                     "frame_meas_age_s": ap.get("frame_meas_age_s"),
                     "frame_source": ap.get("frame_source"),
                     "frame_carried": ap.get("frame_carried"),
                     "seed_source": ap.get("seed_source"),
                     "prior_measured": ap.get("prior_measured"),
                     "square": ap.get("square")})
        print(f"  [servo {i}] aim=({ab[0]:.2f},{ab[1]:.2f}) err={err:.2f} mm "
              f"ok={ok} age={ap.get('frame_meas_age_s')} spread={info.get('spread_mm')} "
              f"tip={[round(float(v), 2) for v in tip]}", flush=True)
        if ok and err <= tol:
            return True, rows
        if not ok:
            return False, rows
        dx = max(-12.0, min(12.0, gain * ex))
        dy = max(-12.0, min(12.0, gain * ey))
        # rel (not xyz): rel's z-hold trim pushes the joint target past the
        # measured residual to cross the servos' ~2-4 deg deadband.  A small
        # xyz step lands inside that band and is silently swallowed, which is
        # why the xyz servo stalled at 3-6 mm on the first run.
        g.move_leg({"mode": "rel", "dx_mm": round(dx, 2), "dy_mm": round(dy, 2),
                    "dz_mm": 0.0, "tolerance_mm": 2.0,
                    "min_tip_z_mm": float(floor), "z_hold": True,
                    "z_hold_tol_mm": 1.5},
                   f"servo aim {i}", min_path_z=floor - 2.0)
        time.sleep(0.7)
    return False, rows



def colour_counts(path: Path) -> dict:
    """Count pixels near the overlay's MAGENTA (cmd) and AIM_RAY colours."""
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.int16)
    out = {}
    for label, rgb in (("cmd_magenta", (255, 60, 235)),
                       ("aim_yellow", (0, 235, 255))):
        d = np.abs(img - np.array(rgb, np.int16)).max(axis=2)
        out[label] = int((d <= 60).sum())
    return out


def contact_sheet(names: list, entries: list):
    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans.ttf", 20)
        bold = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = bold = ImageFont.load_default()
    tiles = []
    for name in names:
        p = OUT / f"{name}.jpg"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        im = im.resize((int(im.width * 360 / im.height), 360),
                       Image.Resampling.LANCZOS)
        e = next((x for x in entries if x["name"] == name), {})
        tiles.append((name, e, im))
    if not tiles:
        return
    tw, th = tiles[0][2].size
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 42)), (12, 14, 18))
    dr = ImageDraw.Draw(sheet)
    for i, (name, e, im) in enumerate(tiles):
        x, y = (i % cols) * tw, (i // cols) * (th + 42)
        sheet.paste(im, (x, y + 42))
        dr.text((x + 8, y + 8),
                f"{name}  tip=({e.get('tip', ['?'])[0]}, {e.get('tip', ['?'])[1]}, "
                f"{e.get('tip', ['?'])[2]}) mm",
                fill=(235, 240, 245), font=bold)
    sheet.save(OUT / "approach_sheet.jpg", quality=90)
    print("SHEET", OUT / "approach_sheet.jpg", sheet.size, flush=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = g.bridge()
    print("START", b.get("mode"), b.get("fault"), b.get("joints"), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        print("ABORT bridge not ready")
        return 1
    print("POST /aim", TARGET, flush=True)
    print(g.post("/aim", {"x_mm": float(TARGET[0]), "y_mm": float(TARGET[1]),
                          "z_mm": Z_GRASP, "label": "pawn@e5"}), flush=True)
    g.jaw(100.0, "open jaws")
    entries = []
    try:
        hold_x, hold_y = float(TARGET[0]), float(TARGET[1])
        print("\n[leg] approach e5 z80", flush=True)
        g.move_leg({"mode": "xyz", "x_mm": hold_x, "y_mm": hold_y,
                    "z_mm": 80.0, "tolerance_mm": 3.0,
                    "min_tip_z_mm": 35.0}, "approach e5 z80",
                   min_path_z=30.0)
        grab_annotated("0_z80", g.pose()["tip_mm"], entries)
        for name, z, floor in (("1_z60", 60.0, 35.0), ("2_z40", 40.0, 28.0),
                               ("3_z25", 25.0, 18.0), ("4_z15", 15.0, 10.0)):
            print(f"\n[leg] descend z{z:g}", flush=True)
            g.move_leg({"mode": "xyz", "x_mm": hold_x, "y_mm": hold_y,
                        "z_mm": z, "tolerance_mm": 3.0,
                        "min_tip_z_mm": max(10.0, floor)},
                       f"descend z{z:g}", min_path_z=floor - 2.0)
            print(f"[servo] aim point -> cmd point at z{z:g}", flush=True)
            ok, rows = servo_aim(z, floor)
            print(f"[servo] z{z:g} converged={ok}", flush=True)
            tip = g.pose()["tip_mm"]
            hold_x, hold_y = round(float(tip[0]), 2), round(float(tip[1]), 2)
            grab_annotated(name, tip, entries)
            entries[-1]["servo"] = {"converged": ok, "rows": rows}
    except Exception as exc:                      # noqa: BLE001
        print("ABORT:", type(exc).__name__, exc, flush=True)
    finally:
        for e in entries:
            p = OUT / f"{e['name']}.jpg"
            if p.exists():
                e["colours"] = colour_counts(p)
                print("COLOURS", e["name"], e["colours"], flush=True)
        (OUT / "approach.json").write_text(json.dumps(entries, indent=2) + "\n")
        try:
            p = subprocess.run([str(ROOT / ".venv/bin/python"),
                                str(ROOT / "tools/home_arm.py"),
                                "--reason", "task61 approach stills annotated"],
                               cwd=str(ROOT), capture_output=True, text=True,
                               timeout=180)
            print((p.stdout + p.stderr).strip()[-300:], flush=True)
        except Exception as exc:
            print("home failed", exc, flush=True)
        try:
            names = [e["name"] for e in entries]
            contact_sheet(names, entries)
        except Exception as exc:
            print("sheet failed", exc, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
