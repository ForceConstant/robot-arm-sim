#!/usr/bin/env python3
"""Final calibrated-aim grasp of the pawn using the physical laser midpoint.

Starts from the current high pose (aim already roughly on the pawn), refines
the calibrated aim point using same-frame raw marker homography + laser
midpoint, then records the descent, slow close and lift from the console
/stream in a separate process.  Absolute xyz targets hold the corrected xy.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tools")]
from chess_sim import fiducials                              # noqa: E402
from chess_sim.charuco_face import corners_mm                # noqa: E402

_s = importlib.util.spec_from_file_location(
    "g", ROOT / "tools/task61_calibrated_grasp_gif_20261219.py")
g = importlib.util.module_from_spec(_s)
_s.loader.exec_module(g)
_so = importlib.util.spec_from_file_location(
    "ov", ROOT / "tools/dual_laser_live_overlay.py")
ov = importlib.util.module_from_spec(_so)
_so.loader.exec_module(ov)

# Base centre of the pawn measured from the pre-grasp raw frame (marker
# homography; the pawn is on e6 but sits ~7 mm toward the left edge).
TARGET = np.array([2.2, 35.4])        # current pawn centre (post-nudge final4 frame)
OUT = ROOT / "reports/task61_grasp_e6_final6_20261219"
JAW_OPEN, JAW_CLOSE, Z_GRASP = 100.0, 13.0, 10.0


def physical_aim(label: str):
    """Same-frame marker homography -> laser midpoint board mm (raw capture)."""
    cap = None
    for _ in range(4):
        cap = g.post("/capture-view", {"label": label}, timeout=30)
        if cap.get("name"):
            break
        time.sleep(0.9)
    if not cap or not cap.get("name"):
        return None, {"error": "capture refused", "last": cap}
    path = ROOT / "live/captures" / f"{cap['name']}.jpg"
    im = cv2.imread(str(path))
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    dets = fiducials.detect_markers(rgb)
    ids = sorted(int(d.marker_id) for d in dets)
    if len(ids) < 2:
        return None, {"markers": ids, "name": cap.get("name")}
    det = ov.detect_bloom_spots(rgb)
    cs = det["centers_px"]
    O, I = [], []
    for d in dets:
        O.append(np.asarray(corners_mm(int(d.marker_id)), float))
        I.append(np.asarray(d.corners, float))
    H, _ = cv2.findHomography(np.vstack(O).astype(float),
                              np.vstack(I).astype(float), 0)
    if H is None:
        return None, {"error": "no homography", "markers": ids}
    Hi = np.linalg.inv(H)

    def p2b(px):
        v = Hi @ np.array([px[0], px[1], 1.0])
        return v[:2] / v[2]

    b0, b1 = p2b(cs[0]), p2b(cs[1])
    mid = (b0 + b1) / 2.0
    info = {"name": cap.get("name"), "markers": ids,
            "centers_px": [[round(float(x), 1), round(float(y), 1)] for x, y in cs],
            "board_spots": [[round(float(x), 1), round(float(y), 1)]
                            for x, y in (b0, b1)],
            "separation_mm": round(float(np.linalg.norm(b0 - b1)), 1)}
    return mid, info


def align_physical(z_hold: float, max_iters: int = 4, gain: float = 0.8,
                   tol: float = 2.5):
    last = None
    for i in range(max_iters):
        time.sleep(0.8)
        P, info = physical_aim(f"aim_phys_{i}")
        print(f"[align {i}] physical={None if P is None else P.round(2).tolist()} "
              f"err={None if P is None else round(float(np.linalg.norm(P - TARGET)), 2)} "
              f"{info}", flush=True)
        if P is None:
            return False, last
        last = P
        err = float(np.linalg.norm(P - TARGET))
        if err <= tol:
            return True, P
        delta = (TARGET - P) * gain
        tip = g.pose()["tip_mm"]
        tx = round(float(tip[0] + delta[0]), 2)
        ty = round(float(tip[1] + delta[1]), 2)
        print(f"  move xyz -> ({tx}, {ty}, {z_hold:.1f})", flush=True)
        g.move_leg({"mode": "xyz", "x_mm": tx, "y_mm": ty,
                    "z_mm": round(float(z_hold), 2), "tolerance_mm": 3.0,
                    "min_tip_z_mm": 20.0},
                   f"align phys {i}", min_path_z=20.0)
    return False, last


def main() -> int:
    log = {"target_mm": TARGET.tolist(), "events": []}
    OUT.mkdir(parents=True, exist_ok=True)

    def save():
        (OUT / "grasp_log.json").write_text(json.dumps(log, indent=2) + "\n")

    b = g.bridge()
    print("START", b.get("mode"), b.get("fault"), b.get("joints"), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        print("ABORT bridge not ready")
        return 1
    tip0 = g.pose()["tip_mm"]
    print("tip0", tip0, flush=True)
    # Ensure jaws are open (they were set to 64 before; this is a no-op if so).
    g.jaw(JAW_OPEN, "open jaws")
    z_hold = round(float(tip0[2]), 2)
    ok, P0 = align_physical(z_hold)
    log["align"] = {"ok": ok, "P": None if P0 is None else P0.round(2).tolist(),
                    "z_hold": z_hold}
    save()
    if P0 is None:
        print("ABORT: cannot measure physical aim")
        return 2
    if float(np.linalg.norm(P0 - TARGET)) > 5.5:
        print("ABORT: physical aim still off by",
              round(float(np.linalg.norm(P0 - TARGET)), 2), "mm")
        return 3
    tip = g.pose()["tip_mm"]
    hold_x, hold_y = round(float(tip[0]), 2), round(float(tip[1]), 2)
    print("aligned tip", tip, "hold", hold_x, hold_y, flush=True)

    # Mark the target and start the clean recorded attempt from here.
    g.post("/aim", {"x_mm": float(TARGET[0]), "y_mm": float(TARGET[1]),
                    "z_mm": Z_GRASP, "label": "pawn@e6"})
    rec = g.Recorder(OUT)
    rec.start()
    time.sleep(1.0)
    mp4 = OUT / "grasp_e6.mp4"
    try:
        # Descend to z40; then measure/re-correct the physical aim once more.
        for z, floor in ((55.0, 35.0), (40.0, 28.0)):
            print(f"\n[leg] descend xyz z{z:g}", flush=True)
            g.move_leg({"mode": "xyz", "x_mm": hold_x, "y_mm": hold_y,
                        "z_mm": z, "tolerance_mm": 3.0,
                        "min_tip_z_mm": max(10.0, floor)},
                       f"descend z{z:g}", min_path_z=floor - 2.0)
            log.setdefault("descent", []).append({"z": z, "tip": g.pose()["tip_mm"]})
            save()
        ok40, P40 = align_physical(40.0, max_iters=4, gain=1.4, tol=2.5)
        log["align_z40"] = {"ok": ok40,
                            "P": None if P40 is None else P40.round(2).tolist()}
        save()
        tip = g.pose()["tip_mm"]
        hold_x, hold_y = round(float(tip[0]), 2), round(float(tip[1]), 2)
        print("at z40 tip/hold", tip, hold_x, hold_y, flush=True)

        for z, floor in ((28.0, 20.0), (20.0, 14.0), (Z_GRASP, 10.0)):
            print(f"\n[leg] descend xyz z{z:g}", flush=True)
            g.move_leg({"mode": "xyz", "x_mm": hold_x, "y_mm": hold_y,
                        "z_mm": z, "tolerance_mm": 3.0,
                        "min_tip_z_mm": max(10.0, floor)},
                       f"descend z{z:g}", min_path_z=floor - 2.0)
            log.setdefault("descent", []).append({"z": z, "tip": g.pose()["tip_mm"]})
            save()
            if z > Z_GRASP + 1:
                okz, Pz = align_physical(z, max_iters=2, gain=1.4, tol=2.8)
                log.setdefault("align_lower", []).append(
                    {"z": z, "ok": okz, "P": None if Pz is None else Pz.round(2).tolist()})
                save()
                tip = g.pose()["tip_mm"]
                hold_x, hold_y = round(float(tip[0]), 2), round(float(tip[1]), 2)
                print(f"after align z{z:g}: hold", hold_x, hold_y, flush=True)
        p_grasp = g.pose()
        log["at_grasp"] = {"tip": p_grasp["tip_mm"],
                           "joints": p_grasp["joints_deg"]}
        print("AT GRASP", p_grasp["tip_mm"], p_grasp["joints_deg"], flush=True)

        print("\nSLOW CLOSE", flush=True)
        for jv in np.linspace(JAW_OPEN, JAW_CLOSE, 11):
            g.jaw(float(jv), f"close {jv:.1f}", check=False)
        time.sleep(0.8)
        log["jaw_after_close"] = g.bridge()["joints"]["gripper"]
        log["event"] = "close"
        print("jaw after close", log["jaw_after_close"], flush=True)
        save()

        for z, floor in ((30.0, 12.0), (45.0, 12.0), (60.0, 12.0)):
            print(f"\n[leg] lift xyz z{z:g}", flush=True)
            g.move_leg({"mode": "xyz", "x_mm": hold_x, "y_mm": hold_y,
                        "z_mm": z, "tolerance_mm": 3.0,
                        "min_tip_z_mm": 10.0},
                       f"lift z{z:g}", min_path_z=10.0)
            log.setdefault("lift", []).append({"z": z, "tip": g.pose()["tip_mm"]})
            save()
        log["lifted"] = {"tip": g.pose()["tip_mm"],
                         "joints": g.pose()["joints_deg"]}
        print("LIFTED", log["lifted"], flush=True)
    except Exception as exc:                      # noqa: BLE001
        log["error"] = f"{type(exc).__name__}: {exc}"
        print("ABORT:", log["error"], flush=True)
        save()
    finally:
        info = rec.stop_rec(mp4)
        log["recording"] = info
        print("RECORDING", info, flush=True)
        save()
        try:
            cap = g.post("/capture-view", {"label": "final_after_lift"}, timeout=30)
            log["post_capture"] = {"name": cap.get("name"),
                                   "markers": [int(m["id"]) for m in (cap.get("markers") or [])]}
            print("POST CAPTURE", log["post_capture"], flush=True)
        except Exception as exc:
            print("post capture failed", exc, flush=True)
        log["final"] = {"tip": g.pose()["tip_mm"],
                        "joints": g.bridge().get("joints"),
                        "mode": g.bridge().get("mode"),
                        "fault": g.bridge().get("fault")}
        save()
    return 0 if not log.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
