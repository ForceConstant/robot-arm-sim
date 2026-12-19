#!/usr/bin/env python3
"""Task 61 — dual test-finger laser midpoint sweep for aim-ray calibration.

Runs on the BC-250 against the live console (:8081) and bridge.  It never
commands the gripper; each leg carries the current jaw value and aborts if the
measured gripper moves >1 deg.  At each pose it captures a frame, solves the
printed ChArUco face with >=2 markers, detects the two laser lobes by weighted
2-means and averages them in board mm, and saves the raw frame + camera-frame
point for the fit stage.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tools")]
_spec = importlib.util.spec_from_file_location(
    "t50", ROOT / "tools/task50_irl_20261208.py")
t50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t50)
t50.CONSOLE = "http://127.0.0.1:8081"
CONSOLE = t50.CONSOLE
from chess_sim import fiducials  # noqa: E402

_ospec = importlib.util.spec_from_file_location(
    "live_overlay", ROOT / "tools/dual_laser_live_overlay.py")
_overlay = importlib.util.module_from_spec(_ospec)
_ospec.loader.exec_module(_overlay)

OUT = ROOT / "reports/task61_aim_calib_20261219.json"
FRAMES = ROOT / "reports/task61_aim_calib_20261219_frames"
D5 = (-14.0, 14.0)           # empty square, same as task 59
HEIGHTS = [85.0, 75.0, 65.0, 55.0, 45.0, 35.0, 28.0]
GRASP_Z = 22.4


def joint_state():
    st = t50.http_get(CONSOLE + "/state")
    b = st.get("bridge") or {}
    j = b.get("joints") or {}
    pose = t50.http_get(CONSOLE + "/pose")
    return b, j, pose


def wait_frame(max_age=1.0, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            ap = t50.http_get(CONSOLE + "/aim-point")
            age = ap.get("frame_meas_age_s")
            if age is not None and float(age) <= max_age:
                return ap
        except Exception:
            pass
        time.sleep(0.15)
    return t50.http_get(CONSOLE + "/aim-point")


def homography(dets):
    obj, img = [], []
    for d in dets:
        c = np.asarray(t50.BOARD.layout.corners_mm(int(d.marker_id)), float)
        p = np.asarray(d.corners, float)
        obj.append(c)
        img.append(p)
    if not obj:
        return None
    return cv2.findHomography(np.vstack(obj).astype(float),
                              np.vstack(img).astype(float), 0)[0]


def px_to_board(H, px):
    v = np.linalg.inv(H) @ np.array([px[0], px[1], 1.0])
    return v[:2] / v[2]


def measure(tag, square, target_z):
    rgb, _payload = t50.capture()
    rgb = np.asarray(rgb)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    dets = fiducials.detect_markers(rgb)
    ids = sorted(int(d.marker_id) for d in dets)
    solved, _ = (t50.BOARD.solve(bgr) if len(ids) >= 2 else (None, None))
    det = _overlay.detect_bloom_spots(rgb)
    centers = det["centers_px"]          # order sorted by y
    midpoint_px = [round((centers[0][0] + centers[1][0]) / 2.0, 2),
                   round((centers[0][1] + centers[1][1]) / 2.0, 2)]
    H = homography(dets)
    bsphere = None
    bmid_H = None
    if H is not None:
        b0 = px_to_board(H, centers[0])
        b1 = px_to_board(H, centers[1])
        bsphere = [[round(float(v), 3) for v in b0],
                   [round(float(v), 3) for v in b1]]
        bmid_H = [round(float((b0[0] + b1[0]) / 2.0), 3),
                  round(float((b0[1] + b1[1]) / 2.0), 3)]
    pnp = None
    if solved is not None:
        Rm = cv2.Rodrigues(np.asarray(solved["rvec"], float).reshape(3, 1))[0]
        tb = np.asarray(solved["tvec"], float).ravel()
        K = t50.BOARD.K
        Kinv = np.linalg.inv(K)
        board_pts = []
        P_pts = []
        for cx, cy in centers:
            r = Kinv @ np.array([cx, cy, 1.0])
            r /= np.linalg.norm(r)
            s = float(Rm[:, 2] @ tb) / float(Rm[:, 2] @ r)
            P = s * r
            b = Rm.T @ (P - tb) * 1000.0
            P_pts.append(P)
            board_pts.append(b)
        bmid_pnp = ((board_pts[0] + board_pts[1]) / 2.0)
        P_mid = Rm @ np.array([bmid_pnp[0] / 1000.0, bmid_pnp[1] / 1000.0, 0.0]) + tb
        pnp = {
            "rvec": [round(float(v), 6) for v in solved["rvec"]],
            "tvec": [round(float(v), 6) for v in solved["tvec"]],
            "rms_px": round(float(solved["rms_px"]), 3),
            "board_spots_mm": [[round(float(v), 3) for v in b] for b in board_pts],
            "board_midpoint_mm": [round(float(v), 3) for v in bmid_pnp],
            "P_mid_m": [round(float(v), 6) for v in P_mid],
        }
    ap = wait_frame()
    b, joints, pose = joint_state()
    entry = {
        "tag": tag, "square": square, "target_z_mm": target_z,
        "ts": time.strftime("%H:%M:%S"),
        "marker_ids": ids,
        "solve": None if solved is None else {
            "rms_px": round(float(solved["rms_px"]), 3),
            "ids": solved.get("ids"), "n_corners": solved.get("n_corners"),
        },
        "detection": det,
        "midpoint_px": midpoint_px,
        "board_spots_homography_mm": bsphere,
        "board_midpoint_homography_mm": bmid_H,
        "pnp": pnp,
        "aim_point": {k: ap.get(k) for k in (
            "aim_pixel", "aim_board_mm", "seed_source", "square", "frame_source",
            "frame_age_s", "frame_meas_age_s", "aim_ray", "ray_length_mm",
            "frame_degraded_mm", "frame_id")},
        "joints": {k: round(float(v), 3) for k, v in joints.items()},
        "pose": pose,
        "bridge": {"mode": b.get("mode"), "armed": b.get("armed"),
                   "fault": b.get("fault"), "error": b.get("error")},
    }
    FRAMES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FRAMES / f"{tag}.png"), bgr)
    return entry


def append(entry):
    if OUT.exists():
        data = json.loads(OUT.read_text())
    else:
        data = {"schema": "task61-aim-calib/1",
                "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "entries": []}
    data["entries"] = [e for e in data.get("entries", [])
                      if e.get("tag") != entry["tag"]] + [entry]
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    p = entry.get("pnp") or {}
    print(f"[{entry['tag']}] ids={entry['marker_ids']} "
          f"centers={entry['detection']['centers_px']} "
          f"mid_px={entry['midpoint_px']} "
          f"board_H={entry.get('board_midpoint_homography_mm')} "
          f"board_pnp={p.get('board_midpoint_mm')} "
          f"rms={p.get('rms_px')}", flush=True)


def move_leg(body, label, *, min_z=20.0, min_path_z=18.0):
    b0, j0, _ = joint_state()
    jaw0 = float(j0.get("gripper", 0.0))
    if b0.get("mode") != "REMOTE" or not b0.get("armed") or b0.get("fault"):
        raise RuntimeError(f"bridge not ready: {b0.get('mode')} "
                           f"armed={b0.get('armed')} fault={b0.get('fault')}")
    entry = t50.move_leg(body, label, min_z=min_z, expect_gripper=None,
                         settle_after=True, min_path_z=min_path_z)
    _, j1, _ = joint_state()
    jaw1 = float(j1.get("gripper", 0.0))
    entry["jaw_before_deg"] = round(jaw0, 3)
    entry["jaw_after_deg"] = round(jaw1, 3)
    if abs(jaw1 - jaw0) > 1.0:
        raise RuntimeError(f"JAW MOVED on {label}: {jaw0:.2f}->{jaw1:.2f}")
    return entry


def main():
    global OUT, FRAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--frames", type=Path, default=FRAMES)
    ap.add_argument("--no-move", action="store_true")
    ap.add_argument("--center", nargs=2, type=float, default=list(D5),
                    metavar=("X_MM", "Y_MM"))
    ap.add_argument("--heights", default=",".join(f"{h:g}" for h in HEIGHTS))
    ap.add_argument("--tag-prefix", default="d5")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    OUT, FRAMES = args.out, args.frames
    heights = [float(v) for v in args.heights.split(",") if v.strip()]
    prefix = args.tag_prefix
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_move and OUT.exists() and not args.append:
        OUT.unlink()
    b, j, _ = joint_state()
    print("[start] bridge", b.get("mode"), "armed", b.get("armed"),
          "fault", b.get("fault"), "jaw", j.get("gripper"), flush=True)
    if b.get("mode") != "REMOTE" or not b.get("armed") or b.get("fault"):
        print("[abort] bridge not ready")
        return 1
    if args.no_move:
        append(measure("home_check", "home", float(joint_state()[2]["tip_mm"][2])))
        return 0

    jaw_start = float(j.get("gripper", 0.0))
    proc = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "tools/home_arm.py"),
         "--reason", "task61 dual-laser aim calibration"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print((proc.stdout + proc.stderr).strip()[-800:], flush=True)
    if proc.returncode != 0:
        print("[abort] home failed")
        return 1
    append(measure("home", "home", float(joint_state()[2]["tip_mm"][2])))

    legs = []

    def do_move(body, label, **kw):
        body = dict(body)
        try:
            leg = move_leg(body, label, **kw)
            legs.append(leg)
            print("  [leg ok]", label, "tip", leg.get("tip_mm"), "jaw",
                  leg.get("jaw_before_deg"), "->", leg.get("jaw_after_deg"),
                  flush=True)
            return True
        except (Exception, SystemExit) as exc:
            msg = str(exc)[:400]
            print("  [leg REFUSED]", label, msg, flush=True)
            legs.append({"label": label, "refused": msg})
            return False

    def rel_dz(target_z, label, *, floor=20.0, min_path=None):
        _, _, pp = joint_state()
        z0 = float(pp["tip_mm"][2])
        dz = round(float(target_z) - z0, 2)
        return do_move({"mode": "rel", "dx_mm": 0.0, "dy_mm": 0.0,
                        "dz_mm": dz, "tolerance_mm": 1.5,
                        "max_dz_frac": 1.8, "min_tip_z_mm": float(floor)},
                       label, min_z=floor,
                       min_path_z=(floor - 2.0 if min_path is None else min_path))

    def save_legs():
        if OUT.exists():
            data = json.loads(OUT.read_text())
        else:
            data = {"schema": "task61-aim-calib/1", "entries": []}
        data["legs"] = legs
        OUT.write_text(json.dumps(data, indent=2) + "\n")

    try:
        x, y = args.center
        ok = do_move({"mode": "xyz", "x_mm": x, "y_mm": y,
                      "z_mm": heights[0], "tolerance_mm": 4.0,
                      "min_tip_z_mm": 35.0}, f"{prefix} z{heights[0]:g}",
                     min_z=35.0, min_path_z=30.0)
        if ok:
            append(measure(f"{prefix}_z{heights[0]:g}".replace(".", "p"),
                            prefix, heights[0]))
            for z in heights[1:]:
                minz = 20.0 if z <= GRASP_Z + 0.5 else 22.0
                ok = rel_dz(z, f"{prefix} rel z{z:g}", floor=minz)
                if ok:
                    append(measure(f"{prefix}_z{z:g}".replace(".", "p"),
                                    prefix, z))
                save_legs()
                if not ok:
                    break
        rel_dz(60.0, f"{prefix} rel up z60", floor=20.0)
        save_legs()
    except Exception:
        print("[EXCEPTION]", traceback.format_exc(), flush=True)
        save_legs()
    finally:
        try:
            proc = subprocess.run(
                [str(ROOT / ".venv/bin/python"), str(ROOT / "tools/home_arm.py"),
                 "--reason", "task61 calibration sweep end"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=180)
            print("home:", (proc.stdout + proc.stderr).strip()[-600:], flush=True)
        except Exception as exc:
            print("home failed", exc, flush=True)
        try:
            _, jend, _ = joint_state()
            print("jaw end", jend.get("gripper"), "start", jaw_start, flush=True)
        except Exception as exc:
            print("state failed", exc, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
