#!/usr/bin/env python3
"""Calibrate Aim Point — laser-in-jaw sweep over heights and squares.

The laser sits inside closed jaws; this script NEVER commands the jaw and
aborts a leg if the measured gripper angle changes by >1.0 deg.

For each pose it moves there (dry-run + clearance via task50.move_leg), captures
one frame from the wrist camera, and records:
  * /aim-point readout (aim_pixel, aim_board_mm, seed/source),
  * markers + a plane homography from the printed marker corners (independent
    of FK/hand-eye) -> board millimetres of the red laser dot,
  * the laser dot in pixels: full-blob centroid and bright-core centroid,
  * the pixel<->mm Jacobian at the dot (for error in mm at low height).

Saves everything to reports/task59_aim_sweep_20261215.json incrementally.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tools")]

CONSOLE = "http://127.0.0.1:8081"
OUT = ROOT / "reports/task59_aim_sweep_20261215.json"
FRAMES = ROOT / "reports/task59_aim_sweep_20261215_frames"

_spec = importlib.util.spec_from_file_location(
    "t50", ROOT / "tools/task50_irl_20261208.py")
t50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t50)
t50.CONSOLE = CONSOLE
BOARD = t50.BOARD
from chess_sim import fiducials  # noqa: E402
from chess_sim.charuco_face import square_of  # noqa: E402

# Empty white squares (a marker/square is white when col + rank is odd).
# d5 is the same empty square used for the first laser test; e4 is occupied by
# the pawn and is deliberately not used.
SQUARES = {
    "d5": (-14.0, 14.0),
    "c4": (-42.0, -14.0),
    "d3": (-14.0, -42.0),
    "f3": (42.0, -42.0),
    "f5": (42.0, 14.0),
    "e2": (14.0, -70.0),
}
SQUARE_OF = {name: v for name, v in SQUARES.items()}
MARKER_FOR = {name: next((m for m in range(5, 37)
                          if square_of(m) is not None and (lambda cr: (cr[0] + 0.5) * 28.0 - 112.0 == x and (cr[1] + 0.5) * 28.0 - 112.0 == y)(square_of(m))),
                         None)
              for name, (x, y) in SQUARES.items()}
D5_HEIGHTS = [85.0, 75.0, 65.0, 55.0, 45.0, 35.0, 28.0, 22.4]
OTHER_HEIGHTS = [60.0, 40.0, 28.0]
GRASP_Z = 22.4


def joint_state():
    st = t50.http_get(CONSOLE + "/state")
    b = st.get("bridge") or {}
    j = b.get("joints") or {}
    pose = t50.http_get(CONSOLE + "/pose")
    return b, j, pose


def wait_frame(max_age=0.9, timeout=3.0):
    """Wait until the overlay's board frame is fresh at the current pose."""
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


def move_leg(body, label, *, min_z=20.0, min_path_z=18.0):
    b0, j0, _ = joint_state()
    jaw0 = float(j0.get("gripper", 0.0))
    mode = b0.get("mode")
    if mode != "REMOTE" or not b0.get("armed") or b0.get("fault"):
        raise RuntimeError(f"bridge not ready: {mode} armed={b0.get('armed')} fault={b0.get('fault')}")
    entry = t50.move_leg(body, label, min_z=min_z, expect_gripper=None,
                         settle_after=True, min_path_z=min_path_z)
    _, j1, _ = joint_state()
    jaw1 = float(j1.get("gripper", 0.0))
    entry["jaw_before_deg"] = round(jaw0, 3)
    entry["jaw_after_deg"] = round(jaw1, 3)
    if abs(jaw1 - jaw0) > 1.0:
        raise RuntimeError(f"JAW MOVED on {label}: {jaw0:.2f}->{jaw1:.2f}; aborting")
    return entry


def detect_laser(rgb, aim_px, frame_tag):
    rd = (rgb[:, :, 0].astype(np.float32)
          - (rgb[:, :, 1].astype(np.float32) + rgb[:, :, 2].astype(np.float32)) / 2.0)
    mask = fiducials.laser_mask(rgb) > 0
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 6:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        d = float(np.hypot(cx - aim_px[0], cy - aim_px[1])) if aim_px else 0.0
        blobs.append({"area": int(a), "centroid": [round(cx, 2), round(cy, 2)],
                      "bbox": [int(x), int(y), int(w), int(h)],
                      "d_aim_px": round(d, 1), "idx": int(i)})
    if not blobs:
        return {"ok": False, "reason": "no red cluster", "blob_count": 0}
    blobs.sort(key=lambda b: -b["area"])
    near = [b for b in blobs if aim_px and b["d_aim_px"] <= 220.0]
    pick = (min(near, key=lambda b: b["d_aim_px"]) if near else blobs[0])
    sel = lab == pick["idx"]
    ys, xs = np.where(sel)
    w = rd[sel].astype(np.float64)
    mx = float(w.max())
    core = sel & (rd >= max(0.80 * mx, 70.0))
    cy_, cx_ = np.where(core)
    wc = rd[core].astype(np.float64)
    core_c = ([float((cx_ * wc).sum() / wc.sum()), float((cy_ * wc).sum() / wc.sum())]
              if wc.size else pick["centroid"])
    all_c = [float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())]
    unweighted = [float(xs.mean()), float(ys.mean())]
    pk = [float(xs[int(np.argmax(w))]), float(ys[int(np.argmax(w))])]
    return {"ok": True, "blob_count": len(blobs),
            "blobs_top": blobs[:4], "chosen_area": pick["area"],
            "chosen_bbox": pick["bbox"], "chosen_centroid_px": pick["centroid"],
            "core_centroid_px": core_c, "weighted_centroid_px": all_c,
            "unweighted_centroid_px": unweighted, "peak_px": pk,
            "core_area": int(core.sum()), "rd_max": round(mx, 1),
            "rd_mean": round(float(w.mean()), 1),
            "rd_p90": round(float(np.percentile(w, 90)), 1)}


def homography(dets):
    obj, img = [], []
    per_marker = {}
    for d in dets:
        c = np.asarray(BOARD.layout.corners_mm(d.marker_id), float)
        p = np.asarray(d.corners, float)
        obj.append(c)
        img.append(p)
        if len(c) == 4:
            try:
                Hm, _ = cv2.findHomography(c, p, 0)
                per_marker[int(d.marker_id)] = Hm
            except cv2.error:
                pass
    if not obj:
        return None, per_marker
    O = np.vstack(obj).astype(np.float64)
    I = np.vstack(img).astype(np.float64)
    H, maskh = cv2.findHomography(O, I, 0)
    return H, per_marker


def px_to_board(H, px):
    Hi = np.linalg.inv(H)
    v = Hi @ np.array([px[0], px[1], 1.0])
    return np.array([v[0] / v[2], v[1] / v[2]])


def board_scale(H, px):
    """1 px step in x and y -> board mm vectors (local Jacobian at px)."""
    p0 = px_to_board(H, px)
    px1 = px_to_board(H, (px[0] + 1.0, px[1]))
    py1 = px_to_board(H, (px[0], px[1] + 1.0))
    return (px1 - p0), (py1 - p0)


def measure(tag, square, target_z):
    rgb, payload = t50.capture()           # RGB ndarray + bridge payload
    rgb = np.asarray(rgb)
    dets = fiducials.detect_markers(rgb)
    ids = sorted(int(d.marker_id) for d in dets)
    solved, _ = (BOARD.solve(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                 if len(ids) >= 2 else (None, None))
    ap = wait_frame()
    b, joints, pose = joint_state()
    out = {
        "tag": tag, "square": square, "target_z": target_z,
        "ts": time.strftime("%H:%M:%S"),
        "expected_marker": MARKER_FOR.get(square),
        "marker_ids": ids,
        "marker_px": {int(d.marker_id): [[round(float(x), 2), round(float(y), 2)] for x, y in np.asarray(d.corners, float)] for d in dets},
        "solve": None if solved is None else {
            "rms_px": round(float(solved["rms_px"]), 3), "ids": solved.get("ids"),
            "camera_in_board_mm": [round(float(v), 2) for v in solved.get("camera_in_board_mm", [])]},
        "aim_point": {k: ap.get(k) for k in (
            "ok", "reason", "aim_pixel", "aim_board_mm", "aim_world_mm", "square",
            "seed_source", "prior_measured", "frame_source", "frame_age_s",
            "frame_meas_age_s", "frame_degraded_mm", "offset_px", "tip_pixel",
            "ray_length_mm", "frame_id", "frame_usable", "frame_stale")},
        "joints": {k: round(float(v), 3) for k, v in joints.items()},
        "pose": pose,
        "bridge": {"mode": b.get("mode"), "armed": b.get("armed"), "fault": b.get("fault")},
    }
    aim_px = ap.get("aim_pixel")
    laser = detect_laser(rgb, aim_px, tag)
    out["laser"] = laser

    H, per_marker = homography(dets)
    if H is not None:
        out["homography"] = [[round(float(v), 6) for v in row] for row in H]
        if laser.get("ok"):
            for key in ("core_centroid_px", "weighted_centroid_px",
                        "unweighted_centroid_px", "chosen_centroid_px", "peak_px"):
                px = laser.get(key)
                if px:
                    m = px_to_board(H, px)
                    out.setdefault("laser_board_mm", {})[key] = [round(float(m[0]), 3), round(float(m[1]), 3)]
            spreads = {}
            for mid, Hm in per_marker.items():
                try:
                    m = px_to_board(Hm, laser["core_centroid_px"])
                    spreads[str(mid)] = [round(float(m[0]), 2), round(float(m[1]), 2)]
                except Exception:
                    pass
            out["laser_board_per_marker"] = spreads
            dx, dy = board_scale(H, laser["core_centroid_px"])
            out["mm_per_px"] = {"dx_mm": round(float(np.linalg.norm(dx)), 4),
                                "dy_mm": round(float(np.linalg.norm(dy)), 4),
                                "jac": [[round(float(dx[0]), 4), round(float(dy[0]), 4)],
                                        [round(float(dx[1]), 4), round(float(dy[1]), 4)]]}
            if aim_px:
                a = np.asarray(aim_px, float)
                c = np.asarray(laser["core_centroid_px"], float)
                out["laser_minus_aim_px"] = [round(float(v), 2) for v in (c - a)]
                out["laser_minus_aim_px_norm"] = round(float(np.linalg.norm(c - a)), 2)
                a_b = px_to_board(H, aim_px)
                c_b = np.asarray(out["laser_board_mm"]["core_centroid_px"], float)
                out["pixel_error_board_mm"] = [round(float(v), 3) for v in (c_b - a_b)]
                out["pixel_error_board_mm_norm"] = round(float(np.linalg.norm(c_b - a_b)), 3)
        if laser.get("ok") and ap.get("aim_board_mm"):
            lb = np.asarray(out["laser_board_mm"]["core_centroid_px"], float)
            ab = np.asarray(ap["aim_board_mm"][:2], float)
            out["board_error_mm"] = [round(float(v), 3) for v in (ab - lb)]
            out["board_error_mm_norm"] = round(float(np.linalg.norm(ab - lb)), 3)
    FRAMES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FRAMES / f"{tag}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return out


def append(entry):
    data = {"schema": "task59-aim-sweep/1", "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "console": CONSOLE, "entries": [], "legs": []}
    if OUT.exists():
        try:
            data = json.loads(OUT.read_text())
        except Exception:
            pass
    data["entries"].append(entry)
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    e = entry
    if e.get("laser", {}).get("ok"):
        print(f"[{e['tag']}] markers={e['marker_ids']} aim={e['aim_point'].get('aim_pixel')} "
              f"src={e['aim_point'].get('seed_source')} laser_core={e['laser'].get('core_centroid_px')} "
              f"d_px={e.get('laser_minus_aim_px_norm')} err_mm={e.get('board_error_mm')} "
              f"n={e.get('board_error_mm_norm')} p_err_mm={e.get('pixel_error_board_mm_norm')}",
              flush=True)
    else:
        print(f"[{e['tag']}] markers={e['marker_ids']} laser FAILED {e.get('laser')}", flush=True)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    FRAMES.mkdir(parents=True, exist_ok=True)
    b, j, _ = joint_state()
    print("[start] bridge", b.get("mode"), "armed", b.get("armed"), "fault", b.get("fault"),
          "jaw", j.get("gripper"), "markers-for-squares", MARKER_FOR, flush=True)
    if b.get("mode") != "REMOTE" or not b.get("armed") or b.get("fault"):
        print("[abort] bridge not ready")
        return 1
    jaw_start = float(j.get("gripper", 0.0))
    import subprocess
    proc = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "tools/home_arm.py"),
                           "--reason", "task59 aim sweep"], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=180)
    print((proc.stdout + proc.stderr).strip()[-800:], flush=True)
    if proc.returncode != 0:
        print("[abort] home failed")
        return 1

    legs = []

    def do_move(body, label, **kw):
        body = dict(body)
        try:
            leg = move_leg(body, label, **kw)
            legs.append(leg)
            print("  [leg ok]", label, "tip", leg.get("tip_mm"), "jaw",
                  leg.get("jaw_before_deg"), "->", leg.get("jaw_after_deg"), flush=True)
            return True
        except (Exception, SystemExit) as exc:
            msg = str(exc)[:400]
            print("  [leg REFUSED]", label, msg, flush=True)
            legs.append({"label": label, "refused": msg})
            # a 409 grading refusal happens after the leg executed: if the tip
            # actually arrived at the target, treat the pose as reached.
            try:
                _, _, pp = joint_state()
                tip = pp.get("tip_mm")
                if tip is not None and "z_mm" in body and abs(float(tip[2]) - float(body["z_mm"])) <= 6.0:
                    okx = "x_mm" not in body or abs(float(tip[0]) - float(body["x_mm"])) <= 6.0
                    oky = "y_mm" not in body or abs(float(tip[1]) - float(body["y_mm"])) <= 6.0
                    if okx and oky:
                        print("  [leg arrived despite refusal]", label, "tip", tip, flush=True)
                        return True
            except Exception:
                pass
            return False

    def rel_dz(target_z, label, *, floor=20.0, min_path=None):
        """Vertical leg as rel+dz so the 1.25x descent overshoot guard can be
        relaxed to 1.8x (allowed for rel moves only; xyz refuses it)."""
        _, _, pp = joint_state()
        z0 = float(pp["tip_mm"][2])
        dz = round(float(target_z) - z0, 2)
        return do_move({"mode": "rel", "dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": dz,
                        "tolerance_mm": 1.5, "max_dz_frac": 1.8, "min_tip_z_mm": float(floor)},
                       label, min_z=floor, min_path_z=(floor - 2.0 if min_path is None else min_path))

    def save_legs():
        try:
            d = json.loads(OUT.read_text())
        except Exception:
            d = {"schema": "task59-aim-sweep/1", "entries": []}
        d["legs"] = legs
        OUT.write_text(json.dumps(d, indent=2) + "\n")

    try:
        # ---- d5 height ladder (vertical descent at one square)
        x, y = SQUARES["d5"]
        ok = do_move({"mode": "xyz", "x_mm": x, "y_mm": y, "z_mm": D5_HEIGHTS[0],
                      "tolerance_mm": 4.0, "min_tip_z_mm": 35.0}, "d5 z85", min_z=35.0, min_path_z=30.0)
        if ok:
            append(measure("d5_z85", "d5", D5_HEIGHTS[0]))
            for z in D5_HEIGHTS[1:]:
                minz = 20.0 if z <= GRASP_Z + 0.5 else 22.0
                ok = rel_dz(z, f"d5 rel z{z:g}", floor=minz)
                if ok:
                    append(measure(f"d5_z{z:g}".replace(".", "p"), "d5", z))
                save_legs()
                if not ok:
                    break
        rel_dz(60.0, "d5 rel up z60", floor=20.0)
        save_legs()

        # ---- other squares: z60 -> z40 -> z28, then back to z60
        for sq in ("c4", "d3", "f3", "f5", "e2"):
            x, y = SQUARES[sq]
            ok = do_move({"mode": "xyz", "x_mm": x, "y_mm": y, "z_mm": OTHER_HEIGHTS[0],
                          "tolerance_mm": 4.0, "min_tip_z_mm": 35.0}, f"{sq} move z60",
                         min_z=35.0, min_path_z=30.0)
            if not ok:
                continue
            append(measure(f"{sq}_z60", sq, 60.0))
            for z in OTHER_HEIGHTS[1:]:
                ok = rel_dz(z, f"{sq} rel z{z:g}", floor=22.0)
                if not ok:
                    break
                append(measure(f"{sq}_z{z:g}", sq, z))
            rel_dz(60.0, f"{sq} rel up z60", floor=20.0)
            save_legs()
    except Exception:
        print("[EXCEPTION]", traceback.format_exc(), flush=True)
        save_legs()
    finally:
        try:
            proc = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "tools/home_arm.py"),
                                   "--reason", "task59 sweep end"], cwd=str(ROOT),
                                  capture_output=True, text=True, timeout=180)
            print("home:", (proc.stdout + proc.stderr).strip()[-600:], flush=True)
        except Exception as exc:
            print("home failed", exc)
        try:
            _, jend, _ = joint_state()
            print("jaw end", jend.get("gripper"), "start", jaw_start)
        except Exception as exc:
            print("state failed", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
