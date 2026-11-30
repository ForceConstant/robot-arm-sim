#!/usr/bin/env python3
"""Task 26 option D -- validate the edge-lattice height estimator on the REAL rig.

Measurement only: nothing consumes the number.  No deploy, no restart, no
change to live/app.py, no gripper, no push.  Run on the BC-250.

Per pose: dry-run the leg (print it), gate on the wrist-roll branch, then move,
capture 5 frames and measure each with:
  * the Stage-4 edge lattice (tools/stage4_grid_metrology_common.measure_grid),
  * the Stage-5 validated-pitch variant (tools/stage5_metrology.measure_grid5)
    as a cross-check,
  * the marker/ChArUco PnP solve (chess_sim.board_target.Board.solve).

Both estimators return the camera's perpendicular height above the board plane.
That is the same quantity, from independent geometry (lattice: lens + 28 mm
squares; marker: known marker corners), so their difference is a consistency
check, NOT an absolute-truth check.  Tip height is obtained by subtracting the
FK camera-above-tip vertical offset (same offset cancels in the difference).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(ROOT / "tools"))

from bridge_client import HttpFrames, BridgeError          # noqa: E402
import stage4_grid_metrology_common as G                    # noqa: E402
from stage5_metrology import measure_grid5                  # noqa: E402
from chess_sim.board_target import Board                    # noqa: E402
from chess_sim import fiducials                             # noqa: E402
from kinematics import ArmKinematics, frame_at, square_xy    # noqa: E402
from tip_frame import TIP_IN_CHAIN                          # noqa: E402

LIVE = "http://127.0.0.1:8080"
BRIDGE = "http://192.168.1.167:8100"
TOKEN_FILE = ROOT / "live/bridge_token.txt"
CAL_FILE = ROOT / ".private/phase11d/calibration.json"
BOARD_FILE = ROOT / "live/board.json"
REPORT_DIR = ROOT / "reports"
JSON_OUT = REPORT_DIR / "task26_real_lattice_20261130.json"
FRAME_DIR = REPORT_DIR / "task26_real_lattice_frames"

ROLL_REF = 0.09
ROLL_TOL_DEG = 3.0
ROLL_FLIP_DEG = 45.0  # a wrist-branch flip is +-90/180; home itself sets roll ~22.4
HEIGHTS = [120, 90, 60, 35, 15]
# safe per-square top height for transits (highest reachable in the dry-run map)
MAXH = {"e4": 120, "d4": 120, "a1": 90, "h1": 90, "h8": 60, "a8": 90}
SQ_ORDER = ["e4", "d4", "a1", "h1", "h8", "a8"]


def token() -> str:
    return TOKEN_FILE.read_text().strip()


def post(path: str, body: dict, timeout: float = 45.0):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        LIVE + path, data=data,
        headers={"Content-Type": "application/json", "X-Bridge-Token": token()})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        return {"_http": exc.code, "_body": exc.read().decode(errors="replace")}
    except urllib.error.URLError as exc:
        return {"_http": -1, "_body": f"unreachable: {exc}"}


def get_state() -> dict:
    req = urllib.request.Request(LIVE + "/state",
                                 headers={"X-Bridge-Token": token()})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


# ---------------------------------------------------------------- overlay draw
def _line_endpoints(line, w, h):
    a, b, c = line
    if abs(b) >= abs(a):
        pts = []
        for x in (0, w - 1):
            y = -(a * x + c) / b
            pts.append((x, y))
        return pts
    pts = []
    for y in (0, h - 1):
        x = -(b * y + c) / a
        pts.append((x, y))
    return pts


def draw_overlay(rgb_un: np.ndarray, res: dict, caption) -> np.ndarray:
    img = cv2.cvtColor(np.asarray(rgb_un, np.uint8), cv2.COLOR_RGB2BGR).copy()
    dbg = res.get("_debug")
    if dbg:
        for _i, cl, _r in dbg["lines_A"]:
            for x, y in _line_endpoints(cl.line, img.shape[1], img.shape[0]):
                pass
            e = _line_endpoints(cl.line, img.shape[1], img.shape[0])
            cv2.line(img, (int(round(e[0][0])), int(round(e[0][1]))),
                     (int(round(e[1][0])), int(round(e[1][1]))), (0, 255, 255), 1, cv2.LINE_AA)
        for _i, cl, _r in dbg["lines_B"]:
            e = _line_endpoints(cl.line, img.shape[1], img.shape[0])
            cv2.line(img, (int(round(e[0][0])), int(round(e[0][1]))),
                     (int(round(e[1][0])), int(round(e[1][1]))), (0, 255, 255), 1, cv2.LINE_AA)
        for _ia, cla, _ in dbg["lines_A"]:
            for _ib, clb, _ in dbg["lines_B"]:
                p = G._intersect(cla.line, clb.line)
                if p is None:
                    continue
                x, y = int(round(p[0])), int(round(p[1]))
                if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                    cv2.drawMarker(img, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
    pad = 6
    lines = caption if isinstance(caption, (list, tuple)) else [caption]
    strip = np.zeros((max(int(15 * len(lines) + 2 * pad), 1), img.shape[1], 3), np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(strip, line, (pad, pad + 12 + i * 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, (255, 255, 255), 1, cv2.LINE_AA)
    out = np.vstack([strip, img])
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- measurement
class Meter:
    def __init__(self):
        self.cal = json.loads(CAL_FILE.read_text())
        self.board = Board(self.cal)
        self.K = G.camera_matrix(self.cal["intrinsics"])
        self.dist = np.asarray(self.cal["distortion"], float)
        spec = json.loads(BOARD_FILE.read_text())
        self.board_spec = {k: float(v) for k, v in spec.items()
                           if k in ("x_mm", "y_mm", "z_mm", "yaw_deg")}
        self.kin = ArmKinematics(self.board, board=frame_at(
            self.board_spec["x_mm"], self.board_spec["y_mm"],
            self.board_spec["z_mm"], self.board_spec["yaw_deg"]))

    def offset_mm(self, joints):
        T = self.kin.fk(joints)
        cam_b = self.kin.to_board((T @ np.asarray(self.cal["camera_in_tool"]))[:3, 3])
        tip_b = self.kin.to_board((T @ TIP_IN_CHAIN)[:3, 3])
        return float((cam_b[2] - tip_b[2]) * 1000.0), float(tip_b[2] * 1000.0)

    def frame(self, rgb, joints):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mean = float(gray.mean())
        gray_un = G.undistort_image(gray, self.K, self.dist)
        r = G.measure_grid(gray_un, self.K)
        r5 = measure_grid5(gray_un, self.K)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        sol, detections = self.board.solve(self.board.rectify(bgr))
        ids = [int(d.marker_id) for d in detections]
        off, tip_z = self.offset_mm(joints)
        h_cam_lat = r["plane_distance_mm"] if r.get("ok") else None
        h_cam_mark = float(sol["camera_in_board_mm"][2]) if sol else None
        rec = {
            "mean_gray": round(mean, 2),
            "lattice_ok": bool(r.get("ok")),
            "lattice_reason": r.get("reason"),
            "lattice_cam_mm": None if h_cam_lat is None else round(float(h_cam_lat), 3),
            "lattice_tip_mm": None if h_cam_lat is None else round(float(h_cam_lat - off), 3),
            "lattice_pitch_px": r.get("pitch_px"),
            "lattice_rms_px": (r.get("homography") or {}).get("rms_px"),
            "lattice_nseg": r.get("n_segments"),
            "lattice_pitch_policy": r5.get("pitch_policy"),
            "stage5_ok": bool(r5.get("ok")),
            "stage5_reason": r5.get("reason"),
            "stage5_cam_mm": None if not r5.get("ok") else round(float(r5["plane_distance_mm"]), 3),
            "stage5_pitch_px": r5.get("pitch_px"),
            "stage5_fallback_used": r5.get("fallback_used"),
            "lattice_famA": r.get("n_family_A"),
            "lattice_famB": r.get("n_family_B"),
            "lattice_vp_rejected": r.get("n_vp_rejected"),
            "lattice_nlinesA": (r.get("lattice_A") or {}).get("n_lines"),
            "lattice_nlinesB": (r.get("lattice_B") or {}).get("n_lines"),
            "lattice_gapsA": (r.get("lattice_A") or {}).get("n_gaps"),
            "lattice_gapsB": (r.get("lattice_B") or {}).get("n_gaps"),
            "vp_status": (r.get("vp") or {}).get("status"),
            "marker_ok": sol is not None,
            "marker_cam_mm": None if h_cam_mark is None else round(h_cam_mark, 3),
            "marker_tip_mm": None if h_cam_mark is None else round(float(h_cam_mark - off), 3),
            "marker_rms_px": None if sol is None else round(float(sol["rms_px"]), 3),
            "marker_ids": ids,
            "marker_count": len(ids),
            "charuco_corners": 4 * len(ids),
            "fk_cam_minus_tip_mm": round(off, 3),
            "fk_tip_z_mm": round(tip_z, 2),
        }
        if h_cam_lat is not None and h_cam_mark is not None:
            rec["cam_delta_lat_minus_mark_mm"] = round(h_cam_lat - h_cam_mark, 3)
        return rec, r, gray_un


# ---------------------------------------------------------------- motion
def dry_run(x, y, z):
    return post("/move", {"mode": "xyz", "x_mm": x, "y_mm": y, "z_mm": z,
                          "dry_run": True})


def execute_move(x, y, z):
    return post("/move", {"mode": "xyz", "x_mm": x, "y_mm": y, "z_mm": z})


def go_home():
    return post("/home", {"execute": True})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-after", type=int, default=None,
                    help="execute at most N actions (smoke test); checkpoint honoured")
    ap.add_argument("--no-motion", action="store_true", help="dry-run only, no motion")
    ap.add_argument("--measure-only", action="store_true",
                    help="skip motion, measure current pose 5x (health/smoke)")
    args = ap.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    meter = Meter()
    frames = HttpFrames(BRIDGE, token_file=str(TOKEN_FILE))
    print(f"board_in_use mm: {meter.board_spec}")

    # ---- camera health gate (gate 5) -----------------------------------
    health = []
    for _ in range(3):
        fr = frames.capture()
        rgb = np.asarray(fr.image)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        det = fiducials.detect_markers(rgb)
        health.append({"mean_gray": round(float(g.mean()), 2),
                       "markers": sorted(int(d.marker_id) for d in det)})
        time.sleep(0.1)
    means = [h["mean_gray"] for h in health]
    print(f"CAMERA HEALTH: means={means} markers={health[-1]['markers']}")
    result = {"script": "tools/task26_real_lattice_probe.py",
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "board_in_use_mm": meter.board_spec,
              "camera_health_start": health,
              "roll_ref": ROLL_REF, "roll_tol_deg": ROLL_TOL_DEG,
              "fh_cam_minus_tip_note": "FK vertical offset camera-minus-tip, cancels in lattice-marker difference",
              "poses": {}, "unreachable": {}, "transits": [], "faults": [],
              "gate5_ok": min(means) >= 20.0}
    if not result["gate5_ok"]:
        print("STOP: camera dark (mean < 20). Not measuring noise.")
        JSON_OUT.write_text(json.dumps(result, indent=2))
        return 2

    if args.measure_only:
        recs = []
        for _ in range(5):
            fr = frames.capture()
            rgb = np.asarray(fr.image)
            rec, r, gu = meter.frame(rgb, fr.joints_deg)
            recs.append(rec)
            time.sleep(0.12)
        result["poses"]["current"] = {"commanded": None, "frames": recs}
        JSON_OUT.write_text(json.dumps(result, indent=2))
        print(json.dumps(recs, indent=2))
        return 0

    # ---- resume --------------------------------------------------------
    done = {}
    if JSON_OUT.exists():
        try:
            prev = json.loads(JSON_OUT.read_text())
            if prev.get("board_in_use_mm") == meter.board_spec:
                done = prev.get("poses", {})
                done.pop("current", None)
                result["unreachable"] = prev.get("unreachable", {})
                result["transits"] = prev.get("transits", [])
                print(f"resuming: {len(done)} poses already measured")
        except (OSError, ValueError):
            pass
    for k, v in done.items():
        result["poses"][k] = v

    # ---- build the ordered action list --------------------------------
    actions = []   # ("pose"|"lift", square, height)
    prev_sq = None
    for sq in SQ_ORDER:
        if prev_sq is not None:
            actions.append(("lift", prev_sq, MAXH[prev_sq]))
        for h in HEIGHTS:
            actions.append(("pose", sq, h))
        prev_sq = sq
    actions.append(("lift", SQ_ORDER[-1], MAXH[SQ_ORDER[-1]]))

    if not done:
        print("--- home (start) ---")
        if not args.no_motion:
            print("leg: HOME")
            hr = go_home()
            print("  ->", json.dumps(hr)[:200])

    executed = 0
    for kind, sq, h in actions:
        if args.stop_after is not None and executed >= args.stop_after:
            print(f"stop-after {args.stop_after} reached")
            break
        x, y = square_xy(sq)
        key = f"{sq}@{h}"
        if kind == "pose" and key in result["poses"]:
            continue
        # dry run the leg first and print it
        dr = dry_run(x, y, h)
        if not dr.get("dry_run"):
            detail = dr.get("_body") or json.dumps(dr)
            if kind == "pose":
                result["unreachable"][key] = {"detail": detail}
                print(f"[UNREACHABLE] {key}: {detail[:120]}")
            else:
                print(f"[LIFT-FAIL] {key}: {detail[:120]}")
            continue
        st0 = get_state()
        cur_roll = float(st0.get("bridge", {}).get("joints", {}).get("wrist_roll", 0.0))
        target = dr["target_joints"]
        roll = float(target["wrist_roll"])
        branch_ok = abs(roll - cur_roll) <= ROLL_FLIP_DEG
        leg_line = (f"leg {kind} {key}: target roll={roll:.2f} (now {cur_roll:.2f}) "
                    f"flex={target['wrist_flex']:.1f} maxdelta={dr['max_joint_delta_deg']} "
                    f"branch_ok={branch_ok}")
        print(leg_line)
        if not branch_ok:
            # no +-90/180 wrist-branch flip relative to the current pose
            if kind == "pose":
                result["unreachable"][key] = {
                    "detail": f"roll branch flip: target {roll:.2f} vs now {cur_roll:.2f} (>45 deg)"}
            print(f"[SKIP roll-branch] {kind} {key}: roll {roll:.2f} vs now {cur_roll:.2f}")
            continue
        if args.no_motion:
            continue
        mv = execute_move(x, y, h)
        if mv.get("_http") or mv.get("error"):
            msg = mv.get("_body") or str(mv)
            result["faults"].append({"action": key, "kind": kind, "detail": msg[:400]})
            print(f"[FAULT] {key}: {msg[:200]} -- STOP")
            break
        executed += 1
        state = get_state()
        br = state.get("bridge", {})
        roll_now = float(br.get("joints", {}).get("wrist_roll", 999))
        if br.get("fault") or not br.get("armed") or abs(roll_now - roll) > 8.0 or abs(roll_now - cur_roll) > ROLL_FLIP_DEG:
            result["faults"].append({"action": key, "kind": kind,
                                     "detail": f"post-move state fault={br.get('fault')} "
                                               f"armed={br.get('armed')} roll={roll_now}"})
            print(f"[FAULT] {key}: post-move state bad (roll {roll_now}) -- STOP")
            break
        pose = mv.get("pose", {})
        if kind == "lift":
            result["transits"].append({"key": key, "pose_tip_mm": pose.get("tip_mm"),
                                       "roll": roll_now})
            print(f"  transit done tip={pose.get('tip_mm')} roll={roll_now}")
            continue
        # ---- capture 5 frames and measure ------------------------------
        time.sleep(0.3)
        recs, overlays = [], []
        for fi in range(5):
            fr = frames.capture()
            rgb = np.asarray(fr.image)
            rec, r, gu = meter.frame(rgb, fr.joints_deg)
            recs.append(rec)
            if fi == 0:
                cv2.imwrite(str(FRAME_DIR / f"raw_{key.replace('@','_')}.png"),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cap = [f"{key} commanded tip z {h} mm",
                       f"lattice cam {rec['lattice_cam_mm']} tip {rec['lattice_tip_mm']} mm",
                       f"marker{'' if rec['marker_ok'] else '(no)'} cam {rec['marker_cam_mm']} "
                       f"ids {len(rec['marker_ids'])} rms {rec['marker_rms_px']} | "
                       f"pitch {rec['lattice_pitch_px']} rms {rec['lattice_rms_px']}"]
                overlays.append(draw_overlay(gu, r, cap))
            time.sleep(0.12)
        result["poses"][key] = {
            "square": sq, "commanded_tip_z_mm": h,
            "square_xy_mm": [x, y],
            "pose_tip_mm": pose.get("tip_mm"),
            "pose_joints": pose.get("joints_deg"),
            "roll": roll_now,
            "achieved": pose.get("achieved"),
            "frames": recs,
        }
        # representative annotated frame
        if overlays:
            cv2.imwrite(str(FRAME_DIR / f"annot_{key.replace('@','_')}.png"),
                        cv2.cvtColor(overlays[0], cv2.COLOR_RGB2BGR))
        lat = [r_["lattice_tip_mm"] for r_ in recs if r_["lattice_tip_mm"] is not None]
        spread = None if len(lat) < 2 else round(max(lat) - min(lat), 3)
        s5 = [r_["stage5_cam_mm"] for r_ in recs if r_["stage5_cam_mm"] is not None]
        mk = [r_["marker_cam_mm"] for r_ in recs if r_["marker_cam_mm"] is not None]
        result["poses"][key]["lattice_tip_spread_mm"] = spread
        result["poses"][key]["stage5_cam_spread_mm"] = None if len(s5) < 2 else round(max(s5) - min(s5), 3)
        result["poses"][key]["marker_cam_spread_mm"] = None if len(mk) < 2 else round(max(mk) - min(mk), 3)
        print(f"  measured {len(recs)} frames; lattice ok {sum(r_['lattice_ok'] for r_ in recs)}/5 "
              f"spread {spread} tip {pose.get('tip_mm')} roll {roll_now}")
        JSON_OUT.write_text(json.dumps(result, indent=2))

    # ---- home again ----------------------------------------------------
    if not args.no_motion and not result["faults"]:
        print("--- home (end) ---")
        hr = go_home()
        print("  ->", json.dumps(hr)[:200])

    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    JSON_OUT.write_text(json.dumps(result, indent=2))
    print(f"wrote {JSON_OUT} ({len(result['poses'])} poses)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
