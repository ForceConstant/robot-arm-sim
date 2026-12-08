#!/usr/bin/env python3
"""Task 50 IRL finish — marker budget, edge truth, rig Jacobian, closed loop.

Runs against the live console (127.0.0.1:8080) and the Pi bridge
(192.168.1.167:8100) on the BC-250.  Every motion leg is dry-run first, checked
in joint space by tools/phase2_path_clearance.py, printed, and only then sent.
The gripper is never commanded; any gripper change aborts.

Phases (persisted in reports/task50_irl_20261208.state.json):
    heights   descend over e4 at 120 / 80 / 60 / 40 mm tip, capture at each
    truth     10-frame edge-vs-marker burst at the current pose
    jacobian  +4 mm board x and y probes, centre displacement -> px/mm
    loop      closed loop from a 3 mm start, up to 8 corrections at 40 mm
    low       30 / 20 mm standoffs (empty square only)
    home      return to the stored home pose
    preflight report only, no motion
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))

from chess_sim import fiducials                       # noqa: E402
from chess_sim.board_target import Board             # noqa: E402
from chess_sim.board_authority import BoardPose      # noqa: E402
from chess_sim.projection import FLIP                # noqa: E402
import kinematics as kin                             # noqa: E402
import edge_locate as el                             # noqa: E402

CONSOLE = "http://127.0.0.1:8080"
BRIDGE = "http://192.168.1.167:8100"
TOKEN = (ROOT / "live/bridge_token.txt").read_text().strip()
REPORT_DIR = ROOT / "reports"
FRAMES = REPORT_DIR / "task50_irl_20261208_frames"
STATE_PATH = REPORT_DIR / "task50_irl_20261208.state.json"
JSON_PATH = REPORT_DIR / "task50_irl_20261208.json"

TARGET = "e4"
TARGET_XY = (14.0, -14.0)          # e4 centre in board mm (28 mm pitch, a1 at -98)
SQUARE_COL, SQUARE_RANK = 4, 3     # e4
JOINTS = kin.JOINTS
GRIPPER_START = None


# --------------------------------------------------------------------- http
def http_get(url: str, timeout: float = 15.0):
    return json.load(urllib.request.urlopen(url, timeout=timeout))


def http_post(url: str, body: dict, timeout: float = 150.0):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-bridge-token": TOKEN})
    try:
        return json.load(urllib.request.urlopen(request, timeout=timeout))
    except urllib.error.HTTPError as exc:
        return {"http_error": exc.code, "detail": exc.read().decode()[:800]}


def capture():
    request = urllib.request.Request(
        BRIDGE + "/capture", headers={"x-bridge-token": TOKEN})
    payload = json.load(urllib.request.urlopen(request, timeout=20))
    raw = base64.b64decode(payload["jpeg_b64"])
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), payload


# ------------------------------------------------------------------- context
class Cal:
    pass


def load_context():
    cfg = json.loads((ROOT / "live/live_config.json").read_text())
    cal = json.loads((ROOT / cfg["calibration"]).read_text())
    obj = Cal()
    obj.chain = cal["chain"]
    obj.camera_in_tool = cal["camera_in_tool"]
    obj.intrinsics = cal["intrinsics"]
    obj.distortion = cal["distortion"]
    obj.width = cal["width"]
    obj.height = cal["height"]
    board = Board({"intrinsics": list(cal["intrinsics"]),
                   "distortion": list(cal["distortion"]),
                   "chain": cal["chain"],
                   "camera_in_tool": cal["camera_in_tool"]})
    return cfg, cal, obj, board


CFG, CAL, CALOBJ, BOARD = load_context()


def kinematics(board_mm: dict, pan_deg=None):
    return kin.ArmKinematics(
        CALOBJ, {},
        board=kin.frame_at(board_mm["x_mm"], board_mm["y_mm"],
                           board_mm["z_mm"], board_mm["yaw_deg"]),
        pan_offset_deg=(float(CFG.get("pan_zero_offset_deg", 0.0))
                        if pan_deg is None else float(pan_deg)))


def live_board():
    return http_get(CONSOLE + "/board")


def solution_from(transform, camera_pose):
    T = np.linalg.inv(np.asarray(camera_pose, float)) @ np.asarray(transform, float)
    return {"rvec": cv2.Rodrigues(FLIP @ T[:3, :3])[0].ravel(),
            "tvec": FLIP @ T[:3, 3]}


def square_quad(grid, col, rank):
    pts = grid["points"]
    return np.array([pts[rank][col], pts[rank][col + 1],
                     pts[rank + 1][col + 1], pts[rank + 1][col]], float)


def state_joints(payload=None):
    joints = (payload or {}).get("joints")
    if joints is None:
        joints = http_get(CONSOLE + "/state")["bridge"]["joints"]
    return [float(joints[n]) for n in JOINTS]


def tip_now():
    return http_get(CONSOLE + "/keep-in")["tip_mm"]


def aim_now():
    return http_get(CONSOLE + "/aim-point")


# ------------------------------------------------------------------ measures
def measure(image, joints, board_mm, promos=None):
    """One frame: marker count, marker/marker-solve truth, edge fix vs prior, aim."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    dets = fiducials.detect_markers(image)
    ids = sorted(d.marker_id for d in dets)
    kj = kinematics(board_mm)
    cam = kj.camera_pose(joints)
    sol = solution_from(kj.board, cam)
    grid = BOARD.grid(sol)
    quad = square_quad(grid, SQUARE_COL, SQUARE_RANK)
    marker19 = [d for d in dets if d.marker_id == 19]
    truth_marker = None
    if marker19:
        truth_marker = [round(float(v), 2) for v in
                        np.asarray(marker19[0].corners, float).mean(axis=0)]
    truth = None
    solve = None
    solve_quad = None
    if len(ids) >= 2:
        solved, _ = BOARD.solve(image)
        if solved is not None:
            g2 = BOARD.grid(solved)
            for c in g2["centres"]:
                if c["name"] == TARGET:
                    truth = c["uv"]
                    break
            solve_quad = square_quad(g2, SQUARE_COL, SQUARE_RANK)
            solve = {"rms_px": round(solved["rms_px"], 3),
                     "ids": solved["ids"],
                     "camera_in_board_mm": [round(float(v), 2)
                                            for v in solved["camera_in_board_mm"]]}
    if truth_marker is not None:
        truth = truth_marker
    fix = el.locate_square_edges(gray, prior_corners=quad)
    prior_used = "get_board"
    if fix is None and marker19:
        corners = np.asarray(marker19[0].corners, float)
        centre = corners.mean(axis=0)
        fix = el.locate_square_edges(
            gray, prior_corners=centre + (corners - centre) * 1.4)
        prior_used = "marker19"
    if fix is None and solve_quad is not None:
        fix = el.locate_square_edges(gray, prior_corners=solve_quad)
        prior_used = "marker_solve"
    if fix is None:
        # The detector's perpendicular window is a fixed +-34 px and returns
        # None when an edge sits within that distance of the frame border.
        # Pad the image and shift the prior; report the shift, do not change
        # live/edge_locate.py.
        pad = 60
        padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad,
                                    cv2.BORDER_REPLICATE)
        candidates = []
        if marker19:
            corners = np.asarray(marker19[0].corners, float)
            centre19 = corners.mean(axis=0)
            candidates.append((centre19 + (corners - centre19) * 1.4,
                               "padded:marker19"))
        if solve_quad is not None:
            candidates.append((solve_quad, "padded:marker_solve"))
        candidates.append((quad, "padded:get_board"))
        for prior_c, label in candidates:
            f = el.locate_square_edges(padded, prior_corners=prior_c + pad)
            if f is not None:
                f.centre_px = np.asarray(f.centre_px, float) - pad
                f.corners_px = np.asarray(f.corners_px, float) - pad
                fix = f
                prior_used = label
                break
    out = {"markers": len(ids), "ids": ids,
           "prior_centre": [round(float(v), 2) for v in quad.mean(axis=0)],
           "marker_truth": truth, "marker_solve": solve,
           "prior_used": prior_used,
           "fix": None}
    if fix is not None:
        out["fix"] = {"centre": [round(float(v), 2) for v in fix.centre_px],
                      "mm_per_px": round(float(fix.mm_per_px), 5),
                      "confidence": round(float(fix.confidence), 3),
                      "corners": [[round(float(x), 2), round(float(y), 2)]
                                  for x, y in fix.corners_px]}
    return out


def save_frame(image, name):
    FRAMES.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if ok:
        (FRAMES / f"{name}.png").write_bytes(buf.tobytes())


# -------------------------------------------------------------------- motion
def clearance(start, target):
    args = ["--start=" + ",".join(f"{v:.3f}" for v in start),
            "--target=" + ",".join(f"{v:.3f}" for v in target)]
    proc = subprocess.run(
        [str(ROOT / ".venv/bin/python"),
         str(ROOT / "tools/phase2_path_clearance.py"), *args],
        cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def move_leg(body: dict, label: str, *, min_z: float | None = 40.0,
             expect_gripper: float | None = None):
    print(f"\n[leg] {label}: {json.dumps(body)}")
    body = dict(body)
    body["dry_run"] = True
    dry = http_post(CONSOLE + "/move", body)
    if "http_error" in dry:
        raise SystemExit(f"[refused] {label}: {dry}")
    target = [float(dry["target_joints"][n]) for n in JOINTS]
    start = state_joints()
    if min_z is not None and ("z_mm" in body) and float(body["z_mm"]) < min_z:
        raise SystemExit(f"[refused] {label}: z {body['z_mm']} below {min_z}")
    ok, text = clearance(start, target)
    print("  clearance:", text.splitlines()[-1] if text else "(none)")
    if ok != 0:
        raise SystemExit(f"[refused] {label}: clearance exit {ok}\n{text}")
    body.pop("dry_run")
    result = http_post(CONSOLE + "/move", body)
    if "http_error" in result:
        raise SystemExit(f"[refused] {label}: {result}")
    pose = http_get(CONSOLE + "/pose")
    joints_after = [float(pose["joints_deg"][n]) for n in JOINTS]
    gripper = joints_after[5]
    if expect_gripper is not None and abs(gripper - expect_gripper) > 0.05:
        raise SystemExit(f"[abort] gripper moved {expect_gripper} -> {gripper}")
    print(f"  done: tip {pose['tip_mm']} camera_h {pose['camera_height_mm']} "
          f"gripper {gripper:.2f}")
    return {"label": label, "body": {k: v for k, v in body.items()},
            "target_joints": dict(zip(JOINTS, [round(v, 2) for v in target])),
            "measured_joints": dict(zip(JOINTS, [round(v, 2) for v in joints_after])),
            "tip_mm": pose["tip_mm"], "camera_height_mm": pose["camera_height_mm"],
            "gripper_deg": round(gripper, 2), "clearance": text.splitlines()[-1]}


def phase_goto(state, z=80.0):
    leg = move_leg({"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                    "z_mm": z, "tolerance_mm": 4.0}, f"goto z{z:.0f}",
                   expect_gripper=GRIPPER_START)
    state["legs"].append(leg)
    image, payload = capture()
    m = measure(image, state_joints(payload), live_board())
    m["tip_mm"] = leg["tip_mm"]
    m["camera_height_mm"] = leg["camera_height_mm"]
    m["commanded_z"] = z
    save_frame(image, f"goto_{int(z):03d}")
    state.setdefault("goto", []).append(m)
    print(f"  markers {m['markers']}: {m['ids']} | prior_used {m['prior_used']} "
          f"| truth {m['marker_truth']} | fix {None if m['fix'] is None else m['fix']['centre']}")
    return state


# -------------------------------------------------------------------- phases
def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "legs": []}


def save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n")


def phase_preflight(state):
    board_mm = live_board()
    aim = aim_now()
    image, payload = capture()
    joints = state_joints(payload)
    m = measure(image, joints, board_mm)
    save_frame(image, "preflight_home")
    state["preflight"] = {
        "board_get": board_mm,
        "aim": {k: aim.get(k) for k in ("aim_pixel", "aim_board_mm",
                                        "frame_source", "square", "ok")},
        "tip_mm": tip_now(),
        "measure": m,
        "bridge": http_get("http://192.168.1.167:8100/state"),
    }
    print(json.dumps(state["preflight"], indent=1)[:3000])
    return state


def phase_heights(state):
    board_mm = live_board()
    rows = []
    for z in (120.0, 80.0, 60.0, 40.0):
        body = {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                "z_mm": z, "tolerance_mm": 4.0}
        try:
            leg = move_leg(body, f"descend z{z:.0f}", expect_gripper=GRIPPER_START)
        except SystemExit as exc:
            text = str(exc)
            if "no reachable pose" in text:
                print(f"  [skip] z{z:.0f} unreachable: {text}")
                rows.append({"commanded_z": z, "unreachable": text})
                save_state(state)
                continue
            raise
        state["legs"].append(leg)
        save_state(state)
        image, payload = capture()
        joints = state_joints(payload)
        m = measure(image, joints, live_board())
        m["tip_mm"] = leg["tip_mm"]
        m["camera_height_mm"] = leg["camera_height_mm"]
        m["commanded_z"] = z
        rows.append(m)
        save_frame(image, f"height_{int(z):03d}")
        save_state(state)
        print(f"  markers {m['markers']}: {m['ids']} | truth {m['marker_truth']} "
              f"| fix {None if m['fix'] is None else m['fix']['centre']}")
    state["heights"] = rows
    return state


def phase_truth(state, frames=10):
    board_mm = live_board()
    rows = []
    for i in range(frames):
        image, payload = capture()
        joints = state_joints(payload)
        m = measure(image, joints, board_mm)
        m["index"] = i
        rows.append(m)
        if i == 0:
            save_frame(image, "truth_40")
        time.sleep(0.15)
    state["truth"] = rows
    return state


def phase_jacobian(state):
    board_mm = live_board()

    def centre_burst(n=3):
        vals = []
        for _ in range(n):
            image, payload = capture()
            m = measure(image, state_joints(payload), live_board())
            if m["fix"] is not None:
                vals.append(m["fix"]["centre"])
            time.sleep(0.12)
        return (np.median(np.array(vals), axis=0) if vals else None), len(vals)

    probes = []
    c0, n0 = centre_burst()
    if c0 is None:
        raise SystemExit("[abort] no lock at jacobian start")
    for axis, key in (("x", "dx_mm"), ("y", "dy_mm")):
        body = {"mode": "rel", key: 4.0, "tolerance_mm": 2.0, "tolerance_deg": 2.0}
        leg = move_leg(body, f"probe +4 {axis}", expect_gripper=GRIPPER_START)
        state["legs"].append(leg)
        save_state(state)
        c1, n1 = centre_burst()
        back = {"mode": "rel", key: -4.0, "tolerance_mm": 2.0, "tolerance_deg": 2.0}
        leg2 = move_leg(back, f"probe back -4 {axis}", expect_gripper=GRIPPER_START)
        state["legs"].append(leg2)
        save_state(state)
        probes.append({"axis": axis, "before": None if c0 is None else c0.tolist(),
                       "after": None if c1 is None else c1.tolist(),
                       "locks": [n0, n1]})
        if c1 is not None:
            c0 = centre_burst()[0] or c1
    cols = {}
    for p in probes:
        if p["before"] is None or p["after"] is None:
            continue
        cols[p["axis"]] = (np.array(p["after"]) - np.array(p["before"])) / 4.0
    J = None
    if "x" in cols and "y" in cols:
        J = np.column_stack([cols["x"], cols["y"]])
    # projection model J_point at this pose
    kj = kinematics(board_mm)
    cam = kj.camera_pose(state_joints())
    sol = solution_from(kj.board, cam)
    p0 = np.array([TARGET_XY[0], TARGET_XY[1], 0.0])
    Jp = np.zeros((2, 2))
    for j, d in enumerate((np.array([1.0, 0.0]), np.array([0.0, 1.0]))):
        up = BOARD.project(sol, (p0[0] + d[0], p0[1] + d[1]), 0.0)
        dn = BOARD.project(sol, (p0[0] - d[0], p0[1] - d[1]), 0.0)
        Jp[:2, j] = (up - dn) / 2.0
    state["jacobian"] = {
        "probes": probes,
        "J_move_px_per_mm": None if J is None else J.tolist(),
        "J_point_model_px_per_mm": Jp.tolist(),
        "sign_agreement": None if J is None else bool(np.all(np.sign(J) == np.sign(-Jp))),
        "round2_x_column": [-1.22, -3.37],
        "sim_x_column_jpoint": [-1.06, 5.24],
    }
    print("J_move\n", J, "\nJ_point\n", Jp)
    return state


def phase_jacy(state, iterations=1):
    """Redo the y Jacobian column at a recentred 80 mm pose (e4 left the frame
    during the first y probe because the camera aims off-axis)."""
    leg = move_leg({"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                    "z_mm": 80.0, "tolerance_mm": 4.0}, "jacy recentre z80",
                   expect_gripper=GRIPPER_START)
    state["legs"].append(leg)
    save_state(state)

    def burst(n=5):
        vals = []
        for _ in range(n):
            image, payload = capture()
            m = measure(image, state_joints(payload), live_board())
            if m["fix"] is not None:
                vals.append(m["fix"]["centre"])
            time.sleep(0.12)
        return ((np.median(np.array(vals), axis=0), len(vals), m)
                if vals else (None, 0, m))

    c0, n0, _ = burst()
    if c0 is None:
        raise SystemExit("[abort] no lock at jacy start")
    leg = move_leg({"mode": "rel", "dy_mm": 4.0, "tolerance_mm": 2.0,
                    "tolerance_deg": 2.0}, "jacy probe +4 y",
                   expect_gripper=GRIPPER_START)
    state["legs"].append(leg)
    save_state(state)
    c1, n1, m1 = burst()
    leg = move_leg({"mode": "rel", "dy_mm": -4.0, "tolerance_mm": 2.0,
                    "tolerance_deg": 2.0}, "jacy probe back -4 y",
                   expect_gripper=GRIPPER_START)
    state["legs"].append(leg)
    save_state(state)
    jac = state.setdefault("jacobian", {})
    jac["y_probe_retry"] = {"before": None if c0 is None else c0.tolist(),
                            "after": None if c1 is None else c1.tolist(),
                            "locks": [n0, n1],
                            "fix_conf": None if m1["fix"] is None else m1["fix"]["confidence"]}
    if c0 is not None and c1 is not None:
        jy = (np.array(c1) - np.array(c0)) / 4.0
        jx = None
        for p in jac.get("probes", []):
            if p["axis"] == "x" and p["before"] and p["after"]:
                jx = (np.array(p["after"]) - np.array(p["before"])) / 4.0
        if jx is not None:
            J = np.column_stack([jx, jy])
            jac["J_move_px_per_mm"] = J.tolist()
            jac["J_from"] = "x@first probe, y@retry"
            Jp = np.array(jac["J_point_model_px_per_mm"])
            jac["sign_agreement"] = bool(np.all(np.sign(J) == np.sign(-Jp)))
            print("J_move\n", J)
            print("Jy", jy, "locks", n0, n1)
    return state


def phase_loop(state, iterations=8):
    board_mm = live_board()
    # guarantee the 40 mm working pose (the height leg landed mid-settle)
    if abs(tip_now()[2] - 40.0) > 1.5:
        leg = move_leg({"mode": "xyz", "x_mm": TARGET_XY[0],
                        "y_mm": TARGET_XY[1], "z_mm": 40.0,
                        "tolerance_mm": 4.0}, "loop goto z40",
                       expect_gripper=GRIPPER_START)
        state["legs"].append(leg)
        save_state(state)
    Jmove = None
    if state.get("jacobian") and state["jacobian"].get("J_move_px_per_mm"):
        Jmove = np.array(state["jacobian"]["J_move_px_per_mm"])
    Jpoint = np.array(state["jacobian"]["J_point_model_px_per_mm"])
    if Jmove is None or abs(np.linalg.det(Jmove)) < 1e-3:
        Jmove = -Jpoint          # sim-proven law: J_cam = -J_point
        used = "model (J_point^-1, sign from sim)"
    else:
        used = "measured J_move"
    inv = np.linalg.inv(Jmove)

    # start 3 mm off the square centre along board +x
    leg = move_leg({"mode": "rel", "dx_mm": 3.0, "tolerance_mm": 1.5,
                    "tolerance_deg": 1.5}, "loop start +3 mm x",
                   expect_gripper=GRIPPER_START)
    state["legs"].append(leg)
    save_state(state)

    rows = []
    last_step = 1e9
    for i in range(iterations):
        image, payload = capture()
        joints = state_joints(payload)
        m = measure(image, joints, live_board())
        aim = aim_now()
        if m["fix"] is None:
            rows.append({"iteration": i, "no_lock": True,
                         "markers": m["markers"], "ids": m["ids"]})
            save_state(state)
            print(f"  iter {i}: NO LOCK (markers {m['markers']})")
            break
        centre = np.array(m["fix"]["centre"])
        aim_px = np.array(aim["aim_pixel"])
        offset = centre - aim_px
        scale = float(m["fix"]["mm_per_px"])
        err_mm = float(np.linalg.norm(offset) * scale)
        delta = -inv @ offset                     # px -> mm via J inverse
        norm = float(np.linalg.norm(delta))
        if norm > 6.0:
            delta *= 6.0 / norm
        row = {"iteration": i, "markers": m["markers"], "ids": m["ids"],
               "fix_centre": m["fix"]["centre"], "aim_pixel": aim["aim_pixel"],
               "offset_px": [round(float(v), 2) for v in offset],
               "error_mm_estimate": round(err_mm, 3),
               "mm_per_px": scale, "delta_mm": [round(float(v), 3) for v in delta],
               "aim_square": aim.get("square")}
        rows.append(row)
        save_state(state)
        print(f"  iter {i}: err {err_mm:.2f} mm offset {np.round(offset,1)} "
              f"delta {np.round(delta,2)} (mm/px {scale:.3f})")
        if err_mm <= 2.0:
            break
        if norm < 0.35 and i > 0:
            print("  step inside the servo deadband; stopping")
            break
        leg = move_leg({"mode": "rel", "dx_mm": float(delta[0]),
                        "dy_mm": float(delta[1]), "tolerance_mm": 1.5,
                        "tolerance_deg": 1.5},
                       f"loop correction {i}", expect_gripper=GRIPPER_START)
        state["legs"].append(leg)
        save_state(state)
        last_step = norm
    state["loop"] = {"jacobian_used": used, "rows": rows}
    return state


def phase_low(state):
    board_mm = live_board()
    rows = []
    for z in (30.0, 20.0):
        body = {"mode": "xyz", "x_mm": TARGET_XY[0], "y_mm": TARGET_XY[1],
                "z_mm": z, "tolerance_mm": 3.0}
        leg = move_leg(body, f"low standoff z{z:.0f}", min_z=15.0,
                       expect_gripper=GRIPPER_START)
        state["legs"].append(leg)
        save_state(state)
        if float(leg["tip_mm"][2]) < 12.0:
            raise SystemExit(f"[abort] low leg undershot to z {leg['tip_mm'][2]}")
        burst = []
        for i in range(10):
            image, payload = capture()
            m = measure(image, state_joints(payload), live_board())
            burst.append(m)
            if i == 0:
                save_frame(image, f"low_{int(z):02d}")
            time.sleep(0.12)
        rows.append({"commanded_z": z, "tip_mm": leg["tip_mm"],
                     "camera_height_mm": leg["camera_height_mm"],
                     "burst": burst})
    state["low"] = rows
    return state


def phase_home(state):
    proc = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "tools/home_arm.py")],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    text = (proc.stdout + proc.stderr).strip()
    print(text)
    state["home"] = {"exit": proc.returncode, "output": text,
                     "tip_mm": tip_now()}
    return state


PHASES = {"preflight": phase_preflight, "heights": phase_heights,
          "truth": phase_truth, "jacobian": phase_jacobian,
          "loop": phase_loop, "low": phase_low, "home": phase_home,
          "goto": phase_goto, "jacy": phase_jacy}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=sorted(PHASES))
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--z", type=float, default=80.0)
    args = ap.parse_args()
    global GRIPPER_START
    bridge = http_get(BRIDGE + "/state")
    if not (bridge.get("armed") and bridge.get("mode") == "REMOTE"
            and not bridge.get("fault") and not bridge.get("estop")):
        raise SystemExit(f"[abort] bridge not ready: {bridge}")
    state = load_state()
    if GRIPPER_START is None:
        GRIPPER_START = state_joints()[5]
    if args.phase == "home":
        state = phase_home(state)
    elif args.phase == "loop":
        state = phase_loop(state, args.iterations)
    elif args.phase == "goto":
        state = phase_goto(state, args.z)
    else:
        state = PHASES[args.phase](state)
    save_state(state)


if __name__ == "__main__":
    main()
