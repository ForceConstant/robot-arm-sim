#!/usr/bin/env python3
"""Task 26c -- ONE continuous descent film: HOME -> aim e4 -> 10 mm tip (REAL rig).

One square (e4), one continuous path, no cases.  Frame 1 is HOME (stored home
pose).  Then the live aim path puts the tool axis on e4 at ~120 mm tip, then the
arm descends in 11 even 10 mm legs to 10 mm tip, holds 3 frames, and returns
home.  Every leg is printed, dry-run checked (wrist-branch gate) and only then
sent.  Stop on a post-move fault / 409; a pre-move refusal is recorded, filmed
and the next ladder step is attempted.  Home at the end regardless.

Every frame is a COMPOSITE:
  left  = live wrist frame, lattice overlay if produced (reject reason if not)
  right = SCHEMATIC from the measured joint angles (there is no external camera)
  band  = leg N/12, commanded z, achieved z, lattice yes/no, markers, pitch px
  bar   = current tip z against the 10 mm target

Caption band colour: green = lattice estimate produced, amber = refused,
red = no board markers visible at all.

No deploy, no restart, no change to live/app.py, no gripper, no push.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "live", ROOT / "tools"):
    sys.path.insert(0, str(_p))

from bridge_client import HttpFrames                        # noqa: E402
import stage4_grid_metrology_common as G                    # noqa: E402
from stage5_metrology import measure_grid5                  # noqa: E402
from chess_sim.board_target import Board                    # noqa: E402
from chess_sim import fiducials                             # noqa: E402
from kinematics import ArmKinematics, frame_at, square_xy   # noqa: E402
from tip_frame import TIP_IN_CHAIN                          # noqa: E402

LIVE = "http://127.0.0.1:8080"
BRIDGE = "http://192.168.1.167:8100"
TOKEN_FILE = ROOT / "live/bridge_token.txt"
CAL_FILE = ROOT / ".private/phase11d/calibration.json"
BOARD_FILE = ROOT / "live/board.json"
REPORT_DIR = ROOT / "reports"

NAME = "task26c_descent_e4"
GIF_OUT = REPORT_DIR / f"{NAME}.gif"
JSON_OUT = REPORT_DIR / f"{NAME}.json"
MD_OUT = REPORT_DIR / f"{NAME}.md"
FRAME_DIR = REPORT_DIR / f"{NAME}_frames"
SINGLE_SHEET = REPORT_DIR / f"{NAME}.png"

SQUARE = "e4"
AIM_Z = 120.0          # high standoff tip height before the descent
FLOOR_Z = 10.0         # target tip height
STEP_MM = 10.0         # even descent leg
LADDER = [AIM_Z - STEP_MM * k for k in range(1, int((AIM_Z - FLOOR_Z) / STEP_MM) + 1)]
# -> [110, 100, ..., 10] : 11 descent legs; the aim pose at 120 is leg 1/12.
NLEGS = len(LADDER) + 1     # 12
ROLL_FLIP_DEG = 45.0
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")

# canvas geometry (>= 900 px wide; caption font 26 px so it stays >= 14 px at 900)
BAND_H = 132
LEFT_W, LEFT_H = 600, 450
RIGHT_W, RIGHT_H = 540, 450
BAR_W, BAR_H = 92, 450
MARGIN = 10
CANVAS_W = MARGIN + LEFT_W + MARGIN + RIGHT_W + MARGIN + BAR_W + MARGIN
CANVAS_H = BAND_H + MARGIN + LEFT_H + MARGIN

GREEN = (34, 150, 70)
AMBER = (205, 145, 0)
RED = (205, 55, 55)
GREEN_BG = (17, 42, 25)
AMBER_BG = (46, 35, 10)
RED_BG = (48, 16, 16)


# --------------------------------------------------------------------- http
def token() -> str:
    return TOKEN_FILE.read_text().strip()


def post(path: str, body: dict, timeout: float = 45.0) -> dict:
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


def xyz_move(x, y, z, dry=False, timeout=180.0):
    body = {"mode": "xyz", "x_mm": float(x), "y_mm": float(y), "z_mm": float(z)}
    if dry:
        body["dry_run"] = True
        return post("/move", body, timeout=60.0)
    return post("/move", body, timeout=timeout)


def aim_body(x, y, dry=False):
    b = {"mode": "aim_point", "x_mm": float(x), "y_mm": float(y),
         "tolerance_mm": 1.5, "iterations": 6, "max_step_mm": 45.0,
         "plane_max_age_s": 90.0, "roll_lock": True}
    if dry:
        b["dry_run"] = True
    return b


def go_home():
    return post("/home", {"execute": True}, timeout=120.0)


# ---------------------------------------------------------------- measurement
class Meter:
    def __init__(self) -> None:
        self.cal = json.loads(CAL_FILE.read_text())
        self.board = Board(self.cal)
        self.K = G.camera_matrix(self.cal["intrinsics"])
        self.dist = np.asarray(self.cal["distortion"], float)
        spec = json.loads(BOARD_FILE.read_text())
        self.board_spec = {k: float(v) for k, v in spec.items()
                           if k in ("x_mm", "y_mm", "z_mm", "yaw_deg")}
        self.T_board = frame_at(self.board_spec["x_mm"], self.board_spec["y_mm"],
                                self.board_spec["z_mm"], self.board_spec["yaw_deg"])
        self.kin = ArmKinematics(self.board, board=self.T_board)

    def tip_z_mm(self, joints):
        T = self.kin.fk([float(v) for v in joints])
        return float((self.kin.to_board((T @ TIP_IN_CHAIN)[:3, 3]))[2] * 1000.0)

    def cam_minus_tip_mm(self, joints):
        T = self.kin.fk([float(v) for v in joints])
        cam_b = self.kin.to_board((T @ np.asarray(self.cal["camera_in_tool"]))[:3, 3])
        tip_b = self.kin.to_board((T @ TIP_IN_CHAIN)[:3, 3])
        return float((cam_b[2] - tip_b[2]) * 1000.0)

    def frame(self, rgb, joints):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mean = float(gray.mean())
        gray_un = G.undistort_image(gray, self.K, self.dist)
        r = G.measure_grid(gray_un, self.K)
        r5 = measure_grid5(gray_un, self.K)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        sol, detections = self.board.solve(self.board.rectify(bgr))
        ids = sorted(int(d.marker_id) for d in detections)
        raw_ids = sorted(int(d.marker_id) for d in fiducials.detect_markers(rgb))
        off = self.cam_minus_tip_mm(joints)
        tip_z = self.tip_z_mm(joints)
        h_lat = r["plane_distance_mm"] if r.get("ok") else None
        rec = {
            "mean_gray": round(mean, 2),
            "lattice_ok": bool(r.get("ok")),
            "lattice_reason": r.get("reason"),
            "lattice_cam_mm": None if h_lat is None else round(float(h_lat), 3),
            "lattice_tip_mm": None if h_lat is None else round(float(h_lat - off), 3),
            "lattice_pitch_px": r.get("pitch_px"),
            "lattice_rms_px": (r.get("homography") or {}).get("rms_px"),
            "lattice_nseg": r.get("n_segments"),
            "stage5_ok": bool(r5.get("ok")),
            "stage5_reason": r5.get("reason"),
            "stage5_cam_mm": (None if not r5.get("ok")
                              else round(float(r5["plane_distance_mm"]), 3)),
            "stage5_pitch_px": r5.get("pitch_px"),
            "marker_ids": ids,
            "marker_count": len(ids),
            "marker_ids_raw": raw_ids,
            "marker_count_raw": len(raw_ids),
            "marker_cam_mm": None if sol is None else round(
                float(sol["camera_in_board_mm"][2]), 3),
            "marker_tip_mm": None if sol is None else round(
                float(sol["camera_in_board_mm"][2]) - off, 3),
            "marker_rms_px": None if sol is None else round(float(sol["rms_px"]), 3),
            "cam_minus_tip_mm": round(off, 3),
            "fk_tip_z_mm": round(tip_z, 2),
        }
        if rec["lattice_cam_mm"] is not None and rec["marker_cam_mm"] is not None:
            rec["cam_delta_lat_minus_mark_mm"] = round(
                rec["lattice_cam_mm"] - rec["marker_cam_mm"], 3)
        return rec, r


# ------------------------------------------------------------------ drawing
def _font(size):
    for p in ("/usr/share/fonts/TTF/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _line_endpoints(line, w, h):
    a, b, c = line
    if abs(b) >= abs(a):
        return [(x, -(a * x + c) / b) for x in (0, w - 1)]
    return [(-(b * y + c) / a, y) for y in (0, h - 1)]


def wrist_panel_bgr(rgb, r):
    img = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR).copy()
    dbg = (r or {}).get("_debug") or {}
    for _i, cl, _rad in dbg.get("lines_A", []):
        e = _line_endpoints(cl.line, img.shape[1], img.shape[0])
        cv2.line(img, (int(round(e[0][0])), int(round(e[0][1]))),
                 (int(round(e[1][0])), int(round(e[1][1]))),
                 (0, 220, 220), 1, cv2.LINE_AA)
    for _i, cl, _rad in dbg.get("lines_B", []):
        e = _line_endpoints(cl.line, img.shape[1], img.shape[0])
        cv2.line(img, (int(round(e[0][0])), int(round(e[0][1]))),
                 (int(round(e[1][0])), int(round(e[1][1]))),
                 (0, 220, 220), 1, cv2.LINE_AA)
    for _ia, cla, _ in dbg.get("lines_A", []):
        for _ib, clb, _ in dbg.get("lines_B", []):
            p = G._intersect(cla.line, clb.line)
            if p is None:
                continue
            x, y = int(round(p[0])), int(round(p[1]))
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                cv2.drawMarker(img, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
    return img


def _rotv(axis, ang):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def fk_origins(vals, chain, cal):
    def T(p, r):
        m = np.eye(4)
        m[:3, :3] = np.asarray(r).reshape(3, 3)
        m[:3, 3] = p
        return m
    world = np.eye(4)
    origins = [world[:3, 3].copy()]
    for link in chain:
        world = world @ T(link["position"], link["rotation"])
        if "joint_index" not in link:
            continue
        ang = math.radians(vals[link["joint_index"]] - link["reference"])
        R = _rotv(link["axis"], ang)
        anc = np.asarray(link["anchor"], float)
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = anc - R @ anc
        world = world @ M
        origins.append(world[:3, 3].copy())
    cam = (world @ np.asarray(cal["camera_in_tool"]))[:3, 3]
    tip = (world @ TIP_IN_CHAIN)[:3, 3]
    return origins, cam, tip


def make_projector(points, W, H, pad=48, az_deg=38.0, el_deg=-26.0):
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)

    def proj(p):
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        x1 = ca * x - sa * y
        y1 = sa * x + ca * y
        return x1, ce * z - se * y1

    uv = [proj(p) for p in points]
    xs = [u for u, _ in uv]
    ys = [v for _, v in uv]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    s = min((W - 2 * pad) / max(maxx - minx, 1e-6),
            (H - 2 * pad) / max(maxy - miny, 1e-6))

    def to_px(p):
        u, v = proj(p)
        return pad + (u - minx) * s, H - pad - (v - miny) * s
    return to_px


def schematic_rgb(vals, chain, cal, board, to_px, W, H):
    img = Image.new("RGB", (W, H), (12, 16, 24))
    d = ImageDraw.Draw(img)
    fs = _font(13)
    origins, cam, tip = fk_origins(vals, chain, cal)
    corners = [board @ np.array([x, y, 0, 1.0])
               for x in (-0.112, 0.112) for y in (-0.112, 0.112)]
    bc = [to_px(c[:3]) for c in corners]
    d.polygon([bc[0], bc[1], bc[3], bc[2]], fill=(26, 52, 38),
              outline=(90, 200, 140))
    # tip -> board surface drop line (dashed) shows the height
    tip_h = tip[:3]
    Tb_inv = np.linalg.inv(board)
    tb = Tb_inv @ np.array([tip_h[0], tip_h[1], tip_h[2], 1.0])
    foot_b = np.array([tb[0], tb[1], 0.0, 1.0])
    foot = board @ foot_b
    fpx = to_px(foot[:3])
    tpx = to_px(tip_h)
    steps = 10
    for i in range(steps):
        if i % 2:
            continue
        a = (tpx[0] + (fpx[0] - tpx[0]) * i / steps,
             tpx[1] + (fpx[1] - tpx[1]) * i / steps)
        b = (tpx[0] + (fpx[0] - tpx[0]) * (i + 1) / steps,
             tpx[1] + (fpx[1] - tpx[1]) * (i + 1) / steps)
        d.line([a, b], fill=(120, 120, 140), width=1)
    d.ellipse([fpx[0] - 3, fpx[1] - 3, fpx[0] + 3, fpx[1] + 3],
              outline=(150, 150, 170))
    for i in range(len(origins) - 1):
        d.line([to_px(origins[i]), to_px(origins[i + 1])],
               fill=(120, 180, 240), width=5)
    for o in origins:
        x, y = to_px(o)
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(205, 228, 255))
    d.ellipse([tpx[0] - 7, tpx[1] - 7, tpx[0] + 7, tpx[1] + 7],
              outline=(255, 200, 60), width=3)
    d.text((tpx[0] + 9, tpx[1] - 7), "jaw tip", fill=(255, 210, 90), font=fs)
    cx, cy = to_px(cam)
    d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(255, 120, 120))
    d.text((cx + 8, cy - 16), "wrist cam", fill=(255, 150, 150), font=fs)
    d.text((10, H - 36),
           "SCHEMATIC - drawn from the measured joint angles;",
           fill=(160, 180, 200), font=fs)
    d.text((10, H - 20),
           "there is no external third-person camera on this rig.",
           fill=(160, 180, 200), font=fs)
    return np.asarray(img)


def _fit(d, text, font, maxw):
    if d.textlength(text, font=font) <= maxw:
        return text
    out = text
    while out and d.textlength(out + "…", font=font) > maxw:
        out = out[:-1]
    return out + "…"


def composite(frame, ctx):
    """Build one 2-panel + caption + height-bar frame (RGB PIL image)."""
    rec = frame["rec"]
    state = frame["status"]
    band_col = {"green": GREEN, "amber": AMBER, "red": RED}[state]
    band_bg = {"green": GREEN_BG, "amber": AMBER_BG, "red": RED_BG}[state]
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (10, 13, 18))
    d = ImageDraw.Draw(canvas)
    f26, f20, f16, f13 = _font(26), _font(20), _font(16), _font(13)

    # ---- caption band
    d.rectangle([0, 0, CANVAS_W, BAND_H], fill=band_bg)
    d.rectangle([0, 0, 12, BAND_H], fill=band_col)
    tag = {"green": "ESTIMATE", "amber": "REFUSED", "red": "NO MARKERS"}[state]
    tag_f = _font(20)
    tw = d.textlength(tag, font=tag_f)
    chip_x0 = CANVAS_W - 18 - tw - 12
    d.rectangle([chip_x0, 8, CANVAS_W - 6, 38], fill=band_col)
    d.text((chip_x0 + 6, 12), tag, fill=(8, 11, 16), font=tag_f)
    line_max = chip_x0 - 20 - 12

    cmd = frame["commanded_z"]
    ach = rec["fk_tip_z_mm"]
    cmd_s = "—" if cmd is None else f"{cmd:.1f} mm"
    line1 = (f"{frame['label']}  ·  leg {frame['leg']}  ·  "
             f"commanded z {cmd_s}  ·  achieved z {ach:.1f} mm")
    if frame.get("refused"):
        line1 += "  ·  LEG REFUSED"
    f1 = f26
    if d.textlength(line1, font=f1) > line_max:
        f1 = _font(23)
    if d.textlength(line1, font=f1) > line_max:
        f1 = f20
    d.text((26, 10), _fit(d, line1, f1, line_max),
           fill=(240, 246, 252), font=f1)

    if rec["lattice_ok"]:
        lat = (f"lattice: YES  tip {rec['lattice_tip_mm']:.1f} mm "
               f"(cam {rec['lattice_cam_mm']:.1f} mm)  ·  "
               f"pitch {rec['lattice_pitch_px']} px  ·  "
               f"rms {rec['lattice_rms_px']} px")
    else:
        lat = f"lattice: NO — {rec['lattice_reason']}"
        if frame.get("refusal"):
            lat += f"  ·  {frame['refusal']}"
    d.text((26, 54), _fit(d, lat, f20, CANVAS_W - 44),
           fill=(214, 228, 240), font=f20)

    ids = rec["marker_ids"]
    ids_s = "[" + ",".join(str(i) for i in ids) + "]" if ids else "none"
    st5 = (f"stage5: YES {rec['stage5_cam_mm']} mm" if rec["stage5_ok"]
           else f"stage5: no ({rec['stage5_reason']})")
    d.text((26, 86), _fit(d, f"markers visible: {rec['marker_count']}  {ids_s}  ·  {st5}",
                          f20, CANVAS_W - 44), fill=(180, 198, 214), font=f20)

    # ---- left panel: wrist
    left = wrist_panel_bgr(frame["rgb"], frame.get("lattice_raw"))
    left = cv2.resize(left, (LEFT_W, LEFT_H), interpolation=cv2.INTER_AREA)
    left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    lx, ly = MARGIN, BAND_H + MARGIN
    canvas.paste(Image.fromarray(left_rgb), (lx, ly))
    _panel_tag(d, lx, ly, LEFT_W, "wrist camera (live)")

    # ---- right panel: schematic
    rx = lx + LEFT_W + MARGIN
    vals = list(frame["joints"])
    sch = schematic_rgb(vals, ctx["chain"], ctx["cal"], ctx["board"],
                        ctx["to_px"], RIGHT_W, RIGHT_H)
    canvas.paste(Image.fromarray(sch), (rx, ly))
    _panel_tag(d, rx, ly, RIGHT_W, "SCHEMATIC (no external camera)")

    # ---- height bar
    bx = rx + RIGHT_W + MARGIN
    _height_bar(d, bx, ly, BAR_W, BAR_H, ach, cmd, state, ctx["ztop"], f13, f16)

    return canvas


def _panel_tag(d, x, y, w, text):
    f = _font(16)
    d.rectangle([x, y, x + w, y + 24], fill=(0, 0, 0))
    d.text((x + 8, y + 3), text, fill=(225, 235, 245), font=f)


def _height_bar(d, x, y, w, h, z, cmd, state, ztop, f13, f16):
    col = {"green": GREEN, "amber": AMBER, "red": RED}[state]
    d.rectangle([x, y, x + w, y + h], fill=(16, 22, 30), outline=(60, 75, 90))
    pad_top, pad_bot = 30, 26
    y0, y1 = y + pad_top, y + h - pad_bot  # y0 top (ztop), y1 bottom (0)

    def zpix(v):
        v = max(0.0, min(ztop, v))
        return y1 - (v / ztop) * (y1 - y0)

    d.text((x + 6, y + 4), "tip z (mm)", fill=(200, 214, 228), font=f13)
    step = 20 if ztop <= 160 else 40
    v = 0
    while v <= ztop + 1e-6:
        py = zpix(v)
        d.line([x + 8, py, x + w - 8, py], fill=(45, 58, 72))
        d.text((x + 10, py - 7), str(int(v)), fill=(140, 155, 170), font=f13)
        v += step

    # target 10 mm
    ty = zpix(10.0)
    d.line([x + 6, ty, x + w - 6, ty], fill=(255, 170, 40), width=2)
    d.text((x + 12, ty - 16), "10 target", fill=(255, 190, 70), font=f13)

    # commanded
    if cmd is not None:
        cy = zpix(cmd)
        d.line([x + 4, cy, x + w - 4, cy], fill=(90, 110, 140), width=1)
        d.text((x + 12, cy + 1), "cmd", fill=(120, 140, 170), font=f13)

    # achieved marker
    ay = zpix(z)
    d.ellipse([x + w - 26, ay - 6, x + w - 14, ay + 6], fill=col)
    d.line([x + w - 30, ay, x + 6, ay], fill=col, width=2)
    label = f"{z:.0f}"
    d.text((x + 12, ay - 20), label, fill=col, font=f16)


# --------------------------------------------------------------------- run
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="capture one frame, build one composite, no motion")
    ap.add_argument("--report-only", action="store_true",
                    help="rewrite the .md from the written JSON (no motion)")
    args = ap.parse_args()
    if args.report_only:
        write_report(None, json.loads(JSON_OUT.read_text()))
        return 0

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    meter = Meter()
    frames_api = HttpFrames(BRIDGE, token_file=str(TOKEN_FILE))
    cal = json.loads(CAL_FILE.read_text())
    board = frame_at(meter.board_spec["x_mm"], meter.board_spec["y_mm"],
                     meter.board_spec["z_mm"], meter.board_spec["yaw_deg"])
    ctx = {"cal": cal, "chain": cal["chain"], "board": board}

    # ---- camera health (stop below mean 20)
    health = []
    for _ in range(3):
        fr = frames_api.capture()
        rgb = np.asarray(fr.image)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        health.append({"mean_gray": round(float(g.mean()), 2),
                       "markers": sorted(int(d.marker_id)
                                         for d in fiducials.detect_markers(rgb))})
        time.sleep(0.1)
    print(f"CAMERA HEALTH means={[h['mean_gray'] for h in health]} "
          f"markers={health[-1]['markers']}")
    if min(h["mean_gray"] for h in health) < 20.0:
        print("STOP: camera dark (mean < 20).")
        return 2

    if args.smoke:
        fr = frames_api.capture()
        rgb = np.asarray(fr.image)
        rec, r = meter.frame(rgb, fr.joints_deg)
        f = {"label": "SMOKE", "leg": "–/12", "commanded_z": None, "rec": rec,
             "joints": list(fr.joints_deg), "rgb": rgb, "lattice_raw": r,
             "status": ("green" if rec["lattice_ok"]
                        else ("red" if rec["marker_count"] == 0 else "amber")),
             "refused": False, "refusal": None}
        all_pts = []
        origins, cam_p, tip = fk_origins(list(fr.joints_deg), cal["chain"], cal)
        all_pts += origins + [np.asarray(cam_p), np.asarray(tip)]
        for x in (-0.112, 0.112):
            for y in (-0.112, 0.112):
                all_pts.append((board @ np.array([x, y, 0, 1.0]))[:3])
        ctx["to_px"] = make_projector(all_pts, RIGHT_W, RIGHT_H)
        ctx["ztop"] = 240.0
        img = composite(f, ctx)
        out = REPORT_DIR / f"{NAME}_smoke.png"
        img.save(out)
        print("smoke frame:", out, img.size, "lattice", rec["lattice_ok"],
              rec["lattice_reason"], "markers", rec["marker_count"])
        return 0

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    result = {"script": "tools/task26c_descent_film.py",
              "kind": "ONE continuous descent film (e4 only)",
              "started": started,
              "board_in_use_mm": meter.board_spec,
              "camera_health_start": health,
              "aim_path": "POST /move mode=aim_point (tool axis onto the square)",
              "square": SQUARE, "aim_z_mm": AIM_Z, "floor_z_mm": FLOOR_Z,
              "step_mm": STEP_MM, "ladder_mm": LADDER, "n_legs": NLEGS,
              "roll_flip_deg": ROLL_FLIP_DEG,
              "frames": [], "legs": [], "faults": [], "notes": [],
              "gate5_ok": min(h["mean_gray"] for h in health) >= 20.0}

    def save():
        JSON_OUT.write_text(json.dumps(result, indent=2, default=_json_default))

    captured = []       # full frame records incl. rgb arrays (in memory)

    def capture(kind, leg, commanded, label, refused=False, refusal=None):
        fr = frames_api.capture()
        rgb = np.asarray(fr.image).copy()
        rec, r = meter.frame(rgb, fr.joints_deg)
        st = ("green" if rec["lattice_ok"]
              else ("red" if rec["marker_count"] == 0 else "amber"))
        f = {"index": len(captured), "kind": kind, "leg": leg,
             "commanded_z": commanded, "label": label, "joints": list(fr.joints_deg),
             "rec": rec, "rgb": rgb, "lattice_raw": r, "status": st,
             "refused": bool(refused), "refusal": refusal}
        captured.append(f)
        cmd_disp = "—" if commanded is None else f"{commanded:.0f}"
        print(f"  frame {f['index']:02d} [{kind}] leg {leg} cmd {cmd_disp} "
              f"ach {rec['fk_tip_z_mm']:.1f} lattice "
              f"{'YES ' + str(rec['lattice_tip_mm']) if rec['lattice_ok'] else 'no: ' + str(rec['lattice_reason'])} "
              f"markers {rec['marker_count']} pitch {rec['lattice_pitch_px']} [{st}]")
        return f

    def home_and_check(where):
        print(f"--- home ({where}) ---")
        hr = go_home()
        print("  ->", json.dumps(hr)[:200])
        result["legs"].append({"leg": f"HOME-{where}", "response": hr})
        return hr

    try:
        # ------------------------------------------------------------ HOME
        home_and_check("start")
        capture("home", "–/12", None, "HOME (stored pose)")

        # ------------------------------------------------------- aim at 120
        x, y = square_xy(SQUARE)
        dr = xyz_move(x, y, AIM_Z, dry=True)
        if not dr.get("dry_run"):
            msg = dr.get("_body") or json.dumps(dr)
            print(f"[UNREACHABLE] e4@{AIM_Z}: {msg[:200]}")
            result["faults"].append({"leg": "xyz", "z": AIM_Z, "detail": msg[:400]})
            raise RuntimeError("cannot reach the 120 mm standoff")
        st = get_state()
        cur_roll = float(st["bridge"]["joints"]["wrist_roll"])
        roll = float(dr["target_joints"]["wrist_roll"])
        branch_ok = abs(roll - cur_roll) <= ROLL_FLIP_DEG
        print(f"leg xyz e4@{AIM_Z:.0f}: roll {roll:.2f} (now {cur_roll:.2f}) "
              f"maxdelta {dr['max_joint_delta_deg']} branch_ok={branch_ok}")
        result["legs"].append({"leg": "xyz", "z": AIM_Z, "roll": roll,
                               "cur_roll": cur_roll, "branch_ok": branch_ok})
        if not branch_ok:
            raise RuntimeError("wrist branch would flip on the standoff move")
        mv = xyz_move(x, y, AIM_Z)
        if mv.get("_http") or mv.get("error"):
            msg = mv.get("_body") or json.dumps(mv)
            print(f"[FAULT] standoff: {msg[:200]}")
            result["faults"].append({"leg": "xyz", "z": AIM_Z, "detail": msg[:400]})
            raise RuntimeError("standoff move failed")
        print(f"  standoff done: tip {mv.get('pose', {}).get('tip_mm')} "
              f"achieved {mv.get('achieved')}")

        ad = post("/move", aim_body(x, y, dry=True), timeout=60.0)
        if ad.get("_http"):
            msg = ad.get("_body") or json.dumps(ad)
            print(f"[AIM-DRY-REFUSED] {msg[:200]}")
            result["faults"].append({"leg": "aim-dry", "detail": msg[:400]})
            raise RuntimeError("aim dry run refused")
        steps = ad.get("steps") or []
        st_roll = ((steps[0].get("target_joints") or {}).get("wrist_roll")
                   if steps else None)
        plan_ok = st_roll is None or abs(float(st_roll) - cur_roll) <= ROLL_FLIP_DEG
        print(f"leg aim e4: start {ad.get('start_aim_mm')} err "
              f"{ad.get('final_error_mm')} mm step "
              f"{steps[0].get('step_mm') if steps else None} roll {st_roll} "
              f"branch_ok={plan_ok}")
        result["legs"].append({"leg": "aim-dry", "start_aim_mm": ad.get("start_aim_mm"),
                               "final_error_mm": ad.get("final_error_mm"),
                               "target_roll": st_roll, "branch_ok": plan_ok})
        if not plan_ok:
            raise RuntimeError("aim plan would flip the wrist branch")
        t0 = time.time()
        aim = post("/move", aim_body(x, y), timeout=300.0)
        if aim.get("_http"):
            msg = aim.get("_body") or json.dumps(aim)
            print(f"[AIM-REFUSED] {msg[:200]}")
            result["faults"].append({"leg": "aim", "detail": msg[:400]})
            raise RuntimeError("aim move failed")
        print(f"  aim done ({time.time() - t0:.1f}s): final {aim.get('final_aim_mm')} "
              f"err {aim.get('final_error_mm')} mm px {aim.get('aim_pixel')} "
              f"iters {aim.get('iterations')} stalled {aim.get('stalled')}")
        result["aim"] = {k: aim.get(k) for k in
                         ("target_mm", "start_aim_mm", "final_aim_mm",
                          "final_error_mm", "square", "aim_pixel", "offset_px",
                          "plane", "iterations", "stalled", "joints_deg", "steps")}
        capture("leg", f"1/{NLEGS}", AIM_Z, f"{SQUARE} aim")

        # ---------------------------------------------------- the descent
        for i, z in enumerate(LADDER, start=2):
            leg = f"{i}/{NLEGS}"
            dr = xyz_move(x, y, z, dry=True)
            st = get_state()
            cur_roll = float(st["bridge"]["joints"]["wrist_roll"])
            if not dr.get("dry_run"):
                msg = dr.get("_body") or json.dumps(dr)
                print(f"leg {leg} e4@{z:.0f}: REFUSED (dry run) {msg[:160]}")
                result["legs"].append({"leg": leg, "z": z, "refused": True,
                                       "reason": msg[:400],
                                       "cur_roll": cur_roll})
                capture("leg", leg, z, f"{SQUARE} descent", refused=True,
                        refusal=msg[:120].replace("\n", " "))
                continue
            roll = float(dr["target_joints"]["wrist_roll"])
            branch_ok = abs(roll - cur_roll) <= ROLL_FLIP_DEG
            print(f"leg {leg} e4@{z:.0f}: roll {roll:.2f} (now {cur_roll:.2f}) "
                  f"maxdelta {dr['max_joint_delta_deg']} branch_ok={branch_ok}")
            result["legs"].append({"leg": leg, "z": z, "roll": roll,
                                   "cur_roll": cur_roll, "branch_ok": branch_ok,
                                   "max_joint_delta_deg": dr.get("max_joint_delta_deg")})
            if not branch_ok:
                print("  SKIP: wrist-branch flip")
                capture("leg", leg, z, f"{SQUARE} descent", refused=True,
                        refusal=f"branch flip {roll:.1f} vs {cur_roll:.1f}")
                continue
            mv = xyz_move(x, y, z)
            if mv.get("_http") or mv.get("error"):
                msg = mv.get("_body") or json.dumps(mv)
                print(f"[FAULT] leg {leg}: {msg[:200]} -- STOP DESCENT")
                result["faults"].append({"leg": leg, "z": z, "detail": msg[:400]})
                capture("leg", leg, z, f"{SQUARE} descent", refused=True,
                        refusal=f"fault {mv.get('_http')}: {msg[:80]}")
                break
            br = get_state().get("bridge", {})
            good = (not br.get("fault")) and br.get("armed") \
                and abs(float(br["joints"]["wrist_roll"]) - roll) <= 8.0
            print(f"  done: tip {mv.get('pose', {}).get('tip_mm')} roll "
                  f"{br.get('joints', {}).get('wrist_roll')} ok={good}")
            result["legs"][-1].update({"pose_tip_mm": mv.get("pose", {}).get("tip_mm"),
                                       "achieved": mv.get("achieved"),
                                       "roll_after": br.get("joints", {}).get("wrist_roll")})
            capture("leg", leg, z, f"{SQUARE} descent")
            if not good:
                print("[FAULT] bridge state after the leg -- STOP DESCENT")
                result["faults"].append({"leg": leg, "z": z, "detail": br})
                break

        # ------------------------------------------------------ hold 3 frames
        # the last executed leg frame counts as hold 1; add two more at the floor
        lowest = captured[-1]["commanded_z"]
        for k in range(2):
            time.sleep(0.4)
            capture("hold", f"{NLEGS}/{NLEGS}" if lowest == FLOOR_Z else "–/12",
                    lowest, f"{SQUARE} hold at floor" if lowest == FLOOR_Z
                    else f"{SQUARE} hold (lowest reached)")

        # ------------------------------------------------------- return home
        print("--- return: lift to 120 ---")
        dr = xyz_move(x, y, AIM_Z, dry=True)
        if dr.get("dry_run"):
            st = get_state()
            cur_roll = float(st["bridge"]["joints"]["wrist_roll"])
            roll = float(dr["target_joints"]["wrist_roll"])
            ok = abs(roll - cur_roll) <= ROLL_FLIP_DEG
            print(f"leg return-lift: roll {roll:.2f} (now {cur_roll:.2f}) "
                  f"branch_ok={ok}")
            if ok:
                mv = xyz_move(x, y, AIM_Z)
                if not (mv.get("_http") or mv.get("error")):
                    capture("return", "–/12", AIM_Z, f"{SQUARE} return lift")
                else:
                    print(f"[RETURN-LIFT-REFUSED] {(mv.get('_body') or '')[:160]}")
            else:
                print("  SKIP return lift: branch flip")
        else:
            print(f"[RETURN-LIFT-REFUSED] {(dr.get('_body') or '')[:160]}")
    finally:
        # ------------------------------------------------- home at the end
        try:
            hr = home_and_check("end")
            if hr.get("executed"):
                capture("home_end", "–/12", None, "HOME (returned)")
        except Exception as exc:                      # noqa: BLE001
            print(f"[HOME-END-FAILED] {exc}")
            result["faults"].append({"leg": "HOME-end", "detail": str(exc)})
        result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        save()

    # ------------------------------------------------ compose + write GIF
    return finish(captured, ctx, meter, result)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def finish(captured, ctx, meter, result):
    if not captured:
        print("no frames captured")
        return 3
    # fixed schematic projection over every captured pose + the board
    pts = []
    for f in captured:
        origins, cam_p, tip = fk_origins(f["joints"], ctx["chain"], ctx["cal"])
        pts += origins + [np.asarray(cam_p), np.asarray(tip)]
    for x in (-0.112, 0.112):
        for y in (-0.112, 0.112):
            pts.append((ctx["board"] @ np.array([x, y, 0, 1.0]))[:3])
    ctx["to_px"] = make_projector(pts, RIGHT_W, RIGHT_H)
    zs = [f["rec"]["fk_tip_z_mm"] for f in captured]
    cmds = [f["commanded_z"] for f in captured if f["commanded_z"] is not None]
    peak = max(cmds + zs)
    if peak <= 160.0:
        ctx["ztop"] = max(140.0, math.ceil((peak + 5) / 20.0) * 20.0)
    else:
        ctx["ztop"] = math.ceil((peak + 5) / 40.0) * 40.0

    comps = []
    for f in captured:
        img = composite(f, ctx)
        p = FRAME_DIR / f"frame_{f['index']:02d}_{f['kind']}.png"
        img.save(p)
        comps.append(img)
        rec = f["rec"]
        result["frames"].append({
            "index": f["index"], "kind": f["kind"], "leg": f["leg"],
            "label": f["label"], "commanded_z_mm": f["commanded_z"],
            "achieved_z_mm": rec["fk_tip_z_mm"], "joints_deg": f["joints"],
            "lattice_ok": rec["lattice_ok"],
            "lattice_tip_mm": rec["lattice_tip_mm"],
            "lattice_reason": rec["lattice_reason"],
            "lattice_pitch_px": rec["lattice_pitch_px"],
            "lattice_rms_px": rec["lattice_rms_px"],
            "stage5_ok": rec["stage5_ok"],
            "stage5_cam_mm": rec["stage5_cam_mm"],
            "marker_ids": rec["marker_ids"], "marker_count": rec["marker_count"],
            "marker_tip_mm": rec["marker_tip_mm"],
            "status": f["status"], "refused": f["refused"],
            "refusal": f["refusal"],
            "png": str(p.relative_to(ROOT)),
        })
    print(f"wrote {len(comps)} composite frames to {FRAME_DIR}")

    # ---- GIF
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=96) for im in comps]
    pal[0].save(GIF_OUT, save_all=True, append_images=pal[1:], duration=1200,
                loop=0, optimize=True, disposal=2)
    size = GIF_OUT.stat().st_size
    if size > 8 * 1024 * 1024:
        pal = [im.convert("P", palette=Image.ADAPTIVE, colors=64) for im in comps]
        pal[0].save(GIF_OUT, save_all=True, append_images=pal[1:], duration=1200,
                    loop=0, optimize=True, disposal=2)
        size = GIF_OUT.stat().st_size
    # representative still sheet (first + last + floor)
    _still_sheet(comps, captured)

    probe = ffprobe(GIF_OUT)
    result["gif"] = {"path": str(GIF_OUT.relative_to(ROOT)), "bytes": size,
                     "n_frames_written": len(comps), "ffprobe": probe}
    print("GIF:", GIF_OUT, size, "bytes", probe)

    # ---- descent table + md
    write_report(meter, result)
    save_final(result)
    return 0


def _still_sheet(comps, captured):
    try:
        picks = [0, len(comps) // 2, len(comps) - 1]
        ims = [comps[i] for i in picks]
        w = ims[0].width
        h = sum(im.height for im in ims)
        sheet = Image.new("RGB", (w, h), (8, 11, 16))
        y = 0
        for im in ims:
            sheet.paste(im, (0, y))
            y += im.height
        sheet.save(SINGLE_SHEET)
    except Exception as exc:                          # noqa: BLE001
        print("still sheet failed:", exc)


def ffprobe(path):
    import subprocess
    cmd = ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
           "-show_entries",
           "stream=width,height,nb_read_frames,avg_frame_rate,duration:format=size,duration",
           "-of", "json", str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return json.loads(out.stdout or "{}")
    except Exception as exc:                          # noqa: BLE001
        return {"error": str(exc)}


def save_final(result):
    JSON_OUT.write_text(json.dumps(result, indent=2, default=_json_default))


def write_report(meter, result):
    fr = result["frames"]
    lines = []
    lines.append("# Task 26c — one continuous descent film: HOME → aim e4 → 10 mm\n")
    lines.append(f"Run {result.get('started')} → {result.get('finished')}.  "
                 f"Board pose (`live/board.json`): `{result.get('board_in_use_mm')}`.\n")
    lines.append("**One square (e4), one continuous path.** No deploy, no restart of "
                 "`robot-live`, no change to `live/app.py`, no gripper, no push.\n")
    lines.append("Every leg printed, dry-run checked (wrist-branch gate) and sent. "
                 "Each frame is a composite: live wrist view (left) + FK schematic "
                 "(right) + caption and a height bar against the 10 mm target.\n")

    lines.append("## Descent table\n")
    lines.append("| frame | leg | commanded z (mm) | achieved z (mm) | lattice | markers | pitch px | RMS px |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for f in fr:
        lat = ("yes %.1f mm" % f["lattice_tip_mm"] if f["lattice_ok"]
               else "no — %s" % f["lattice_reason"])
        cmd = "—" if f["commanded_z_mm"] is None else "%.0f" % f["commanded_z_mm"]
        lines.append("| %d | %s | %s | %.1f | %s | %d | %s | %s |" % (
            f["index"], f["leg"], cmd, f["achieved_z_mm"], lat,
            f["marker_count"], f["lattice_pitch_px"], f["lattice_rms_px"]))
    lines.append("")

    # where does the lattice stop?
    desc = [f for f in fr if f["kind"] in ("leg", "hold")]
    refuses = [f for f in desc if not f["lattice_ok"]]
    if not refuses:
        lines.append("**Lattice cutoff:** every descent/hold frame produced a "
                     "height estimate down to the floor; no cutoff was observed.\n")
    else:
        i = desc.index(refuses[0])
        before = desc[i - 1] if i > 0 else None
        after_ok = [f for f in desc[i + 1:] if f["lattice_ok"]]
        after_n = len([f for f in desc[i + 1:]])
        cmd0 = refuses[0]["commanded_z_mm"]
        msg = (f"**Lattice cutoff:** the first refusal in descent order is at "
               f"{refuses[0]['achieved_z_mm']:.1f} mm tip (commanded "
               f"{'—' if cmd0 is None else '%.0f mm' % cmd0}, "
               f"\"{refuses[0]['lattice_reason']}\")")
        if before is not None:
            msg += f", after a produced estimate at {before['achieved_z_mm']:.1f} mm"
        msg += (f"; it then produced again on {len(after_ok)} of {after_n} later "
                f"hold frame(s), so the drop-out is intermittent at the floor, not "
                f"a clean height cutoff.\n")
        lines.append(msg)

    gcount = sum(1 for f in fr if f["status"] == "green")
    acount = sum(1 for f in fr if f["status"] == "amber")
    rcount = sum(1 for f in fr if f["status"] == "red")
    lines.append(f"Band colours: {gcount} green (estimate), {acount} amber "
                 f"(refused), {rcount} red (no markers).\n")

    pairs = [(f["commanded_z_mm"], f["achieved_z_mm"]) for f in fr
             if f["commanded_z_mm"] is not None]
    if pairs:
        gaps = [c - a for c, a in pairs]
        floor_fr = [f for f in desc if f["commanded_z_mm"] is not None]
        tail = ("; the 10 mm leg measured %.1f mm tip" % floor_fr[-1]["achieved_z_mm"]
                if floor_fr else "")
        lines.append("**Commanded vs achieved:** the measured tip sits "
                     f"{min(gaps):.1f}–{max(gaps):.1f} mm below the commanded z "
                     f"(mean {sum(gaps) / len(gaps):.1f} mm over every moved "
                     f"frame){tail}.\n")

    fault_n = len(result.get("faults", []))
    flip_n = sum(1 for l in result.get("legs", []) if l.get("branch_ok") is False)
    lines.append("## Motion integrity\n")
    lines.append(f"- faults/409 recorded: **{fault_n}**; wrist-branch flips refused: "
                 f"**{flip_n}**.")
    lines.append(f"- frames: {len(fr)}; filmed HOME start: "
                 f"{fr[0]['label']}; filmed return: {fr[-1]['label']}.")
    lines.append("")

    g = result.get("gif", {})
    pr = g.get("ffprobe", {})
    st = (pr.get("streams") or [{}])[0]
    fmt = pr.get("format", {})
    lines.append("## GIF (ffprobe)\n")
    lines.append(f"- {st.get('width')} x {st.get('height')} px, "
                 f"{st.get('nb_read_frames')} frames, "
                 f"{fmt.get('duration')} s, {fmt.get('size')} bytes")
    lines.append("")

    lines.append("## What the film shows\n")
    lines.append(_sentence(result))
    lines.append("")
    MD_OUT.write_text("\n".join(lines))
    print("wrote", MD_OUT)


def _sentence(result):
    fr = result["frames"]
    leg = [f for f in fr if f["kind"] in ("leg", "hold")]
    top = fr[0]["achieved_z_mm"]
    bottom = min(f["achieved_z_mm"] for f in leg) if leg else None
    nok = sum(1 for f in leg if f["lattice_ok"])
    return (f"One continuous arm path from the stored HOME pose ({top:.0f} mm tip) "
            f"aims at e4 and steps down in even legs to {bottom:.0f} mm while the "
            f"wrist camera films the board each leg: the lattice produced a height "
            f"on {nok} of {len(leg)} descent/hold frames, so the film shows exactly "
            f"where the grid estimate holds and where it stops.")


if __name__ == "__main__":
    raise SystemExit(main())
