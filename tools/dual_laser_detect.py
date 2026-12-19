#!/usr/bin/env python3
"""Detect both test-finger laser spots and their midpoint (step 1).

The test fingers carry one forward-pointing red laser each; on the board the
two spots straddle the real aim point.  This tool renders the wrist camera at
the recovery pose with ``AppearanceConfig(finger_lasers=True)``, runs the pure
detector from ``chess_sim.laser_detect``, and writes an annotated image plus a
JSON report comparing the detected midpoint with the projected tool axis.

Run on the BC-250 (never the Unraid/Docker host):

    ROBOT_GRIPPER=cad_parallel ROBOT_GRIPPER_ASSETS=$PWD/.private/gripper-assets-5y \
      MUJOCO_GL=egl .venv/bin/python tools/dual_laser_detect.py

Pass ``--image PATH`` to run the same detector on a saved camera frame instead.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_sim import finger_lasers, gripper, laser_detect  # noqa: E402
from chess_sim.config import AppearanceConfig, Camera, EnvConfig  # noqa: E402
from chess_sim.env import ChessSimEnv  # noqa: E402

RECOVERY_DEG = (-12.37, -13.02, 4.80, 98.34, 0.00)
DEFAULT_GAP_MM = 38.0
OUT_DEFAULT = ROOT / "reports" / "dual_finger_lasers_20261219"
FONT_CANDIDATES = (
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _font(size: int, bold: bool = False):
    for path in (FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _projector(model, data, camera: str, width: int, height: int):
    cid = model.camera(camera).id
    cam_pos = np.asarray(data.cam_xpos[cid], float).copy()
    cam_R = np.asarray(data.cam_xmat[cid], float).reshape(3, 3)
    fovy = float(model.cam_fovy[cid])
    fy = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)

    def project(point):
        v = np.asarray(point, float) - cam_pos
        z = -float(v @ cam_R[:, 2])
        if z <= 1e-6:
            return None
        return (width / 2.0 + fy * float(v @ cam_R[:, 0]) / z,
                height / 2.0 - fy * float(v @ cam_R[:, 1]) / z)

    return project


def _nearest_pair(det_spots, gt_spots):
    """Pair detected spots with ground-truth spots by nearest pixel distance."""
    if len(det_spots) != 2 or len(gt_spots) != 2:
        return None
    a, b = det_spots
    g0, g1 = gt_spots
    d_direct = math.hypot(a[0] - g0[0], a[1] - g0[1]) + math.hypot(
        b[0] - g1[0], b[1] - g1[1])
    d_swap = math.hypot(a[0] - g1[0], a[1] - g1[1]) + math.hypot(
        b[0] - g0[0], b[1] - g0[1])
    return [0, 1] if d_direct <= d_swap else [1, 0]


def annotate(frame: np.ndarray, det: laser_detect.DualLaserDetection,
             subtitle: str = "", note: str = "") -> Image.Image:
    """Full frame + 2x zoom around the midpoint, with spot/midpoint marks."""
    base = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
    if not det.ok or det.midpoint_px is None:
        return base
    draw = ImageDraw.Draw(base)
    a, b = [s.centroid_px for s in det.spots]
    mid = det.midpoint_px
    for s in det.spots:
        cx, cy = s.centroid_px
        radius = max(16.0, math.sqrt(s.area_px / math.pi) * 2.2)
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
                     outline=(0, 255, 255), width=2)
    draw.line([a, mid], fill=(0, 255, 255), width=1)
    draw.line([b, mid], fill=(0, 255, 255), width=1)
    mx, my = mid
    draw.ellipse([mx - 12, my - 12, mx + 12, my + 12],
                 outline=(255, 230, 0), width=2)
    draw.line([mx - 22, my, mx + 22, my], fill=(255, 230, 0), width=2)
    draw.line([mx, my - 22, mx, my + 22], fill=(255, 230, 0), width=2)
    draw.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=(255, 230, 0))
    label_font = _font(16, bold=True)
    for i, s in enumerate(det.spots):
        cx, cy = s.centroid_px
        draw.text((cx - 6, cy - 30), "LR"[i], fill=(0, 255, 255),
                  font=label_font)
    draw.text((mx + 18, my + 16), "midpoint", fill=(255, 230, 0),
              font=label_font)

    # left panel: full annotated frame; right panel: 2x crop + numbers
    w, h = base.size
    header = 48
    margin = 20
    zoom_w = 520
    cw, ch = 260, 195
    canvas = Image.new("RGB", (w + margin * 2 + zoom_w,
                               max(h + header + 16, header + 2 * ch + 170)),
                       (12, 14, 18))
    cd = ImageDraw.Draw(canvas)
    cd.text((12, 10), "Dual finger-laser midpoint detection",
            fill=(235, 240, 245), font=_font(20, bold=True))
    cd.text((12, 31), subtitle, fill=(150, 170, 190), font=_font(13))
    canvas.paste(base, (0, header))

    x0 = int(round(min(max(mx - cw / 2, 0), max(w - cw, 0))))
    y0 = int(round(min(max(my - ch / 2, 0), max(h - ch, 0))))
    crop = base.crop((x0, y0, min(w, x0 + cw), min(h, y0 + ch)))
    zoom = crop.resize((int(crop.width * 2.0), int(crop.height * 2.0)),
                       Image.Resampling.NEAREST)
    zx, zy = w + margin, header
    canvas.paste(zoom, (zx, zy))
    cd.rectangle([zx, zy, zx + zoom.width, zy + zoom.height],
                 outline=(70, 85, 100), width=1)
    cd.text((zx, zy + zoom.height + 14), "2x crop centred on midpoint",
            fill=(150, 170, 190), font=_font(14))
    ty = zy + zoom.height + 44
    cd.text((zx, ty), f"laser L:  ({a[0]:.1f}, {a[1]:.1f}) px", fill=(0, 255, 255),
            font=_font(15))
    cd.text((zx, ty + 24), f"laser R:  ({b[0]:.1f}, {b[1]:.1f}) px",
            fill=(0, 255, 255), font=_font(15))
    cd.text((zx, ty + 52), f"midpoint: ({mid[0]:.1f}, {mid[1]:.1f}) px",
            fill=(255, 230, 0), font=_font(16, bold=True))
    if note:
        cd.text((zx, ty + 86), note, fill=(150, 170, 190), font=_font(13))
    return canvas


def simulate(gap_mm: float, out_dir: Path):
    env = ChessSimEnv(EnvConfig(appearance=AppearanceConfig(finger_lasers=True)))
    try:
        env.reset()
        m, d = env.model, env.data
        d.qpos[env._joint_qpos[:5]] = np.radians(RECOVERY_DEG)
        d.qpos[env._joint_qpos[5]] = gripper.gap_to_angle(gap_mm / 1000.0)
        gripper.seed_coupled(m, d, "so101:")
        import mujoco
        mujoco.mj_forward(m, d)
        frame = env.render(Camera.WRIST)
        h, w = frame.shape[:2]
        det = laser_detect.detect_dual_lasers(frame)
        report = {
            "schema": "dual-finger-laser-step1/1",
            "git_head": git_head(),
            "mode": "simulation",
            "camera": str(Camera.WRIST),
            "frame_size": [w, h],
            "recovery_joints_deg": list(RECOVERY_DEG),
            "gripper_gap_mm": gap_mm,
            "detection": det.to_dict(),
        }
        if det.ok:
            hits = finger_lasers.spot_targets(
                m, d, board_z=float(env.board.top))
            project = _projector(m, d, str(Camera.WRIST), w, h)
            gt_px = [project(p) for p in hits]
            gid = m.body("so101:gripper").id
            origin = np.asarray(d.xpos[gid], float)
            axis = -np.asarray(d.xmat[gid], float).reshape(3, 3)[:, 2]
            s = (float(env.board.top) - float(origin[2])) / float(axis[2])
            aim_world = origin + s * axis
            aim_px = project(aim_world)
            det_px = [sp.centroid_px for sp in det.spots]
            order = _nearest_pair(det_px, gt_px) or [0, 1]
            spot_errors = {
                order[i]: math.hypot(det_px[i][0] - gt_px[order[i]][0],
                                     det_px[i][1] - gt_px[order[i]][1])
                for i in range(2)}
            gt_mid = ((gt_px[0][0] + gt_px[1][0]) / 2.0,
                      (gt_px[0][1] + gt_px[1][1]) / 2.0)
            mid_err_gt = math.hypot(det.midpoint_px[0] - gt_mid[0],
                                    det.midpoint_px[1] - gt_mid[1])
            mid_err_axis = math.hypot(det.midpoint_px[0] - aim_px[0],
                                      det.midpoint_px[1] - aim_px[1])
            report.update({
                "gt_spot_px": {"left": list(gt_px[0]), "right": list(gt_px[1])},
                "gt_midpoint_px": list(gt_mid),
                "projected_axis_aim_px": list(aim_px),
                "spot_errors_px": {
                    "left_physical": spot_errors[0],
                    "right_physical": spot_errors[1],
                },
                "midpoint_error_vs_gt_px": mid_err_gt,
                "midpoint_error_vs_axis_px": mid_err_axis,
                "aim_world_mm": (aim_world * 1000.0).round(2).tolist(),
                "spot_world_mm": [(p * 1000.0).round(2).tolist() for p in hits],
            })
        out_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(out_dir / "wrist_raw.png")
        subtitle = (f"wrist camera {w}x{h} | gap {gap_mm:.1f} mm | "
                    f"detector: red laser mask, 8-conn clusters, merge "
                    f"{laser_detect.MERGE_PX:.0f} px")
        note = ""
        if det.ok:
            note = ("midpoint vs projected tool axis: "
                    f"{report['midpoint_error_vs_axis_px']:.2f} px | "
                    "vs GT spot midpoint: "
                    f"{report['midpoint_error_vs_gt_px']:.2f} px")
        annotated = annotate(frame, det, subtitle, note)
        annotated.save(out_dir / "annotated.png")
        if det.ok:
            report["midpoint_error_vs_axis_px"] = round(
                float(report["midpoint_error_vs_axis_px"]), 3)
            report["midpoint_error_vs_gt_px"] = round(
                float(report["midpoint_error_vs_gt_px"]), 3)
            report["spot_errors_px"] = {
                k: round(float(v), 3) for k, v in report["spot_errors_px"].items()}
        (out_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n")
        return report
    finally:
        env.close()


def from_image(path: Path, out_dir: Path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise SystemExit(f"cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    det = laser_detect.detect_dual_lasers(rgb)
    report = {"schema": "dual-finger-laser-step1/1", "git_head": git_head(),
              "mode": "image", "image": str(path),
              "detection": det.to_dict()}
    out_dir.mkdir(parents=True, exist_ok=True)
    annotate(rgb, det, f"source: {path.name}").save(
        out_dir / "annotated.png")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--gap-mm", type=float, default=DEFAULT_GAP_MM)
    ap.add_argument("--image", type=Path, default=None)
    args = ap.parse_args()
    if args.image is not None:
        report = from_image(args.image, args.out)
    else:
        report = simulate(args.gap_mm, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
