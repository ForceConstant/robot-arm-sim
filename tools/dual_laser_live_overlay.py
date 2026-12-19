#!/usr/bin/env python3
"""Overlay the two live finger-laser blooms and their midpoint on a capture.

Live laser light blooms on the speckled printed face at normal exposure, so a
plain connected-component spot detector splits the glare incorrectly.  This
takes the red-dominant mask, clusters its pixels into two lobes with a weighted
2-means (weight = red excess), and reports each lobe centroid plus the midpoint.
A same-frame marker homography maps the three points to board millimetres.

    .venv/bin/python tools/dual_laser_live_overlay.py \
        --capture live/captures/<stamp>_dual_laser_aim \
        --out reports/dual_finger_lasers_20261219/live_aim_<stamp>.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from chess_sim.charuco_face import corners_mm  # noqa: E402

FONTS = ("/usr/share/fonts/TTF/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT_BOLD = ("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def font(size: int, bold: bool = False):
    for p in (FONT_BOLD if bold else FONTS):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def detect_bloom_spots(rgb: np.ndarray) -> dict:
    rgb = np.asarray(rgb, dtype=np.float32)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    base = (((R - G) > 45.0) & (G < 150.0)
            & ((B > G * 0.9) | ((R - G) > 60.0)))
    # Red hue band (rejects warm wood as in chess_sim.laser_detect).
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    delta = mx - mn
    safe = np.where(delta > 0, delta, 1.0)
    rc, gc, bc = (mx - R) / safe, (mx - G) / safe, (mx - B) / safe
    hue = np.where(mx == R, np.mod(bc - gc, 6.0),
                   np.where(mx == G, 2.0 + rc - bc, 4.0 + gc - rc)) * 60.0
    mask = base & (delta > 0) & ((hue <= 25.0) | (hue >= 335.0))
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        raise RuntimeError(f"only {len(xs)} red laser pixels")
    # The bloom is large; weight by red excess so the hottest pixels pull the
    # centroid, then split into the two vertical lobes with weighted 2-means.
    w = np.clip((R - G) - 30.0, 0.0, None)[ys, xs].astype(np.float64) + 1e-6
    pts = np.column_stack([xs, ys]).astype(np.float64)
    y_mid = np.median(ys)
    c = np.array([[xs[ys < y_mid].mean(), ys[ys < y_mid].mean()],
                  [xs[ys >= y_mid].mean(), ys[ys >= y_mid].mean()]], float)
    for _ in range(100):
        d2 = ((pts[:, None, :] - c[None, :, :]) ** 2).sum(2)
        lab = d2.argmin(1)
        new = []
        for k in (0, 1):
            sel = lab == k
            wk = w[sel]
            new.append((pts[sel] * wk[:, None]).sum(0) / wk.sum())
        new = np.asarray(new)
        if np.max(np.abs(new - c)) < 1e-4:
            c = new
            break
        c = new
    order = np.argsort(c[:, 1])
    c = c[order]
    counts = [int((lab == k).sum()) for k in order]
    return {"centers_px": [[round(float(x), 2), round(float(y), 2)] for x, y in c],
            "counts": counts, "mask_px": int(mask.sum())}


def board_homography(record: dict) -> np.ndarray:
    obj, img = [], []
    for m in record.get("markers", []):
        try:
            obj.append(np.asarray(corners_mm(int(m["id"])), float))
            img.append(np.asarray(m["corners"], float))
        except (KeyError, ValueError, TypeError):
            continue
    if len(obj) < 2:
        raise RuntimeError("need >=2 board markers for homography")
    H, _ = cv2.findHomography(np.vstack(obj), np.vstack(img), 0)
    return H


def to_board(H: np.ndarray, px) -> tuple[float, float]:
    v = np.linalg.inv(H) @ np.array([float(px[0]), float(px[1]), 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def annotate(frame: np.ndarray, centers, midpoint, board_mid, subtitle: str) -> Image.Image:
    base = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
    dr = ImageDraw.Draw(base)
    c0, c1 = centers
    # glow outlines
    for i, (cx, cy) in enumerate((c0, c1)):
        r = 46 if i == 0 else 55
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(0, 255, 255), width=2)
        dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(0, 255, 255))
    dr.line([tuple(c0), tuple(midpoint)], fill=(0, 255, 255), width=2)
    dr.line([tuple(c1), tuple(midpoint)], fill=(0, 255, 255), width=2)
    mx, my = midpoint
    dr.ellipse([mx - 14, my - 14, mx + 14, my + 14], outline=(255, 230, 0), width=3)
    dr.line([mx - 26, my, mx + 26, my], fill=(255, 230, 0), width=3)
    dr.line([mx, my - 26, mx, my + 26], fill=(255, 230, 0), width=3)
    dr.ellipse([mx - 4, my - 4, mx + 4, my + 4], fill=(255, 230, 0))
    lab = font(15, bold=True)
    for i, (cx, cy) in enumerate((c0, c1)):
        text = f"laser {i + 1}"
        x, y = cx - 24, cy - (58 if i == 0 else 70)
        bbox = dr.textbbox((x, y), text, font=lab)
        dr.rectangle([bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2], fill=(5, 8, 12))
        dr.text((x, y), text, fill=(0, 255, 255), font=lab)
    aim_text = f"AIM midpoint ({mx:.1f}, {my:.1f}) px"
    ax, ay = mx + 24, my + 18
    bbox = dr.textbbox((ax, ay), aim_text, font=lab)
    dr.rectangle([bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2], fill=(5, 8, 12))
    dr.text((ax, ay), aim_text, fill=(255, 230, 0), font=lab)

    # composite: full frame left, 1.5x left-region crop right + numbers
    w, h = base.size
    crop = (0, 100, 220, 420)
    zoom = base.crop(crop).resize((330, 480), Image.Resampling.LANCZOS)
    header, margin = 50, 20
    canvas = Image.new("RGB", (w + margin * 2 + 330, 64 + 480 + 96), (12, 14, 18))
    cd = ImageDraw.Draw(canvas)
    cd.text((12, 9), "Live wrist camera — dual finger-laser aim point",
            fill=(235, 240, 245), font=font(20, bold=True))
    cd.text((12, 31), subtitle, fill=(150, 170, 190), font=font(13))
    canvas.paste(base, (0, header))
    canvas.paste(zoom, (w + margin, header))
    zx = w + margin
    ty = header + 480 + 10
    rows = [
        (f"laser 1: ({c0[0]:.1f}, {c0[1]:.1f}) px", (0, 255, 255)),
        (f"laser 2: ({c1[0]:.1f}, {c1[1]:.1f}) px", (0, 255, 255)),
        (f"midpoint: ({mx:.1f}, {my:.1f}) px", (255, 230, 0)),
        (f"board: ({board_mid[0]:.1f}, {board_mid[1]:.1f}) mm", (255, 230, 0)),
    ]
    for i, (line, col) in enumerate(rows):
        cd.text((zx, ty + i * 21), line, fill=col, font=font(14))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", required=True,
                    help="path without extension to the capture .jpg/.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    stem = Path(args.capture)
    jpg = stem.with_suffix(".jpg") if stem.suffix not in (".jpg", ".json") else stem
    if jpg.suffix == ".json":
        jpg = jpg.with_suffix(".jpg")
    rec = json.loads(jpg.with_suffix(".json").read_text())
    rgb = cv2.cvtColor(cv2.imread(str(jpg)), cv2.COLOR_BGR2RGB)
    det = detect_bloom_spots(rgb)
    centers = det["centers_px"]
    midpoint = [round((centers[0][0] + centers[1][0]) / 2.0, 2),
                round((centers[0][1] + centers[1][1]) / 2.0, 2)]
    H = board_homography(rec)
    board_spots = [to_board(H, p) for p in centers]
    board_mid = to_board(H, midpoint)
    joints = rec.get("state_joints_deg") or rec.get("joints_deg") or {}
    subtitle = (f"{jpg.name} | {time_str(rec)} | markers "
                f"{[m.get('id') for m in rec.get('markers', [])]} | "
                f"gripper {joints.get('gripper', float('nan')):.2f} deg")
    out = annotate(rgb, centers, midpoint, board_mid, subtitle)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    result = {
        "schema": "dual-finger-laser-live-overlay/1",
        "capture": str(jpg),
        "detection": det,
        "midpoint_px": midpoint,
        "board_spots_mm": [[round(a, 2), round(b, 2)] for a, b in board_spots],
        "board_midpoint_mm": [round(board_mid[0], 2), round(board_mid[1], 2)],
        "markers": [m.get("id") for m in rec.get("markers", [])],
        "joints_deg": joints,
        "annotated": str(out_path),
    }
    out_path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def time_str(rec: dict) -> str:
    return "live capture"


if __name__ == "__main__":
    main()
