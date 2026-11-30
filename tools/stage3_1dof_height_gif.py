#!/usr/bin/env python3
"""Build the Stage 3 progress GIF from the sweep receipt.

One frame per target square in sweep order (scene, then square), each already
annotated by the sweep with the square, scene, piece, target grasp height, point
counts, per-method errors and the FK error; then a summary frame with the gate
verdicts and the p50/p95/max table.  Frames are assembled directly with Pillow
and the result is measured with ffprobe, never eyeballed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
WIDTH = 480
FRAME_MS = 700


def load_font(size: int):
    for candidate in ("/usr/share/fonts/TTF/DejaVuSansMono.ttf",
                      "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def summary_frame(document: dict, height: int) -> Image.Image:
    image = Image.new("RGB", (WIDTH, height), (12, 12, 14))
    draw = ImageDraw.Draw(image)
    font = load_font(13)
    small = load_font(11)
    y = 8
    lines = [("Stage 3 - 1-DOF board height, simulation", (255, 235, 120)),
             ("BC-250 / CachyOS - 20 squares x 2 scenes - no arm motion", (170, 170, 170)),
             ("", (0, 0, 0))]
    for text, colour in lines:
        draw.text((8, y), text, fill=colour, font=font if colour == (255, 235, 120) else small)
        y += 17
    y += 4
    header = f'{"scene":5s} {"method":6s} {"n":>3s} {"p50":>7s} {"p95":>8s} {"max":>8s} gate'
    draw.text((8, y), header, fill=(200, 200, 200), font=small)
    y += 15
    for scene in ("full", "empty"):
        summary = document["summaries"][scene]
        for method in ("A", "B", "C", "D", "D3", "FK"):
            stats = summary[method]["stats"]
            gate = summary[method].get("gate_height_accuracy", "?")
            if stats["n"] == 0:
                row = f'{scene:5s} {method:6s} {0:3d} {"-":>7s} {"-":>8s} {"-":>8s} {gate}'
            else:
                row = (f'{scene:5s} {method:6s} {stats["n"]:3d} {stats["p50"]:7.2f} '
                       f'{stats["p95"]:8.2f} {stats["max"]:8.2f} {gate}')
            colour = (120, 240, 120) if gate == "pass" else (240, 140, 140)
            draw.text((8, y), row, fill=colour if method != "FK" else (200, 200, 200), font=small)
            y += 14
        y += 4
    y += 4
    notes = [
        "gate: p50<=1.0, p95<=2.0, max<=3.0 mm vs sim ground truth",
        "A >=2 markers   B single marker   C charuco corners",
        "D 1-DOF cached plane   D3 3-DOF re-solve   FK sim kinematic",
        "",
        "coverage failures (mm not produced):",
    ]
    for text in notes:
        draw.text((8, y), text, fill=(160, 160, 160), font=small)
        y += 13
    for scene in ("full", "empty"):
        summary = document["summaries"][scene]
        for method in ("A", "B", "C", "D"):
            fails = summary[method].get("failures") or []
            draw.text((8, y), f'  {scene:5s} {method:2s} {len(fails):2d} {", ".join(fails)[:70]}',
                      fill=(200, 170, 140), font=small)
            y += 13
    y += 4
    draw.text((8, y), "a1/h8/b8 (full): one marker, wrong planar branch - 177-295 mm",
              fill=(240, 140, 140), font=small)
    y += 13
    draw.text((8, y), "h1/a8/g8 (full): no board point detectable at all",
              fill=(240, 140, 140), font=small)
    return image


def main(argv: list[str]) -> int:
    receipt = Path(argv[1]) if len(argv) > 1 else ROOT / "reports" / "stage3_1dof_height_20261130.json"
    out = Path(argv[2]) if len(argv) > 2 else ROOT / "reports" / "stage3_1dof_height_sweep.gif"
    document = json.loads(receipt.read_text())

    frames = []
    missing = []
    for record in document["records"]:
        png = record.get("png")
        if not png or not Path(png).exists():
            missing.append((record["scene"], record["square"]))
            continue
        image = Image.open(png).convert("RGB")
        scale = WIDTH / image.width
        frames.append(image.resize((WIDTH, max(1, int(round(image.height * scale)))),
                                   Image.LANCZOS))
    if not frames:
        print("no frames found", file=sys.stderr)
        return 1
    height = max(f.height for f in frames)
    canvas = [Image.new("RGB", (WIDTH, height), (12, 12, 14)) for _ in frames]
    for box, frame in zip(canvas, frames):
        box.paste(frame, (0, 0))
    canvas.append(summary_frame(document, height))

    durations = [FRAME_MS] * (len(canvas) - 1) + [4000]
    canvas[0].save(out, save_all=True, append_images=canvas[1:], duration=durations,
                   loop=0, optimize=True, disposal=2)
    size = out.stat().st_size
    print(f"wrote {out} ({size/1024/1024:.2f} MB) frames={len(canvas)} "
          f"size={canvas[0].width}x{canvas[0].height} missing_png={missing}")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-count_frames", "-show_entries",
                            "stream=nb_read_frames,width,height,codec_name,avg_frame_rate",
                            "-of", "default=noprint_wrappers=1", str(out)],
                           capture_output=True, text=True)
    print(probe.stdout.strip() or probe.stderr.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
