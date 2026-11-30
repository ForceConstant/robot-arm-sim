"""Build the three Stage-4 checkpoint GIFs from annotated frames.

Run on the BC-250 (ffmpeg lives there).  Each GIF is small, self-contained and
verified with ffprobe by the caller.  Frames are assembled in the order given;
UV ordering is preserved by copying to numbered files first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SQUARE_ORDER = ["a1", "h1", "a8", "h8", "a4", "h5", "d1", "e8",
                "d4", "e4", "d5", "e5", "b1", "f1", "a2", "c2", "e2",
                "b2", "d2", "f2", "g1", "b8", "g8"]


def summary_frame(summary: dict, width=900, height=420):
    img = np.zeros((height, width, 3), np.uint8)
    st = summary["stats"]
    lines = [
        f"Stage 4 lattice metrology - {summary['scene']} / {summary['pass']}",
        f"n estimates {st['n']}/{summary['n_squares']}   coverage_ok {summary['coverage_ok']}",
        f"height error mm  p50 {st['p50']}   p95 {st['p95']}   max {st['max']}",
        f"gate (p50<=1.0, p95<=2.0, max<=3.0): {summary['gate_height_accuracy']}",
        f"naive baseline   p50 {summary['naive']['stats']['p50']}   "
        f"max {summary['naive']['stats']['max']}   (n {summary['naive']['n']})",
        "failures: " + (", ".join(f"{f['square']}({f['reason']})"
                                  for f in summary["failures"]) or "none"),
    ]
    y = 40
    for i, line in enumerate(lines):
        colour = (0, 255, 0) if i == 3 and summary["gate_height_accuracy"] == "pass" else \
                 ((0, 0, 255) if i == 3 else (235, 235, 235))
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7 if i == 0 else 0.55, colour, 2 if i == 0 else 1, cv2.LINE_AA)
        y += 34 if i == 0 else 26
    # per-square error strip
    y += 10
    cv2.putText(img, "per-square tip error (mm):", (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (200, 200, 200), 1, cv2.LINE_AA)
    y += 22
    row = []
    for ps in summary["per_square"]:
        e = ps.get("error_mm")
        row.append(f"{ps['square']}:{'--' if e is None else round(e, 1)}")
        if len(row) == 8:
            cv2.putText(img, "  ".join(row), (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (235, 235, 235), 1, cv2.LINE_AA)
            y += 22; row = []
    if row:
        cv2.putText(img, "  ".join(row), (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (235, 235, 235), 1, cv2.LINE_AA)
    return img


def _letterbox(path, width, height):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    ih, iw = img.shape[:2]
    s = min(width / iw, height / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), np.uint8)
    y = (height - nh) // 2
    x = (width - nw) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def build_gif(paths, out, fps=1, width=480, height=360, hold_last=2):
    """Encode PNG paths (in order) to a GIF via ffmpeg.

    Every frame is letterboxed to one canvas in Python first: the annotated
    frames, wide summary card and side-by-side before/after frames have
    different source dimensions, and ffmpeg's image2 reader silently truncates
    on a mid-sequence size change.
    """
    with tempfile.TemporaryDirectory(dir=str(ROOT / "reports")) as tmp:
        n = 0
        last = None
        for p in paths:
            n += 1
            last = _letterbox(p, width, height)
            cv2.imwrite(f"{tmp}/{n:04d}.png", last)
        for _ in range(max(1, int(hold_last))):
            n += 1
            cv2.imwrite(f"{tmp}/{n:04d}.png", last)
        vf = ("split[p][o];[p]palettegen=stats_mode=diff[pal];"
              "[o][pal]paletteuse=dither=bayer")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", f"{tmp}/%04d.png", "-vf", vf, "-loop", "0", str(out)]
        subprocess.run(cmd, check=True)
    return out



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=("ckpt1", "ckpt2", "ckpt3"), required=True)
    ap.add_argument("--framedir", required=True)
    ap.add_argument("--json", default=str(ROOT / "reports" / "stage4_grid_metrology_20261130.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--squares", default=None, help="comma subset order for ckpt1")
    args = ap.parse_args()
    fdir = Path(args.framedir)
    tmp_summary = Path(args.framedir) / "_summary.png"

    def ordered(files):
        table = {p.name: p for p in files}
        out = []
        for sq in (args.squares.split(",") if args.squares else SQUARE_ORDER):
            nm = f"stage4_clean_full_{sq}.png" if args.which == "ckpt2" else \
                 f"stage4_distorted_full_{sq}.png"
            if nm in table:
                out.append(table[nm])
        return out

    if args.which == "ckpt1":
        files = [fdir / f"stage4_clean_full_{sq}.png"
                 for sq in (args.squares.split(",") if args.squares else
                            ["h1", "a8", "b2", "g8", "d4"])]
        files = [f for f in files if f.exists()]
        build_gif(files, args.out)
    elif args.which == "ckpt2":
        doc = json.loads(Path(args.json).read_text())
        summ = next(s for s in doc["summaries"]
                    if s["scene"] == "full" and s["pass"] == "clean")
        cv2.imwrite(str(tmp_summary), summary_frame(summ))
        files = ordered(list(fdir.glob("stage4_clean_full_*.png"))) + [tmp_summary]

        build_gif(files, args.out)
    else:
        doc = json.loads(Path(args.json).read_text())
        summ = next(s for s in doc["summaries"]
                    if s["scene"] == "full" and s["pass"] == "distorted")
        cv2.imwrite(str(tmp_summary), summary_frame(summ))
        files = []
        for sq in SQUARE_ORDER:
            ba = fdir / f"stage4_beforeafter_full_{sq}.png"
            if ba.exists():
                files.append(ba)
        files += ordered(list(fdir.glob("stage4_distorted_full_*.png")))

        files.append(tmp_summary)
        build_gif(files, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
