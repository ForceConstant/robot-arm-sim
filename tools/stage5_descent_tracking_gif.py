"""Stage 5 - checkpoint GIFs and the summary cards.

Each GIF is written at its checkpoint (ckpt1 straight after Phase A, ckpt2
straight after Phase B) so a failed Phase B can never cost the Phase A evidence.
Frames come from different sources (annotated renders, summary cards), so each
is letterboxed onto one canvas in Python before ffmpeg sees it - ffmpeg's image2
reader silently truncates a sequence when the frame size changes mid-stream.

GIFs are capped at ``MAX_BYTES``: if the full frame list is too big the builder
drops every second frame and retries, and reports what it actually encoded.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 4_000_000


def _text(img, s, x, y, scale=0.5, colour=(235, 235, 235), thick=1):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def card_a(gates: dict, squares: list[str], width=900, height=460):
    img = np.zeros((height, width, 3), np.uint8)
    a1, a2, a3, a4 = (gates.get("A1_coverage", {}), gates.get("A2_accuracy", {}),
                      gates.get("A3_grasp_band", {}), gates.get("A4_no_index_slip", {}))
    st = a2.get("stats", {})
    _text(img, "Stage 5  Phase A - open-loop descent, full board, clean + C270", 18, 34, 0.62,
          (255, 255, 255), 2)
    y = 70
    rows = [
        (f"A1 coverage   {a1.get('n_steps_measured')} estimates, {a1.get('n_failures')} missing",
         a1.get("pass")),
        (f"A2 accuracy   p50 {st.get('p50')}  p95 {st.get('p95')}  max {st.get('max')} mm"
         f"   (gate p95<=2.0, max<=4.0)", a2.get("pass")),
        (f"A3 grasp band final step within 3.0 mm on every square", a3.get("pass")),
        (f"A4 pitch      monotonic {all(v.get('monotonic') for v in a4.get('sequences', {}).values())}"
         f"   index slips {sum(v.get('n_slips', 0) for v in a4.get('sequences', {}).values())}",
         a4.get("pass")),
    ]
    for line, ok in rows:
        colour = (0, 235, 0) if ok else (0, 0, 255)
        _text(img, ("PASS " if ok else "FAIL ") + line, 18, y, 0.52, colour)
        y += 30
    y += 8
    _text(img, "final (pickup-height) step, per square:  truth  est  error mm", 18, y, 0.5,
          (200, 200, 200))
    y += 26
    final = {(r["square"], r["pass"]): r for r in a3.get("final_steps", [])}
    for sq in squares:
        for ps in ("clean", "distorted"):
            r = final.get((sq, ps))
            if r is None:
                continue
            e = r.get("error_mm")
            est = r.get("h_tip_mm")
            s = (f"{sq}/{ps:<9}  truth {r.get('truth_tip_mm'):6.1f}  "
                 f"est {'--' if est is None else format(est, '6.1f')}  "
                 f"err {'--' if e is None else f'{e:+5.2f}'}")
            _text(img, s, 18, y, 0.46, (230, 230, 230))
            y += 20
    _text(img, f"verdict: {gates.get('verdict', '?').upper()}", 18, height - 18, 0.6,
          (0, 235, 0) if gates.get("verdict") == "pass" else (0, 0, 255), 2)
    return img


def card_b(gates: dict, squares: list[str], width=900, height=470):
    img = np.zeros((height, width, 3), np.uint8)
    b5, b6 = gates.get("B5_landing", {}), gates.get("B6_no_under_drive", {})
    _text(img, "Stage 5  Phase B - closed loop on the MEASURED height", 18, 34, 0.62,
          (255, 255, 255), 2)
    _text(img, "square  piece   target  TRUE landing  error mm   stop reason        steps",
          18, 68, 0.48, (200, 200, 200))
    y = 92
    for r in b5.get("per_square", []):
        e = r["landing_error_mm"]
        colour = (0, 235, 0) if (e is not None and abs(e) <= 1.5) else (0, 165, 255)
        s = (f"{r['square']:<4} {(r.get('piece') or 'empty'):<7} {r['target_mm']:6.1f}  "
             f"{r['landing_true_tip_mm']:8.1f}      {'--' if e is None else f'{e:+6.2f}'}   "
             f"{r['stop_reason']:<26} {r['n_rendered']}")
        _text(img, s, 18, y, 0.46, colour)
        y += 24
    y += 10
    _text(img, f"B5 landing: {b5.get('n_within_1p5')}/{b5.get('n_squares')} within +/-1.5 mm, "
               f"worst {b5.get('worst_abs_mm')} mm  -> {'PASS' if b5.get('pass') else 'FAIL'}",
          18, y, 0.5, (0, 235, 0) if b5.get("pass") else (0, 0, 255))
    y += 26
    _text(img, f"B6 under-drive: max below target {max([r['min_cmd_below_target_mm'] or 0 for r in b5.get('per_square', [])] or [0]):.2f} mm "
               f"(allowed 2.0), aborts {len(b6.get('aborts', []))}  -> "
               f"{'PASS' if b6.get('pass') else 'FAIL'}",
          18, y, 0.5, (0, 235, 0) if b6.get("pass") else (0, 0, 255))
    _text(img, f"verdict: {gates.get('verdict', '?').upper()}", 18, height - 18, 0.6,
          (0, 235, 0) if gates.get("verdict") == "pass" else (0, 0, 255), 2)
    return img


def _letterbox(img, width, height):
    ih, iw = img.shape[:2]
    s = min(width / iw, height / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), np.uint8)
    y = (height - nh) // 2
    x = (width - nw) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def _encode(frames, out, fps, width, height, hold_last):
    with tempfile.TemporaryDirectory(dir=str(ROOT / "reports")) as tmp:
        n = 0
        last = None
        for img in frames:
            n += 1
            last = _letterbox(img, width, height)
            cv2.imwrite(f"{tmp}/{n:04d}.png", last)
        for _ in range(max(1, int(hold_last))):
            n += 1
            cv2.imwrite(f"{tmp}/{n:04d}.png", last)
        vf = ("split[p][o];[p]palettegen=stats_mode=diff[pal];"
              "[o][pal]paletteuse=dither=bayer")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                        "-i", f"{tmp}/%04d.png", "-vf", vf, "-loop", "0", str(out)],
                       check=True)


def build_gif(paths, out, fps=2, width=440, height=372, hold_last=2,
              max_bytes=MAX_BYTES) -> dict:
    """Encode PNG paths to a GIF, dropping frames until it fits ``max_bytes``."""
    out = Path(out)
    imgs = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            imgs.append(img)
    if not imgs:
        raise FileNotFoundError(f"no readable frames for {out}")
    keep = 1
    for _ in range(6):
        subset = imgs[::keep] if keep > 1 else imgs
        if subset[-1] is not imgs[-1]:
            subset = subset + [imgs[-1]]
        _encode(subset, out, fps, width, height, hold_last)
        size = out.stat().st_size
        if size <= max_bytes:
            return {"path": str(out), "bytes": size, "n_frames": len(subset),
                    "dropped_every": keep, "fps": fps, "canvas": [width, height]}
        keep += 1
    return {"path": str(out), "bytes": out.stat().st_size, "n_frames": len(subset),
            "dropped_every": keep, "fps": fps, "canvas": [width, height],
            "warning": f"still above {max_bytes} bytes"}
