#!/usr/bin/env python3
"""Capture the live console MJPEG stream in a separate process.

Writes every recieved frame as a JPEG (in order) plus a small JSON manifest
with frame count and measured wall-clock fps.  Kept as its own process so the
main grasp script can move the arm while OpenCV's HTTP reader blocks.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="http://127.0.0.1:8081")
    ap.add_argument("--frames-dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--stop-file", required=True, type=Path)
    args = ap.parse_args()
    args.frames_dir.mkdir(parents=True, exist_ok=True)
    if args.stop_file.exists():
        args.stop_file.unlink()
    cap = cv2.VideoCapture(args.console + "/stream")
    frames = 0
    t_first = t_last = None
    if cap.isOpened():
        while not args.stop_file.exists():
            ok, img = cap.read()
            if not ok or img is None:
                break
            now = time.time()
            if t_first is None:
                t_first = now
            t_last = now
            cv2.imwrite(str(args.frames_dir / f"f{frames:05d}.jpg"), img)
            frames += 1
        cap.release()
    elapsed = (t_last - t_first) if (t_first and t_last) else 0.0
    fps = (frames / elapsed) if frames > 1 and elapsed > 0 else 4.0
    args.manifest.write_text(json.dumps({
        "frames": frames, "fps": round(float(fps), 3),
        "elapsed_s": round(float(elapsed), 3),
    }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
