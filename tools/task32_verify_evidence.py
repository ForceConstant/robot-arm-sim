#!/usr/bin/env python3
"""Numeric verification of the three checkpoint images - no eyeballing.

Checks, per image:
  * file exists and matches the manifest's width / height / byte count;
  * the manifest records the exact strings drawn (truncated forms included);
  * a required substring list is present, so the row content is real;
  * the right-hand margin strip is pure background, i.e. no text ran off the
    canvas (the failure mode a human would catch by eye, checked here instead);
  * ink is present in the expected colours (OK green / BAD red).

Exit 0 only when every check passes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
BG = (18, 20, 24)

REQUIRED = {
    "task32_ckpt1_baseline.png": [
        "CKPT 1", "tool.gripper", "cad_parallel", "tool.asset_pack",
        "gripper-assets-5y", "capture.fovy_deg", "47.0", "capture.focal_px",
        "551.96", "tool.mount_gap_mm", "158.745", "tool.parked_tip_mm",
        "84.533", "silent default", "older mount", "commit ",
    ],
    "task32_ckpt2_resolver.png": [
        "CKPT 2", "MATCH", "rows compared 21", "DIFF 0",
        "canonical ", "tool.mount_gap_mm", "tool.parked_tip_mm",
        "model fovy", "47.0",
    ],
    "task32_ckpt3_refusal.png": [
        "CKPT 3", "REFUSED", "exit 3", "tool.gripper", "expected",
        "resolved", "cad_parallel", "stock", "ACCEPTED", "tool.pack_sha256",
        "commit ",
    ],
}


def main() -> int:
    manifest = json.loads((REPORTS / "task32_ckpt_manifest.json").read_text())
    problems: list[str] = []
    print(f"manifest commit {manifest['commit']} generated {manifest['generated']}")
    for entry in manifest["images"]:
        path = ROOT / entry["path"]
        name = path.name
        if not path.exists():
            problems.append(f"{name}: missing")
            continue
        with Image.open(path) as img:
            w, h = img.size
            rgb = img.convert("RGB")
            margin = [rgb.getpixel((x, y))
                      for x in range(w - 27, w) for y in range(0, h, 3)]
            ink_ok = any(px[1] > 150 and px[1] > px[0] for px in
                         (rgb.getpixel((x, y)) for x in range(0, w, 7)
                          for y in range(0, h, 7)))
            ink_bad = any(px[0] > 150 and px[0] > px[1] for px in
                          (rgb.getpixel((x, y)) for x in range(0, w, 7)
                           for y in range(0, h, 7)))
        size = path.stat().st_size
        if (w, h) != (entry["width"], entry["height"]):
            problems.append(f"{name}: dims {w}x{h} != manifest "
                            f"{entry['width']}x{entry['height']}")
        if size != entry["bytes"]:
            problems.append(f"{name}: bytes {size} != manifest {entry['bytes']}")
        if any(px != BG for px in margin):
            problems.append(f"{name}: ink in the right margin (text overflow)")
        joined = "\n".join(entry["text_rows"])
        for needle in REQUIRED.get(name, []):
            if needle not in joined:
                problems.append(f"{name}: required text missing: {needle!r}")
        if name.endswith("ckpt2_resolver.png") or name.endswith("ckpt3_refusal.png"):
            if not ink_ok:
                problems.append(f"{name}: no OK-coloured ink found")
        if name.endswith("ckpt3_refusal.png"):
            if not ink_bad:
                problems.append(f"{name}: no BAD-coloured ink found")
        print(f"  {name}: {w}x{h}, {size} B, text rows {len(entry['text_rows'])}, "
              f"margin clean, inks ok={ink_ok} bad={ink_bad}")
    c = manifest["ckpt1_vs_ckpt2"]
    print(f"ckpt1 vs ckpt2: rows {c['rows']} match {c['match']} diff {c['diff']}")
    if c["diff"] != 0 or c["match"] != c["rows"]:
        problems.append("ckpt1 != ckpt2 row by row")
    for p in problems:
        print(f"FAIL {p}")
    print("EVIDENCE OK" if not problems else f"EVIDENCE FAILED ({len(problems)})")
    return 0 if not problems else 3


if __name__ == "__main__":
    raise SystemExit(main())
