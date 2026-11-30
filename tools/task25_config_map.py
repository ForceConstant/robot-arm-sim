#!/usr/bin/env python3
"""#25 config map: consumers -> resolver -> committed profile, as one PNG.

    python tools/task25_config_map.py

Reads reports/task25_consumer_map.json and draws a readable 1100 px wide map for
a human reviewer: which subsystems read which values, what still bypasses and
why, and the profile identity every report carries.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "reports" / "task25_consumer_map.json"
OUT = ROOT / "reports" / "task25_config_map.png"

W = 1100
PAD = 28
INK = (20, 22, 26)
MUTED = (96, 102, 112)
LINE = (208, 212, 218)
GREEN = (22, 120, 74)
AMBER = (160, 96, 8)
BLUE = (28, 78, 150)
GREY = (238, 240, 243)
WHITE = (255, 255, 255)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def wrap(draw, text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=fnt) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def section(draw, y, title, entries, colour, fnt_b, fnt, note=None):
    draw.rectangle([PAD, y, W - PAD, y + 34], fill=colour)
    draw.text((PAD + 12, y + 8), title, font=fnt_b, fill=WHITE)
    y += 42
    for ident, text in entries:
        draw.text((PAD + 12, y), ident, font=fnt_b, fill=INK)
        lines = wrap(draw, text, fnt, W - PAD - 130)
        for i, line in enumerate(lines):
            draw.text((PAD + 120, y + i * 18), line, font=fnt, fill=INK)
        y += max(20, 18 * len(lines)) + 6
    if note:
        lines = wrap(draw, note, fnt, W - 2 * PAD - 24)
        for i, line in enumerate(lines):
            draw.text((PAD + 12, y + i * 18), line, font=fnt, fill=MUTED)
        y += 18 * len(lines) + 6
    return y + 8


def main() -> int:
    doc = json.loads(MAP.read_text())
    stamp = json.loads((ROOT / "rig_profile" / "static.manifest.json").read_text())
    profile = json.loads((ROOT / "rig_profile" / "static.json").read_text())

    fnt_b = font(15, bold=True)
    fnt = font(13)
    fnt_s = font(12)
    fnt_h = font(26, bold=True)

    # measure first, draw second
    routed = [e for e in doc["entries"] if e["status"] == "routed"]
    bypass = [e for e in doc["entries"] if e["status"] == "bypass"]
    session = [e for e in doc["entries"] if e["status"] == "session"]

    groups: dict[str, list] = {}
    for e in routed:
        groups.setdefault(e["file"].split("/")[0], []).append(
            (e["id"], f"{e['reads']}  ({e['file']}:{e['line']})"))

    # draw on a tall canvas and crop: PIL pads a crop beyond the canvas
    # with black, which silently produced a black map the first time.
    img = Image.new("RGB", (W, 4000), WHITE)
    draw = ImageDraw.Draw(img)
    y = PAD
    draw.text((PAD, y), "Chess arm #25 - one resolver for every rig consumer",
              font=fnt_h, fill=INK)
    y += 40
    for line in wrap(draw, "Every static calibration value is declared once in "
                           "rig_profile/static.json (SHA-256 manifest) and read through "
                           "chess_sim.rig. live/rig_profile.py enforces it and refuses on "
                           "disagreement. Session values are recorded, never enforced.",
                     fnt, W - 2 * PAD):
        draw.text((PAD, y), line, font=fnt, fill=MUTED)
        y += 19
    y += 12

    # the resolver spine
    draw.rounded_rectangle([PAD, y, W - PAD, y + 76], radius=10, outline=BLUE, width=2,
                           fill=(246, 249, 255))
    draw.text((PAD + 16, y + 10), "chess_sim.rig  (accessor)   +   live/rig_profile.py  (enforcer)",
              font=fnt_b, fill=BLUE)
    draw.text((PAD + 16, y + 34),
              f"profile {profile['name']} rev {profile['revision']}   "
              f"sha256 {stamp['canonical_sha256'][:32]}...",
              font=fnt_s, fill=INK)
    draw.text((PAD + 16, y + 54),
              f"{doc['total']} consumers mapped - {len(routed)} routed - "
              f"{len(bypass)} bypass (named) - {len(session)} session (record-only)",
              font=fnt_s, fill=MUTED)
    y += 92

    draw.text((PAD, y), "ROUTED - cannot invent a value", font=fnt_b, fill=INK)
    y += 26
    for base in sorted(groups):
        y = section(draw, y, base, groups[base], GREEN, fnt_b, fnt_s)

    y = section(draw, y, "BYPASS - named findings, not silent defaults",
                [(e["id"], f"{e['reads']}  -  {e['note'].split(':')[0]}") for e in bypass],
                AMBER, fnt_b, fnt_s,
                note="Each bypass is a deliberate, recorded trade-off: routing it would "
                     "change a rendered pixel or a published receipt. Listed for #29.")

    y = section(draw, y, "SESSION - recorded in the run header, never enforced",
                [(e["id"], e["reads"]) for e in session], GREY, fnt_b, fnt_s,
                note="Board pose, wrist zero, home/recovery pose and per-run measurements.")

    draw.text((PAD, y + 4), "Generated by tools/task25_config_map.py from "
                            "reports/task25_consumer_map.json", font=fnt_s, fill=MUTED)
    y += 34

    img = img.crop((0, 0, W, y))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)} {img.size[0]}x{img.size[1]} "
          f"{OUT.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
