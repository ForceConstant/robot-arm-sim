#!/usr/bin/env python3
"""Render the three task-32 checkpoints as PNGs (text on dark, 1100 px wide).

    python tools/task32_rig_evidence.py

Reads only receipts already on disk:

    reports/task32_ckpt1_service.json       effective config under the service env
    reports/task32_ckpt1_launcher_old.json  what the old launcher resolved
    reports/task32_ckpt1_old_mount.json     cad_parallel + older pack (the trap)
    reports/task32_rig_header_deep.json     resolver header, deep pass
    reports/task32_rig_refusal_stock.json   resolver header, stock fallback

and writes

    reports/task32_ckpt1_baseline.png
    reports/task32_ckpt2_resolver.png
    reports/task32_ckpt3_refusal.png
    reports/task32_ckpt_manifest.json       the exact strings each image contains

so the check "expected text rows present" is numeric (manifest + PNG dims/bytes),
never an eyeball.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
WIDTH = 1100
PAD = 28
BG = (18, 20, 24)
FG = (226, 230, 236)
DIM = (150, 158, 170)
OK = (106, 214, 146)
BAD = (240, 112, 112)
WARN = (232, 190, 100)
ACCENT = (120, 180, 255)

MONO = "/usr/share/fonts/TTF/DejaVuSansMono.ttf"
MONO_B = "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf"
SANS_B = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:                                              # noqa: BLE001
        return ImageFont.load_default()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short=10",
                                        "HEAD"], text=True).strip()
    except Exception:                                              # noqa: BLE001
        return "unknown"


class Canvas:
    def __init__(self, title: str, subtitle: str, height: int) -> None:
        self.img = Image.new("RGB", (WIDTH, height), BG)
        self.d = ImageDraw.Draw(self.img)
        self.y = PAD
        self.text_rows: list[str] = []
        usable = WIDTH - 2 * PAD
        # Shrink the title until it fits: a title that runs into the margin is
        # the same visual defeat as a clipped value row.
        for size in (30, 28, 26, 24, 22, 20, 18):
            fnt = font(SANS_B, size)
            if self.d.textlength(title, font=fnt) <= usable:
                break
        self.d.text((PAD, self.y), title, font=fnt, fill=FG)
        self.text_rows.append(title)
        self.y += int(size * 1.35) + 6
        sub_font = font(MONO, 15)
        shown = self._fit(subtitle, sub_font, usable)
        self.d.text((PAD, self.y), shown, font=sub_font, fill=DIM)
        self.text_rows.append(shown)
        self.y += 30
        self.d.line([(PAD, self.y), (WIDTH - PAD, self.y)], fill=(60, 66, 76), width=1)
        self.y += 18

    def section(self, label: str, colour=FG) -> None:
        self.y += 8
        fnt = font(MONO_B, 16)
        shown = self._fit(label, fnt, WIDTH - 2 * PAD)
        self.d.text((PAD, self.y), shown, font=fnt, fill=colour)
        self.text_rows.append(shown)
        self.y += 26

    def _fit(self, text: str, fnt, width: int) -> str:
        if self.d.textlength(text, font=fnt) <= width:
            return text
        ell = "\u2026"
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.d.textlength(text[:mid] + ell, font=fnt) <= width:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo] + ell

    def row(self, cols: list[tuple[str, int, tuple[int, int, int]]],
            widths: list[int] | None = None) -> None:
        """Draw one row; every cell is truncated to its column width.

        Widths are explicit so a long value (a 4x4 matrix, a path) can never run
        off the canvas - the earlier estimator overflowed on camera_in_tool.
        """
        n = len(cols)
        if widths is None:
            usable = WIDTH - 2 * PAD
            widths = [int(usable / n) - 14] * n
        assert len(widths) == n
        x = PAD
        drawn = []
        for (text, size, colour), width in zip(cols, widths):
            fnt = font(MONO, size)
            shown = self._fit(str(text), fnt, width)
            self.d.text((x, self.y), shown, font=fnt, fill=colour)
            drawn.append(shown)
            x += width + 14
        assert x - 14 <= WIDTH - PAD + 1, f"row overflows: {x}"
        self.text_rows.append(" | ".join(drawn))
        self.y += 21

    def caption(self, lines: list[str]) -> None:
        self.y += 10
        self.d.line([(PAD, self.y), (WIDTH - PAD, self.y)], fill=(60, 66, 76), width=1)
        self.y += 12
        fnt = font(MONO, 14)
        for line in lines:
            shown = self._fit(line, fnt, WIDTH - 2 * PAD)
            self.d.text((PAD, self.y), shown, font=fnt, fill=DIM)
            self.text_rows.append(shown)
            self.y += 20

    def save(self, path: Path, height_trim: int = 0) -> dict:
        img = self.img.crop((0, 0, WIDTH, self.y + PAD - height_trim))
        img.save(path, optimize=True)
        return {"path": str(path.relative_to(ROOT)), "width": img.width,
                "height": img.height, "bytes": path.stat().st_size,
                "text_rows": list(self.text_rows)}


def _fmt(value) -> str:
    prefix = str(ROOT) + "/"
    if isinstance(value, str) and value.startswith(prefix):
        return value[len(prefix):]
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e6:
            return f"{value:.1f}"
        return f"{value:.6g}"
    if isinstance(value, list):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    return str(value)


def close(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= max(1e-6, 1e-6 * abs(float(b)))
    return a == b


def main() -> int:
    ck1 = json.loads((REPORTS / "task32_ckpt1_service.json").read_text())
    old = json.loads((REPORTS / "task32_ckpt1_launcher_old.json").read_text())
    trap = json.loads((REPORTS / "task32_ckpt1_old_mount.json").read_text())
    head = json.loads((REPORTS / "task32_rig_header_deep.json").read_text())
    ref = json.loads((REPORTS / "task32_rig_refusal_stock.json").read_text())
    head_short = f"{git_head()} (base 13a3d1b)"
    stamp = time.strftime("%Y-%m-%d %H:%M %Z")

    rows = head["rows"]
    keys = [k for k in rows if k in ck1]

    # ------------------------------------------------------------- ckpt 1
    c1 = Canvas("CKPT 1 - effective rig BEFORE the change (service environment)",
                "values measured by an unchanged-code probe; no task-32 module imported",
                2200)
    c1.section("what robot-live.service resolves today (ROBOT_GRIPPER=cad_parallel, assets-5y)")
    W1 = [400, 360, 220]
    c1.row([("key", 14, DIM), ("value", 14, DIM), ("source", 14, DIM)], W1)
    for key in keys:
        c1.row([(key, 14, FG), (_fmt(ck1[key]), 14, OK), ("probe", 14, DIM)], W1)
    c1.section("what the OLD launcher resolved (no ROBOT_GRIPPER, assets=gripper-assets)",
               WARN)
    for key in ("tool.gripper", "tool.asset_pack", "capture.fovy_deg", "capture.focal_px",
                "tool.mount_gap_mm", "tool.parked_tip_mm"):
        c1.row([(key, 14, FG), (_fmt(old[key]), 14, BAD), ("silent default", 14, DIM)], W1)
    c1.section("cad_parallel with the OLDER pack (the mount trap)", WARN)
    for key in ("tool.asset_pack", "tool.mount_gap_mm", "tool.parked_tip_mm"):
        c1.row([(key, 14, FG), (_fmt(trap[key]), 14, BAD), ("older mount", 14, DIM)], W1)
    c1.caption([f"commit {head_short}   {stamp}   host {ck1.get('git_head', '')[:10]}",
                f"probe reports/task32_ckpt1_service.json  |  "
                f"reference lens f={_fmt(ck1['capture.focal_px'])} px "
                f"(fovy {_fmt(ck1['capture.fovy_deg'])})",
                "this image is the reference: if a later run moves any value here, "
                "the rig was silently reverted"])
    m1 = c1.save(REPORTS / "task32_ckpt1_baseline.png")

    # ------------------------------------------------------------- ckpt 2
    c2 = Canvas("CKPT 2 - resolver output vs the ckpt1 baseline, row by row",
                "left: ckpt1 measured values   right: live/rig_profile.py resolved values",
                2400)
    c2.section("committed env; every static entry")
    W2 = [268, 196, 196, 62, 250]
    c2.row([("key", 13, DIM), ("ckpt1", 13, DIM), ("resolver", 13, DIM),
            ("status", 13, DIM), ("source", 13, DIM)], W2)
    n_match = n_diff = 0
    for key in keys:
        row = rows[key]
        got = row["resolved"]
        same = close(ck1[key], got)
        n_match += same
        n_diff += (not same)
        c2.row([(key, 13, FG), (_fmt(ck1[key]), 13, FG), (_fmt(got), 13, FG),
                ("MATCH" if same else "DIFF", 13, OK if same else BAD),
                (row["source"], 12, DIM)], W2)
    c2.section(f"rows compared {len(keys)}   MATCH {n_match}   DIFF {n_diff}",
               OK if n_diff == 0 else BAD)
    c2.caption([f"commit {head_short}   {stamp}",
                f"profile {head['profile']['name']} rev {head['profile']['revision']}  "
                f"canonical {head['profile']['canonical_sha256'][:32]}",
                f"deep pass: mount gap {_fmt(rows['tool.mount_gap_mm']['resolved'])} mm, "
                f"parked tip {_fmt(rows['tool.parked_tip_mm']['resolved'])} mm, "
                f"model fovy {_fmt(rows['capture.fovy_deg_model']['resolved'])} deg",
                "nothing was changed to make this match: the resolver declares the "
                "same numbers the unchanged code produces"])
    m2 = c2.save(REPORTS / "task32_ckpt2_resolver.png")

    # ------------------------------------------------------------- ckpt 3
    c3 = Canvas("CKPT 3 - a mismatch is refused, the committed rig is accepted",
                "top: ROBOT_GRIPPER unset (stock fallback)   bottom: committed env, deep",
                1700)
    c3.section(f"REFUSED - exit 3 - mismatches {', '.join(ref['mismatches'])}", BAD)
    for key in ref["mismatches"]:
        row = ref["rows"][key]
        W3a = [150, 860]
        c3.row([(key, 14, FG)], [1040])
        c3.row([("  expected", 13, DIM), (_fmt(row["expected"]), 13, FG)], W3a)
        c3.row([("  resolved", 13, DIM), (_fmt(row["resolved"]), 13, BAD)], W3a)
        c3.row([("  source  ", 13, DIM), (row["source"], 13, DIM)], W3a)
    c3.section("ACCEPTED - committed env, --deep, exit 0", OK)
    for key in ("tool.gripper", "tool.asset_pack", "capture.fovy_deg",
                "capture.focal_px", "tool.mount_gap_mm", "tool.parked_tip_mm",
                "tool.tip_in_chain_m"):
        row = rows[key]
        c3.row([(key, 13, FG), (_fmt(row["resolved"]), 13, OK),
                (row["source"], 12, DIM)], [340, 320, 330])
    c3.caption([f"commit {head_short}   {stamp}",
                f"clean header: ok={head['ok']} mismatches={head['mismatches']} "
                f"rows={len(head['rows'])} unverified={head['unverified']}",
                f"canonical {head['profile']['canonical_sha256']}",
                "refusal text names the expected and the resolved value for every "
                "mismatch; nothing silently falls back"])
    m3 = c3.save(REPORTS / "task32_ckpt3_refusal.png")

    manifest = {"schema": "task32-evidence/1", "commit": head_short,
                "generated": stamp, "images": [m1, m2, m3],
                "ckpt1_vs_ckpt2": {"rows": len(keys), "match": n_match,
                                   "diff": n_diff}}
    (REPORTS / "task32_ckpt_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    for m in manifest["images"]:
        print(f"{m['path']}  {m['width']}x{m['height']}  {m['bytes']} B  "
              f"{len(m['text_rows'])} text rows")
    print(f"ckpt1==ckpt2 rows {len(keys)}: MATCH {n_match} DIFF {n_diff}")
    return 0 if n_diff == 0 else 4


if __name__ == "__main__":
    raise SystemExit(main())
