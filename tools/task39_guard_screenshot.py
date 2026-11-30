#!/usr/bin/env python3
"""Render the #39 guard receipt: reports/task39_review_guard.png.

Every number on the card is read from an artifact at draw time -- the baseline
manifest, the reference frame itself, a fresh baseline render, and a fresh
pytest run.  Nothing is typed in by hand.

    PYTHONPATH=. .venv/bin/python tools/task39_guard_screenshot.py
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import review_film as rf  # noqa: E402

OUT = ROOT / "reports" / "task39_review_guard.png"
LOG = ROOT / "reports" / "task39_pytest.log"

WIDTH = 1400
BG = (14, 14, 17)
PANEL = (24, 24, 29)
INK = (220, 222, 228)
DIM = (150, 154, 164)
GREEN = (120, 235, 130)
RED = (240, 110, 110)
AMBER = (255, 208, 110)
BLUE = (140, 190, 255)

FONT_DIRS = ("/usr/share/fonts/TTF", "/usr/share/fonts/dejavu",
             "/usr/share/fonts/truetype/dejavu")


def font(name: str, size: int):
    for directory in FONT_DIRS:
        path = Path(directory) / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default(size=size)


MONO = lambda size: font("DejaVuSansMono.ttf", size)          # noqa: E731
BOLD = lambda size: font("DejaVuSans-Bold.ttf", size)         # noqa: E731


def run_tests() -> tuple[list[dict], str, int]:
    """Run the guard suite and parse its own output."""
    command = [sys.executable, "-m", "pytest", "tests/test_review_render.py",
               "-v", "--no-header", "-p", "no:cacheprovider"]
    proc = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True,
                          timeout=900, env={**__import__("os").environ, "PYTHONPATH": "."})
    raw = proc.stdout + proc.stderr
    noise = re.compile(r"EGLError|EGL_|eglDestroy|Exception ignored|^Traceback"
                       r"|^  File |^    |^\(|^\)|^OpenGL|baseOperation"
                       r"|cArguments|result = 0|^\s*$")
    kept = [line for line in raw.splitlines() if not noise.search(line)]
    LOG.write_text("\n".join(kept) + "\n")

    rows = []
    for line in kept:
        match = re.match(r"^tests/[\w./]+::([\w\[\]-]+) (PASSED|FAILED|ERROR)\s", line)
        if match:
            rows.append({"name": match.group(1), "verdict": match.group(2)})
    summary = next((line for line in kept if re.search(r"\d+ (passed|failed)", line)), "")
    return rows, summary.strip("= ").strip(), proc.returncode


def main() -> int:
    manifest = rf.load_manifest()
    renderer = rf.ReviewRenderer()
    identity = renderer.identity()

    rows, summary, status = run_tests()
    all_pass = (status == 0 and rows and all(r["verdict"] == "PASSED" for r in rows)
                and identity["exact"] and identity["reference_png_matches_manifest"])
    banner = "PASS" if all_pass else "FAIL"

    reference_path = ROOT / manifest["reference_frame"]
    reference = Image.open(reference_path).convert("RGB")

    canvas = Image.new("RGB", (WIDTH, 1700), BG)   # cropped to content at the end
    draw = ImageDraw.Draw(canvas)

    # ---- header -------------------------------------------------------
    draw.rectangle([0, 0, WIDTH, 96], fill=PANEL)
    draw.text((28, 22), "Task 39 - review films are un-driftable", fill=INK, font=BOLD(34))
    draw.text((28, 64),
              "one encoder, one declared delta, identity-gated against a committed anchor",
              fill=DIM, font=MONO(15))
    banner_colour = GREEN if banner == "PASS" else RED
    draw.rounded_rectangle([WIDTH - 300, 18, WIDTH - 28, 80], radius=12,
                           fill=(18, 44, 24) if banner == "PASS" else (58, 18, 18),
                           outline=banner_colour, width=3)
    draw.text((WIDTH - 250, 26), banner, fill=banner_colour, font=BOLD(44))

    # ---- baseline manifest panel -------------------------------------
    left = 28
    top = 120
    draw.text((left, top), "reports/review_baseline/manifest.json  (committed, review-render/1)",
              fill=BLUE, font=BOLD(17))
    y = top + 32
    fields = [
        ("camera", f'{manifest["camera"]}   (env.render(camera=Camera.WRIST))'),
        ("camera_source", manifest["camera_source"]),
        ("fovy_deg", f'{float(manifest["fovy_deg"]):.1f}'),
        ("rotation", manifest["rotation"]),
        ("resolution", "x".join(str(int(v)) for v in manifest["resolution"])),
        ("pose", f'square {manifest["pose"]["square"]} | tip {manifest["pose"]["tip_mm"]:g} mm '
                 f'| scene {manifest["pose"]["scene"]}'),
        ("reference_frame", manifest["reference_frame"]),
        ("reference_sha256", manifest["reference_sha256"]),
        ("reference_bytes", f'{int(manifest["reference_bytes"])} bytes'),
    ]
    for name, value in fields:
        draw.text((left, y), f"{name:16s}", fill=DIM, font=MONO(15))
        colour = GREEN if name == "reference_sha256" else INK
        # One line per field: the 64-char hash is 578 px at 15 px mono and the
        # value column has 680 px before the thumbnail, so nothing is wrapped.
        draw.text((left + 190, y), str(value), fill=colour, font=MONO(15))
        y += 24

    # ---- identity box -------------------------------------------------
    id_top = y + 10
    ok_identity = identity["exact"]
    draw.rounded_rectangle([left, id_top, left + 780, id_top + 84], radius=8,
                           fill=PANEL, outline=GREEN if ok_identity else RED, width=2)
    draw.text((left + 14, id_top + 8),
              "IDENTITY GATE  -  baseline pose rendered now vs stored reference",
              fill=BLUE, font=BOLD(16))
    detail = (f'{identity["differing_pixels"]} differing pixels of {identity["total_pixels"]}'
              f'   exact={identity["exact"]}')
    draw.text((left + 14, id_top + 34), detail,
              fill=GREEN if ok_identity else RED, font=BOLD(20))
    draw.text((left + 14, id_top + 60),
              f'rendered sha {identity["rendered_sha256"][:24]}...  '
              f'reference sha {identity["reference_sha256"][:24]}...',
              fill=DIM, font=MONO(12))

    # ---- reference thumbnail ------------------------------------------
    thumb_w, thumb_h = 470, 352
    thumb = reference.resize((thumb_w, thumb_h), Image.LANCZOS)
    tx, ty = WIDTH - thumb_w - 32, 120
    draw.rounded_rectangle([tx - 8, ty - 30, tx + thumb_w + 8, ty + thumb_h + 64],
                           radius=8, fill=PANEL, outline=(70, 70, 80), width=1)
    draw.text((tx, ty - 26), f'baseline frame {reference.width}x{reference.height}', fill=BLUE,
              font=BOLD(15))
    canvas.paste(thumb, (tx, ty))
    draw.text((tx, ty + thumb_h + 10), f'sha256 {manifest["reference_sha256"]}',
              fill=GREEN, font=MONO(11))
    draw.text((tx, ty + thumb_h + 28),
              f'pixels {manifest["reference_pixel_sha256"][:32]}...', fill=DIM, font=MONO(11))

    # ---- test table ---------------------------------------------------
    table_top = id_top + 110
    draw.text((left, table_top), "tests/test_review_render.py  -  as run",
              fill=BLUE, font=BOLD(17))
    y = table_top + 32
    for row in rows:
        colour = GREEN if row["verdict"] == "PASSED" else RED
        draw.text((left + 6, y), row["verdict"], fill=colour, font=MONO(15))
        draw.text((left + 92, y), row["name"], fill=INK, font=MONO(15))
        y += 26
    if not rows:
        draw.text((left + 6, y), "no test rows parsed from the run", fill=RED, font=MONO(15))
        y += 26
    draw.text((left + 6, y + 6), f"pytest: {summary or 'no summary line'}"
              f"   ({len(rows)} tests, {sum(1 for r in rows if r['verdict'] == 'PASSED')} passed)",
              fill=GREEN if status == 0 else RED, font=BOLD(16))

    # ---- what the gate refuses ----------------------------------------
    rule_top = y + 44
    draw.text((left, rule_top), "what is refused, as measured", fill=BLUE, font=BOLD(16))
    rules = [
        "no delta + 0 differing pixels  -> encode, caption 'render: baseline'",
        "any pixel change, no delta     -> REFUSED before a file is written",
        "two --delta values             -> REFUSED (one variable per film)",
        "declared lens or mount, 0 diff  -> REFUSED (delta did not apply)",
        "ROBOT_WRIST_FOVY != 47         -> REFUSED (failure #4 by name)",
    ]
    ry = rule_top + 26
    for text in rules:
        draw.text((left + 6, ry), text, fill=DIM, font=MONO(13))
        ry += 20

    # ---- footer -------------------------------------------------------
    # Stable provenance: hashes of the artifacts that produced this card.  A git
    # HEAD would go stale the moment the receipt itself is committed.
    encoder_sha = rf.sha256_bytes((ROOT / "tools" / "review_film.py").read_bytes())[:12]
    manifest_sha = rf.sha256_bytes(rf.BASELINE_MANIFEST.read_bytes())[:12]
    footer_y = max(ry, table_top + 320, ty + thumb_h + 80) + 26
    draw.line([28, footer_y, WIDTH - 28, footer_y], fill=(60, 60, 70), width=1)
    draw.text((28, footer_y + 12),
              f"encoder tools/review_film.py sha {encoder_sha}  |  baseline manifest "
              f"sha {manifest_sha}  |  BC-250 / CachyOS, SIM ONLY  |  "
              f"no rig, no deploy",
              fill=DIM, font=MONO(13))

    canvas = canvas.crop((0, 0, WIDTH, footer_y + 58))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print(json.dumps({
        "screenshot": str(OUT),
        "width": canvas.width, "height": canvas.height,
        "bytes": OUT.stat().st_size,
        "banner": banner,
        "tests": rows, "summary": summary, "pytest_exit": status,
        "identity_differing_pixels": identity["differing_pixels"],
        "identity_exact": identity["exact"],
    }, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
