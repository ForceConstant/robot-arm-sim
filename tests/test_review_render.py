"""Guard tests for review films (#39).

The four bad review films of 2026-11-30 came from harnesses choosing their own
camera.  These tests pin the brake pedal:
  * the stored anchor matches its manifest;
  * a film with no delta reproduces it exactly (0 differing pixels);
  * two deltas are refused;
  * an undeclared lens change is refused and writes nothing;
  * every caption carries the delta line.

Run: PYTHONPATH=. .venv/bin/python -m pytest tests/test_review_render.py -v
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import review_film as rf  # noqa: E402


# --------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def renderer() -> rf.ReviewRenderer:
    """One scene build for the whole module (about four seconds)."""
    return rf.ReviewRenderer()


@pytest.fixture(scope="module")
def manifest() -> dict:
    return rf.load_manifest()


# ------------------------------------------------------------------ tests
def test_baseline_manifest_matches_reference_frame(manifest):
    """The committed manifest describes a real frame and the accepted path."""
    assert manifest["schema"] == "review-render/1"
    # Re-baselined 2026-11-30 (#39 redo): the comparison camera, not the
    # perception camera.  WRIST/47.0/no-roll renders a different view than the
    # rig; Brian confirmed wrist_landscape against a live capture.
    assert manifest["camera"] == "wrist_landscape"
    assert float(manifest["camera_roll_deg"]) == pytest.approx(-90.0)
    assert manifest["camera_source"] == "reference"
    assert float(manifest["fovy_deg"]) == pytest.approx(35.6995, abs=1e-6)
    assert manifest["rotation"] == "none", (
        "the -90 roll is baked into the camera, so the frame is not post-rotated"
    )
    assert [int(v) for v in manifest["resolution"]] == [640, 480]
    # The anchor is a *measured* pose: a square name is not a pose. IK to "c3"
    # landed 53 deg of shoulder lift away from the rig on 2026-11-30, so the
    # render showed different markers than the capture it was meant to match.
    assert manifest["pose"]["source"] == "measured"
    assert manifest["pose"]["joints_deg"]["shoulder_lift"] == pytest.approx(-54.64, abs=1e-6)
    assert set(manifest["pose"]["joints_deg"]) == {
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll", "gripper"}
    assert manifest["pose"]["scene"] == "full"

    reference = ROOT / manifest["reference_frame"]
    assert reference.exists(), f"missing reference frame {reference}"
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    assert digest == manifest["reference_sha256"], (
        "stored reference frame does not hash to the manifest value"
    )


def test_baseline_film_reproduces_reference_exactly(renderer):
    """Rendering the baseline pose now must be pixel-identical to the anchor."""
    identity = renderer.identity()
    assert identity["reference_present"]
    assert identity["reference_png_matches_manifest"]
    assert identity["differing_pixels"] == 0
    assert identity["exact"] is True
    assert identity["rendered_sha256"] == identity["reference_sha256"]
    assert identity["rendered_pixel_sha256"] == rf.load_manifest()["reference_pixel_sha256"]


def test_two_deltas_are_refused(tmp_path):
    """One variable per film; asking for two is an error, in API and CLI."""
    with pytest.raises(rf.ReviewFilmRefused) as api_error:
        rf.resolve_delta(["lens", "mount"])
    assert "exactly one" in str(api_error.value)

    # The API path refuses before a scene is built, so this is cheap.
    with pytest.raises(rf.ReviewFilmRefused):
        rf.render_film([("e4", 120.0), ("e4", 60.0)],
                       delta=["lens", "mount"],
                       out=tmp_path / "never.gif")

    cli = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "review_film.py"),
         "--step", "e4:120", "--delta", "lens", "--delta", "mount",
         "--out", str(tmp_path / "never.gif")],
        capture_output=True, text=True, cwd=str(ROOT), timeout=180)
    assert cli.returncode == 2, cli.stderr
    assert "REFUSED" in cli.stderr
    assert "exactly one" in cli.stderr
    assert not (tmp_path / "never.gif").exists()


def test_undeclared_lens_change_is_refused(tmp_path):
    """Failure #4: a quiet 35.70 -> 32.14 deg lens change must not encode."""
    broken = rf.ReviewRenderer(_test_lens_override_deg=rf.LENS_DELTA_FOVY_DEG)
    identity = broken.identity()
    assert identity["differing_pixels"] > 0, "the simulated lens change did nothing"
    assert identity["exact"] is False

    out = tmp_path / "undeclared.gif"
    with pytest.raises(rf.ReviewFilmRefused) as refused:
        rf.render_film([("e4", 120.0)], out=out, renderer=broken)
    message = str(refused.value)
    assert "undeclared visual change" in message
    assert str(identity["differing_pixels"]) in message
    assert "--delta" in message
    assert not out.exists(), "a refused film must not leave a file behind"


def test_caption_contains_the_delta_line(renderer, tmp_path, manifest):
    """Every caption states what the film varies; no delta reads 'render: baseline'."""
    identity = {"differing_pixels": 0}
    assert rf.delta_caption(None, identity) == "render: baseline"
    assert rf.delta_caption("lens", {"differing_pixels": 123}).startswith("delta: lens")
    assert "32.14" in rf.delta_caption("lens", {"differing_pixels": 123})
    assert rf.delta_caption("mount", {"differing_pixels": 9}).startswith("delta: mount")

    # A real no-delta film (stills first) carries the baseline caption.
    baseline = rf.render_film([("e4", 120.0)], stills_only=True,
                              out_dir=tmp_path / "baseline_stills", renderer=renderer,
                              manifest_out=tmp_path / "baseline_stills" / "film_manifest.json")
    assert baseline["caption"] == "render: baseline"
    assert baseline["identity"]["differing_pixels"] == 0
    assert all(step["caption"].startswith("render: baseline")
               for step in baseline["steps"])

    # A declared pose film states its delta, and still matches the anchor.
    posed = rf.render_film([("e4", 120.0), ("e4", 60.0)], delta="pose",
                           stills_only=True, out_dir=tmp_path / "pose_stills",
                           renderer=renderer,
                           manifest_out=tmp_path / "pose_stills" / "film_manifest.json")
    assert posed["delta"] == "pose"
    assert posed["caption"].startswith("delta: pose")
    assert posed["identity"]["differing_pixels"] == 0
    assert len(posed["steps"]) == 2
    assert posed["steps"][0]["caption"] != posed["steps"][1]["caption"]
    stored = json.loads((tmp_path / "pose_stills" / "film_manifest.json").read_text())
    assert stored["delta"] == "pose"
    assert stored["caption"] == posed["caption"]
    assert stored["baseline"]["camera"] == manifest["camera"]
