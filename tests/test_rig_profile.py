"""Task 32 - the static rig is committed, resolved and enforced.

These tests are the contract Brian asked for:

  * the profile is committed data with a SHA-256 manifest, not an implied default;
  * a resolver reports value / source / static_ok for every static entry;
  * a tool and the live service refuse when the resolved set disagrees, naming
    both the expected (committed) and the resolved value;
  * the launcher takes its defaults from the profile instead of a literal;
  * session-class values are recorded and never enforced.

They do not change any calibration value; they only check how values are
declared and compared.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "live"
sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(ROOT))

import rig_profile as RP  # noqa: E402

PROFILE = ROOT / "rig_profile" / "static.json"
MANIFEST = ROOT / "rig_profile" / "static.manifest.json"


def committed_env() -> dict:
    doc = json.loads(PROFILE.read_text())
    return {
        "ROBOT_GRIPPER": doc["tool"]["gripper"],
        "ROBOT_GRIPPER_ASSETS": str((ROOT / doc["tool"]["asset_pack"]).resolve()),
        "ROBOT_WRIST_CAMERA": doc["capture"]["camera_source"],
        "ROBOT_WRIST_FOVY": str(doc["capture"]["fovy_deg"]),
    }


# ----------------------------------------------------------------- profile (a)
def test_profile_and_manifest_are_committed():
    assert PROFILE.exists() and MANIFEST.exists()
    doc, manifest = RP.load_profile()
    assert doc["schema"] == "robot-arm-rig-profile/1"
    assert doc["name"] == "bc250-chess-5y-reference"
    assert manifest["canonical_sha256"] == RP.canonical_sha256(doc)
    assert len(manifest["canonical_sha256"]) == 64


def test_manifest_is_sha256_of_the_file_on_disk():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["file_sha256"] == RP.sha256_file(PROFILE)


def test_editing_the_profile_without_the_manifest_is_refused(tmp_path):
    shutil.copy(PROFILE, tmp_path / "static.json")
    shutil.copy(MANIFEST, tmp_path / "static.manifest.json")
    edited = json.loads(PROFILE.read_text())
    edited["capture"]["fovy_deg"] = 36.0
    (tmp_path / "static.json").write_text(json.dumps(edited))
    with pytest.raises(RP.RigProfileMismatch) as exc:
        RP.load_profile(tmp_path / "static.json", tmp_path / "static.manifest.json")
    assert "manifest" in str(exc.value)


def test_profile_records_every_static_value_with_a_source_file():
    doc = json.loads(PROFILE.read_text())
    assert doc["capture"]["focal_px"] == pytest.approx(552.0, abs=0.05)
    assert doc["capture"]["bench_calibration"]["path"].endswith(".json")
    assert doc["board"]["square_mm"] == 28.0
    assert doc["board"]["border_mm"] == 10.0
    assert doc["board"]["grid"] == [8, 8]
    assert doc["tool"]["tip_in_chain_m"] == pytest.approx(0.11045)
    assert doc["tool"]["gripper"] == "cad_parallel"
    assert doc["tool"]["asset_pack"].endswith("gripper-assets-5y")
    assert doc["motion"]["position_p"] == 32 and doc["motion"]["position_d"] == 32
    assert doc["motion"]["take_up_deg"] == 3.5
    assert doc["motion"]["move_tolerance_mm"] == 3.0


# ----------------------------------------------------------------- resolve (b)
def test_every_declared_static_key_has_a_resolved_row():
    doc = json.loads(PROFILE.read_text())
    rows = {r["key"]: r for r in RP.resolve(env=committed_env(), profile=doc)}
    missing = [k for k in doc["classes"]["static"] if k not in rows]
    assert not missing, f"declared static keys with no resolver row: {missing}"


def test_committed_environment_resolves_clean():
    doc, _ = RP.load_profile()
    rows = RP.resolve(env=committed_env(), profile=doc)
    bad = [(r["key"], r["expected"], r["resolved"], r["source"])
           for r in rows if r["static_ok"] is False]
    assert not bad, f"unexpected drift in the committed environment: {bad}"


def test_deep_only_values_are_labelled_deferred_not_matched():
    doc, _ = RP.load_profile()
    rows = {r["key"]: r for r in RP.resolve(env=committed_env(), profile=doc)}
    for key in ("tool.mount_gap_mm", "tool.parked_tip_mm"):
        assert rows[key]["deferred"] is True
        assert rows[key]["static_ok"] is None
        assert "deep" in rows[key]["source"]


def test_rows_carry_value_source_and_static_ok():
    doc, _ = RP.load_profile()
    rows = RP.resolve(env=committed_env(), profile=doc)
    for row in rows:
        assert set(row) >= {"key", "expected", "resolved", "source", "static_ok"}
        assert isinstance(row["source"], str) and row["source"]


def test_focal_tracks_the_reference_lens_and_the_stock_fallback_differs():
    doc, _ = RP.load_profile()
    clean = {r["key"]: r for r in RP.resolve(env=committed_env(), profile=doc)}
    assert clean["capture.focal_px"]["resolved"] == pytest.approx(552.0, abs=0.05)
    stock = dict(committed_env(), ROBOT_WRIST_FOVY="36")
    row = {r["key"]: r for r in RP.resolve(env=stock, profile=doc)}["capture.focal_px"]
    assert row["resolved"] == pytest.approx(240.0 / math.tan(math.radians(18.0)), abs=0.05)
    assert not row["static_ok"]


def test_stock_fallback_is_labelled_and_counts_as_a_mismatch():
    doc, _ = RP.load_profile()
    env = dict(committed_env())
    env.pop("ROBOT_GRIPPER")
    env.pop("ROBOT_GRIPPER_ASSETS")
    rows = {r["key"]: r for r in RP.resolve(env=env, profile=doc)}
    assert rows["tool.gripper"]["resolved"] == "stock"
    assert not rows["tool.gripper"]["static_ok"]
    assert "silent default" in rows["tool.gripper"]["source"]
    assert rows["tool.asset_pack"]["resolved"].endswith("custom_gripper")
    assert not rows["tool.asset_pack"]["static_ok"]


def test_old_asset_mount_is_refused_by_hash():
    doc, _ = RP.load_profile()
    old = ROOT / ".private" / "gripper-assets"
    if not old.is_dir():
        pytest.skip("older asset pack not present")
    env = dict(committed_env(), ROBOT_GRIPPER_ASSETS=str(old))
    rows = {r["key"]: r for r in RP.resolve(env=env, profile=doc)}
    assert not rows["tool.asset_pack"]["static_ok"]
    assert not rows["tool.pack_sha256"]["static_ok"]
    assert rows["tool.pack_sha256"]["resolved"] != rows["tool.pack_sha256"]["expected"]


# ----------------------------------------------------------------- refusal (c)
def test_refusal_names_expected_and_resolved():
    env = dict(committed_env())
    env.pop("ROBOT_GRIPPER")
    with pytest.raises(RP.RigProfileMismatch) as exc:
        RP.enforce(mode="enforce", component="test", emit=False, env=env)
    text = str(exc.value)
    assert "tool.gripper" in text
    assert "cad_parallel" in text and "stock" in text
    assert "expected" in text and "resolved" in text
    assert "tool.gripper" in exc.value.mismatches


def test_warn_mode_records_but_does_not_raise(capsys):
    env = dict(committed_env())
    env.pop("ROBOT_GRIPPER")
    header = RP.enforce(mode="warn", component="test", emit=False, env=env)
    assert header["ok"] is False
    assert "tool.gripper" in header["mismatches"]


def test_off_mode_skips_without_touching_the_profile():
    header = RP.enforce(mode="off", component="test", emit=False)
    assert header["skipped"] is True and header["ok"] is None


def test_rig_check_tool_exits_3_and_names_both_values():
    env = dict(os.environ)
    env.pop("ROBOT_GRIPPER", None)
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "rig_check.py")],
                         cwd=str(ROOT), env=env, capture_output=True, text=True,
                         timeout=180)
    assert out.returncode == 3, out.stdout + out.stderr
    assert "cad_parallel" in out.stderr and "stock" in out.stderr
    assert "expected" in out.stderr and "resolved" in out.stderr


def test_rig_check_tool_passes_in_the_committed_environment():
    env = dict(os.environ)
    env.update(committed_env())
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "rig_check.py")],
                         cwd=str(ROOT), env=env, capture_output=True, text=True,
                         timeout=180)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "ok=True" in out.stdout


# ----------------------------------------------------------------- header (d)
def test_header_is_machine_readable_and_carries_both_classes():
    doc, manifest = RP.load_profile()
    rows = RP.resolve(env=committed_env(), profile=doc)
    header = RP.header(rows, component="test", profile=doc, manifest=manifest)
    blob = json.dumps(header)
    assert json.loads(blob)["schema"] == "robot-arm-rig-header/1"
    assert header["profile"]["canonical_sha256"] == manifest["canonical_sha256"]
    assert header["profile"]["file_sha256"] == manifest["file_sha256"]
    assert header["git"]["head"]
    assert header["ok"] is True and header["mismatches"] == []
    assert header["session"]["class"] == "session"
    assert header["session"]["enforced"] is False
    for row in header["rows"].values():
        assert row["source"] and "static_ok" in row


def test_session_class_entries_are_never_mismatches():
    doc, manifest = RP.load_profile()
    rows = RP.resolve(env=committed_env(), profile=doc)
    header = RP.header(rows, component="test", profile=doc, manifest=manifest)
    session_keys = set(header["session"]["entries"])
    assert session_keys, "session class should record the live pose files"
    assert not (session_keys & set(header["mismatches"]))


# ------------------------------------------------------------------ wiring (e)
def test_launcher_reads_defaults_from_the_profile():
    launcher = ROOT / "scripts" / "robot-arm-sim"
    assert launcher.exists(), "the launcher must be versioned in scripts/"
    text = launcher.read_text()
    assert "rig_env.py" in text, "launcher must take its defaults from the profile"
    assert 'gripper-assets"' not in text, "the older mount must not be a literal default"
    assert "robot-arm-sim/rig_profile/static.json" in text or "rig_profile" in text


def test_live_service_gates_on_the_profile():
    text = (LIVE / "app.py").read_text()
    assert "rig_profile" in text
    assert "RIG_GATE" in text
    assert "enforce" in text


# ------------------------------------------------------------------ deep (c, d)
@pytest.mark.skipif(os.environ.get("RIG_DEEP") != "1",
                    reason="set RIG_DEEP=1 to build one MuJoCo env (slow)")
def test_deep_geometry_matches_the_committed_values():
    doc, _ = RP.load_profile()
    rows = {r["key"]: r for r in RP.deep_check(doc)}
    assert rows["tool.mount_gap_mm"]["static_ok"], rows["tool.mount_gap_mm"]
    assert rows["tool.parked_tip_mm"]["static_ok"], rows["tool.parked_tip_mm"]
    assert rows["capture.fovy_deg_model"]["static_ok"], rows["capture.fovy_deg_model"]
    assert rows["tool.mount_gap_mm"]["resolved"] == pytest.approx(158.745, abs=0.01)
    assert rows["tool.parked_tip_mm"]["resolved"] == pytest.approx(84.533, abs=0.01)
