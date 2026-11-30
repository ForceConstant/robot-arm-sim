"""#25 contract 1/6 - the rig profile is one committed fact with one resolver.

Asserts:
  * the committed profile and manifest agree with each other and with the tree;
  * ``chess_sim.rig`` (what consumers call) and ``live.rig_profile`` (what
    enforces) resolve the *same* value for every static entry - one rig, two
    facades, no third opinion;
  * incompatible components are rejected at resolution time, not at run time;
  * an environment override is only legal as a *declared* experiment;
  * no production module reads a rig environment variable behind the resolver's
    back, and every consumer-map entry still points at its real token.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _rigprobe as PROBE       # noqa: E402
from chess_sim import rig as RIG  # noqa: E402  (the consumer resolver)
import rig_profile as RP          # noqa: E402  (live/rig_profile.py, the enforcer)

COMMITTED = PROBE.committed_env()
CONSUMER_MAP = ROOT / "reports" / "task25_consumer_map.json"


# ------------------------------------------------------------------ commit
def test_profile_and_manifest_agree_with_the_tree():
    doc, man = RIG.load()
    assert doc["schema"] == "robot-arm-rig-profile/1"
    assert man["file_sha256"] == RP.sha256_file(ROOT / "rig_profile" / "static.json")
    assert man["canonical_sha256"] == RP.canonical_sha256(doc)
    assert RIG.stamp()["canonical_sha256"] == man["canonical_sha256"]


def test_declared_derived_fovys_are_present_and_consistent():
    """The two fovys scenes compile with are declared, not module literals."""
    doc = RIG.profile()
    assert doc["capture"]["bench_calibration"]["fovy_model_deg"] == pytest.approx(32.1445)
    assert doc["capture"]["comparison_fovy_deg"] == pytest.approx(35.6995)
    fx, fy, cx, cy = RIG.bench_intrinsics()
    import math
    derived = math.degrees(2.0 * math.atan(240.0 / fy))
    assert RIG.fovy_model_deg() == pytest.approx(derived, abs=1e-3)


# ------------------------------------------------------------- one resolver
def test_both_facades_resolve_the_same_value_for_every_static_key():
    rows = {r["key"]: r for r in RP.resolve(env=COMMITTED, profile=RIG.profile())}
    checks = {
        "capture.camera_source": RIG.camera_source(COMMITTED)["value"],
        "capture.fovy_deg": RIG.fovy_reference_deg(COMMITTED),
        "capture.focal_px": RIG.focal_px(),
        "capture.width": RIG.render_size()[0],
        "capture.height": RIG.render_size()[1],
        "tool.gripper": RIG.gripper_kind(COMMITTED)["value"],
        "tool.tip_in_chain_m": RIG.tip_in_chain_m(),
        "board.square_m": RIG.square_m(),
        "board.square_mm": RIG.square_mm(),
        "board.border_mm": RIG.border_mm(),
        "board.grid": list(RIG.grid()),
        "motion.max_step_mm": RIG.motion("max_step_mm"),
        "motion.take_up_deg": RIG.motion("take_up_deg"),
    }
    for key, mine in checks.items():
        assert key in rows, f"{key} missing from the enforcer"
        got = rows[key]["resolved"]
        if isinstance(mine, float):
            assert got == pytest.approx(mine), (key, got, mine)
        else:
            assert got == mine, (key, got, mine)
    assert rows["capture.camera_source"]["static_ok"] is True
    assert rows["tool.gripper"]["static_ok"] is True


def test_consumers_resolve_to_the_profile_not_to_a_default():
    snap = RIG.snapshot(COMMITTED)
    assert snap["experiment"]["undeclared"] is False
    for key, row in snap["rows"].items():
        assert row["static_ok"] is True, f"{key} resolved to a fallback: {row}"
    # and the stock fallback is labelled, never silent
    stock = RIG.gripper_kind({})
    assert stock["value"] == "stock" and stock["static_ok"] is False
    assert "silent default" in stock["source"]


# ------------------------------------------------------------ incompatible
def test_incompatible_gripper_is_rejected():
    with pytest.raises(ValueError):
        RIG.gripper_kind({"ROBOT_GRIPPER": "egh"})
    with pytest.raises(ValueError):
        RIG.camera_source({"ROBOT_WRIST_CAMERA": "4X"})


def test_undeclared_override_cannot_reach_a_report():
    env = dict(COMMITTED, ROBOT_WRIST_CAMERA="4c")
    with pytest.raises(RIG.RigExperimentViolation) as exc:
        RIG.report_header({"schema": "x"}, component="test", env=env)
    assert "RIG_EXPERIMENT_LABEL" in str(exc.value)
    assert "ROBOT_WRIST_CAMERA" in str(exc.value)


def test_declared_experiment_is_labelled_in_the_header():
    env = dict(COMMITTED, ROBOT_WRIST_CAMERA="4c", RIG_EXPERIMENT_LABEL="regression-4c")
    out = RIG.report_header({"schema": "x"}, component="test", env=env)
    assert out["rig"]["profile_id"] == RIG.profile()["name"]
    assert out["rig"]["canonical_sha256"] == RIG.stamp()["canonical_sha256"]
    assert out["rig"]["experiment"]["label"] == "regression-4c"
    assert out["rig"]["experiment"]["overrides"] == ["ROBOT_WRIST_CAMERA"]


def test_missing_profile_refuses_instead_of_inventing_one(tmp_path, monkeypatch):
    monkeypatch.setattr(RIG, "PROFILE_PATH", tmp_path / "static.json")
    monkeypatch.setattr(RIG, "MANIFEST_PATH", tmp_path / "static.manifest.json")
    RIG.reload()
    try:
        with pytest.raises(RIG.RigProfileMissing):
            RIG.load()
    finally:
        monkeypatch.undo()
        RIG.reload()
    assert RIG.profile()["name"]


def test_edited_profile_without_manifest_is_refused(tmp_path, monkeypatch):
    doc = json.loads((ROOT / "rig_profile" / "static.json").read_text())
    man = json.loads((ROOT / "rig_profile" / "static.manifest.json").read_text())
    doc["board"]["border_mm"] = 12.0
    (tmp_path / "static.json").write_text(json.dumps(doc))
    (tmp_path / "static.manifest.json").write_text(json.dumps(man))
    monkeypatch.setattr(RIG, "PROFILE_PATH", tmp_path / "static.json")
    monkeypatch.setattr(RIG, "MANIFEST_PATH", tmp_path / "static.manifest.json")
    RIG.reload()
    try:
        with pytest.raises(RIG.RigProfileMismatch):
            RIG.load()
    finally:
        monkeypatch.undo()
        RIG.reload()


# ------------------------------------------------------------- no back door
def test_no_production_module_reads_a_rig_env_var_behind_the_resolver():
    offenders = []
    allowed = {ROOT / "chess_sim" / "rig.py", ROOT / "live" / "rig_profile.py",
               ROOT / "tools" / "rig_env.py"}
    for base in ("chess_sim", "live"):
        for path in (ROOT / base).rglob("*.py"):
            if path in allowed or "tests" in path.parts:
                continue
            for n, line in enumerate(path.read_text().splitlines(), 1):
                reads_env = ("os.environ" in line or "os.getenv" in line
                             or "environ.get" in line)
                if reads_env and ("ROBOT_GRIPPER" in line or "ROBOT_WRIST" in line):
                    offenders.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not offenders, "rig env read outside the resolver:\n" + "\n".join(offenders)


def test_every_consumer_map_entry_points_at_its_real_token():
    assert CONSUMER_MAP.exists(), "run tools/rig_consumer_map.py --write"
    doc = json.loads(CONSUMER_MAP.read_text())
    assert doc["entries"], "the consumer map is empty"
    for entry in doc["entries"]:
        path = ROOT / entry["file"]
        assert path.exists(), entry
        lines = path.read_text().splitlines()
        assert 0 < entry["line"] <= len(lines), entry
        assert entry["token"] in lines[entry["line"] - 1], \
            f"{entry['file']}:{entry['line']} no longer contains {entry['token']!r}"
