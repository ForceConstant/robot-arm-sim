"""Stage 2 bounded handoff contracts: pure logic, no arm motion, no torch.

Pins the observation/action contract, cadence budget equivalence, the trigger,
fail-closed chunk admission, unsafe-action detection and fallback reasons.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "tools"))

import stage2_handoff_policy as handoff  # noqa: E402


LIMITS = np.tile(np.array([[-2.0, 2.0]]), (6, 1))   # shape (6, 2), like actuator_ctrlrange


def _chunk(value: float = 0.0, *, first: float | None = None) -> np.ndarray:
    chunk = np.full((30, 6), value, dtype=float)
    if first is not None:
        chunk[0] = first
    return chunk


def admit(chunk, *, joints=None, request=5, expected=5, capture=10.0, now=10.05,
          limits=LIMITS, verified=True):
    return handoff.admit_chunk(
        chunk, np.zeros(6) if joints is None else joints, limits, repo=ROOT,
        request_id=request, expected_id=expected, captured_at=capture, now=now,
        capture_verified=verified)


def test_contract_constants_are_the_declared_values():
    assert handoff.ACTION_HZ == 10
    assert handoff.CONTROL_HZ == 30
    assert handoff.ACTION_HOLD == 3
    assert handoff.CHUNK_SIZE == 30
    assert handoff.CADENCES == (5, 30)
    assert handoff.MAX_ACTIONS == 30
    assert handoff.HANDOFF_RANGE_M == 0.10
    assert handoff.LIFT_MIN_M == 0.006
    assert handoff.ALIGN_GAIN == 1.0
    assert handoff.ALIGN_MAX_STEP_RAD == 0.02


def test_cadences_use_the_same_30_action_budget():
    for cadence in handoff.CADENCES:
        groups = handoff.cadence_schedule(cadence)
        flat = [index for group in groups for index in group]
        assert flat == list(range(30))
        assert len(groups) == (6 if cadence == 5 else 1)
        assert all(len(group) == cadence for group in groups)
    with pytest.raises(ValueError):
        handoff.cadence_schedule(6)


def test_trigger_requires_open_jaws_no_abort_and_last_centimetre_range():
    assert handoff.handoff_trigger([0, 0, 0], [0.05, 0, 0], jaw_open=True, aborted=False)
    assert not handoff.handoff_trigger([0, 0, 0], [0.2, 0, 0], jaw_open=True, aborted=False)
    assert not handoff.handoff_trigger([0, 0, 0], [0.05, 0, 0], jaw_open=False, aborted=False)
    assert not handoff.handoff_trigger([0, 0, 0], [0.05, 0, 0], jaw_open=True, aborted=True)


def test_finite_chunk_is_admitted_and_nonfinite_is_not():
    assert admit(_chunk())["admitted"] is True
    broken = _chunk()
    broken[9, 2] = float("nan")
    verdict = admit(broken)
    assert verdict["admitted"] is False
    assert verdict["shape_ok"] is True
    assert verdict["limits_ok"] is False


def test_request_mismatch_stale_and_short_chunks_abstain():
    assert admit(_chunk(), request=4, expected=5)["boundary"].startswith("hold_replan:")
    assert admit(_chunk(), capture=0.0, now=5.0)["boundary"] == "hold_replan:stale"
    assert admit(_chunk()[:29])["admitted"] is False


def test_unverified_capture_never_admits_actions():
    verdict = admit(_chunk(), verified=False)
    assert verdict["admitted"] is False
    assert verdict["boundary"] == "hold_replan:unverified_capture_age"


def test_joint_limit_and_delta_guards_abstain_before_motion():
    outside = _chunk(2.5)
    assert admit(outside)["admitted"] is False
    jump = _chunk(0.0, first=0.2)
    verdict = admit(jump)
    assert verdict["admitted"] is False
    assert verdict["delta_ok"] is False
    inner = _chunk(0.0)
    inner[2] = 0.2
    assert admit(inner)["admitted"] is False


def test_unsafe_actions_flags_limits_collateral_and_guard_abort():
    limits = LIMITS
    assert handoff.unsafe_actions([[0.0] * 6], limits, before={}, after={}, source="e4",
                                  tolerance_m=0.01) == []
    assert handoff.unsafe_actions([[3.0] * 6], limits, before={}, after={}, source="e4",
                                  tolerance_m=0.01) == ["joint_limit"]
    before = {"e4": [0.0, 0.0], "d4": [0.028, 0.0]}
    after = {"e4": [0.0, 0.0], "d4": [0.045, 0.0]}
    issues = handoff.unsafe_actions([[0.0] * 6], limits, before=before, after=after,
                                    source="e4", tolerance_m=0.01)
    assert issues == ["disturbed:d4"]
    assert handoff.unsafe_actions([[0.0] * 6], limits, before={}, after={}, source="e4",
                                  tolerance_m=0.01, guard_abort=True) == ["controller_guard_abort"]


def test_fallback_reasons_are_exhaustive_and_fail_closed():
    good = {"admitted": True}
    assert handoff.fallback_required(good, lift_ok=True, unsafe=[]) is None
    assert handoff.fallback_required(None, lift_ok=True, unsafe=[]) == "policy_abstain"
    assert handoff.fallback_required({"admitted": False}, lift_ok=True, unsafe=[]) == "policy_abstain"
    assert handoff.fallback_required(good, lift_ok=True, unsafe=["disturbed:d4"]) == "unsafe_action"
    assert handoff.fallback_required(good, lift_ok=False, unsafe=[]) == "lift_not_confirmed"


def test_bounded_alignment_stays_in_the_last_centimetre_window():
    joints = np.arange(6, dtype=float) / 10
    chunk = np.zeros((30, 6))
    chunk[:, 0] = np.linspace(0, 3.0, 30)   # huge absolute-target swing
    bounded = handoff.bounded_alignment(chunk, joints)
    assert bounded.shape == (30, 6)
    assert np.allclose(bounded[0], joints)
    assert float(np.max(np.abs(np.diff(bounded, axis=0)))) <= handoff.ALIGN_MAX_STEP_RAD + 1e-9
    assert float(np.max(np.abs(bounded - joints))) <= handoff.ALIGN_MAX_STEP_RAD + 1e-9


def test_manifest_hash_is_stable_and_order_independent():
    a = {"x": 1, "y": [2, 3]}
    b = {"y": [2, 3], "x": 1}
    assert handoff.manifest_hash(a) == handoff.manifest_hash(b)
    assert len(handoff.manifest_hash(a)) == 64
