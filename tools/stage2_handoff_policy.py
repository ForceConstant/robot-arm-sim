"""Stage 2 bounded ACT handoff — policy boundary logic (no robot, no torch at import).

Scripted Cartesian control owns the approach pose and the square.  The bounded
skill owns ONLY the last-centimetre alignment and the close/lift inside a
one-chunk (30-action) window.  This module pins the observation/action/admission
contract and the cadence/fallback schedule.  It never imports MuJoCo, cv2 or
torch, so its tests run anywhere; the sim driver in ``tools/stage2_act_handoff.py``
supplies the physical envelope.

Contract (declared before evaluation, 2026-11-28):
  observation  wrist-only 224x224 RGB + 6 observed joint radians + explicit
               goal [src_x, src_y, 0, dst_x, dst_y, 0] in board metres.
  action       30 absolute joint targets in simulator radians at 10 Hz; each
               target held over 3 x 30 Hz control periods.
  trigger      scripted controller has reached the approach waypoint (tool
               within HANDOFF_RANGE_M of the grasp point, jaws open, no abort).
  admission    finite, shape (30,6), request/age/shape gate from the existing
               action_chunk_gate, within actuator limits and bounded delta.
  fallback     any abstention, unsafe command, guard abort or failed lift
               hands the case back to the qualified scripted controller.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ACTION_HZ = 10
CONTROL_HZ = 30
ACTION_HOLD = CONTROL_HZ // ACTION_HZ
CHUNK_SIZE = 30
CADENCES = (5, 30)                 # measured, never assumed
MAX_ACTIONS = 30
HANDOFF_RANGE_M = 0.10             # last-centimetre window
LIFT_MIN_M = 0.006                 # same pickup rule as controller
MAX_DELTA_RAD = 0.15               # hard admission ceiling, first AND within chunk
ALIGN_GAIN = 1.0                   # bounded skill: ACT's proposed relative trajectory
ALIGN_MAX_STEP_RAD = 0.02          # per-action bound -> last-centimetre alignment
DEADLINE_S = 1.0                   # phase-11 declared inference deadline
SIM_CAPTURE_VERIFIED = True        # sim renders are synchronous; NOT a Pi claim


def bounded_alignment(chunk, joints, *, gain: float = ALIGN_GAIN,
                      step: float = ALIGN_MAX_STEP_RAD) -> np.ndarray:
    """Re-base an ACT chunk onto the observed pose and bound each action.

    The policy proposes a trajectory; the bounder keeps the skill inside the
    last-centimetre window.  Only the chunk's relative shape is used, so an
    absolute-target offset in a different posture cannot yank the arm.  The
    bounded action remains an absolute joint target, as trained.
    """
    array = np.asarray(chunk, dtype=float)
    if array.shape != (CHUNK_SIZE, 6):
        raise ValueError("bounded_alignment needs a 30x6 chunk")
    proposal = (array - array[0]) * gain
    return np.asarray(joints, dtype=float) + np.clip(proposal, -step, step)


def gate_module(repo: Path):
    """Load the existing Phase 11 action-boundary gate by path (reuse, no clone)."""
    path = repo / "training" / "probes" / "action_chunk_gate.py"
    spec = importlib.util.spec_from_file_location("action_chunk_gate_stage2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cadence_schedule(cadence: int, max_actions: int = MAX_ACTIONS) -> tuple[tuple[int, ...], ...]:
    """Which chunk indices are executed, grouped by replan.

    Cadence 5 executes actions 0..4 of a fresh chunk, six replans; cadence 30
    executes the full chunk once.  Both consume the same 30-action budget.
    """
    if cadence not in CADENCES:
        raise ValueError(f"unsupported cadence {cadence}")
    return tuple(tuple(range(start, min(start + cadence, max_actions)))
                 for start in range(0, max_actions, cadence))


def handoff_trigger(tool_xyz, piece_xyz, *, jaw_open: bool, aborted: bool,
                    range_m: float = HANDOFF_RANGE_M) -> bool:
    """True only at the scripted approach waypoint with open jaws and no abort."""
    if aborted or not jaw_open:
        return False
    distance = float(np.linalg.norm(np.asarray(tool_xyz, float)[:2]
                                    - np.asarray(piece_xyz, float)[:2]))
    return distance <= range_m


def admit_chunk(chunk, joints, ctrlrange, *, repo: Path, request_id: int,
                expected_id: int, captured_at: float, now: float,
                capture_verified: bool = SIM_CAPTURE_VERIFIED,
                max_delta: float = MAX_DELTA_RAD) -> dict:
    """Fail-closed admission of one predicted chunk before any command is sent."""
    gate = gate_module(repo)
    array = np.asarray(chunk, dtype=float)
    shape_ok = array.shape == (CHUNK_SIZE, 6)
    boundary = gate.verdict(
        array.tolist(), request_id=request_id, expected_id=expected_id,
        captured_at=captured_at, now=now, deadline=DEADLINE_S) if shape_ok else "hold_replan:malformed"
    if not capture_verified:
        boundary = gate.motion_verdict(
            array.tolist() if shape_ok else [[0.0] * 6] * CHUNK_SIZE,
            request_id=request_id, expected_id=expected_id,
            captured_at=captured_at, now=now, capture_verified=False)
    finite = shape_ok and bool(np.all(np.isfinite(array)))
    limits = np.asarray(ctrlrange, float)
    limits_ok = finite and bool(np.all(array >= limits[:, 0]) and np.all(array <= limits[:, 1]))
    joints = np.asarray(joints, float)
    first_delta = float(np.max(np.abs(array[0] - joints))) if finite else float("inf")
    inner_delta = float(np.max(np.abs(np.diff(array, axis=0)))) if finite else float("inf")
    delta_ok = bool(first_delta <= max_delta and inner_delta <= max_delta)
    admitted = boundary == "timely_finite_chunk" and limits_ok and delta_ok
    return dict(admitted=admitted, boundary=boundary, limits_ok=bool(limits_ok),
                delta_ok=bool(delta_ok), shape_ok=bool(shape_ok),
                first_delta_rad=first_delta, inner_delta_rad=inner_delta)


def unsafe_actions(commands, ctrlrange, *, before, after, source, tolerance_m: float,
                   guard_abort: bool = False) -> list[str]:
    """Sim-envelope unsafe-action check: limits, collateral motion, guard abort."""
    issues = []
    limits = np.asarray(ctrlrange, float)
    for command in commands:
        value = np.asarray(command, float)
        if value.shape != (6,) or not np.all(np.isfinite(value)):
            issues.append("nonfinite_or_wrong_shape")
            continue
        if np.any(value < limits[:, 0]) or np.any(value > limits[:, 1]):
            issues.append("joint_limit")
    for square, xy in before.items():
        if square == str(source) or square not in after:
            continue
        if float(np.linalg.norm(np.asarray(after[square], float) - np.asarray(xy, float))) > tolerance_m:
            issues.append(f"disturbed:{square}")
    if guard_abort:
        issues.append("controller_guard_abort")
    return issues


def fallback_required(admission: dict | None, *, lift_ok: bool, unsafe: list[str]) -> str | None:
    """Why scripted control must take the case back, or None when the skill held."""
    if admission is None or not admission.get("admitted", False):
        return "policy_abstain"
    if unsafe:
        return "unsafe_action"
    if not lift_ok:
        return "lift_not_confirmed"
    return None


def manifest_hash(manifest: dict) -> str:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
