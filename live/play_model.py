"""Per-joint, per-direction landing correction for the servo play.

Task 45 (2026-12-01).  The arm's small-move error is a **mechanism constant**, not
a tuning problem: the same joint, told to reach the same angle from opposite sides,
lands on opposite sides of it.

Measured on the rig 2026-12-01 (``reports/task36_backlash_20261201.md``), four reps
each way, target elbow 40 deg / shoulder_lift -55 deg:

    joint            from below   from above
    elbow_flex         +1.72        +0.13
    shoulder_lift      +0.71        -0.01

The elbow's 1.72 deg is ~4 mm at its lever arm, which is the size of the aim error,
and it is why small corrections cannot converge: a 1-4 mm correction asked of the
elbow is *smaller than its own error*, so the joint barely moves and the loop
stalls.

So: measure the landing error per joint and per direction of travel, and subtract
it from the commanded target.  This module holds only the arithmetic.  The
constants are **calibrated data** with their provenance, not guesses, and a joint
with no two-direction measurement carries 0.0 - it is left alone rather than
guessed at.

Zero play is exactly inert: ``compensate`` returns the target unchanged when every
constant is 0, which is what the simulator - whose arm has no play - must see.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONSTANTS_PATH = ROOT / "live" / "play_model.json"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")

#: Below this travel a joint is not considered to have moved, so its direction is
#: undefined and no correction is applied.
MIN_TRAVEL_DEG = 0.05


def load_constants(path: Path | str = CONSTANTS_PATH) -> dict:
    """Read the calibration file; a missing file means "compensate nothing"."""
    p = Path(path)
    if not p.exists():
        return {"schema": "arm-play-model/1", "constants_deg": {},
                "note": "no calibration file: compensation is inert"}
    return json.loads(p.read_text())


def correction_deg(joint: str, start_deg: float, target_deg: float,
                   constants: dict) -> float:
    """How far *past* the target this joint is expected to land, in degrees.

    Positive means "it ends up above the requested angle", so the caller should
    command that much less.  Direction is the sign of travel; a joint that is not
    moving gets 0.
    """
    travel = float(target_deg) - float(start_deg)
    if abs(travel) < MIN_TRAVEL_DEG:
        return 0.0
    row = (constants.get("constants_deg") or {}).get(joint)
    if not row:
        return 0.0
    key = "positive" if travel > 0 else "negative"
    value = row.get(key)
    return 0.0 if value is None else float(value)


def compensate(start_deg, target_deg, constants: dict) -> tuple[list[float], list[dict]]:
    """Offset ``target_deg`` so the landing is on the goal.

    ``start_deg``/``target_deg`` are the six joint angles as lists in ``JOINTS``
    order.  Returns ``(adjusted_target, applied)`` where ``applied`` lists only
    the joints that were actually moved, with the amount - so a caller can report
    it rather than hide it.

    Known edge: when the requested travel is SMALLER than the joint's play, the
    compensated command lies on the other side of ``start`` - it asks the joint to
    reverse.  That case is left in rather than clamped, deliberately: the aim loop
    asks for 0.5 deg corrections and the measured repeatability improved from
    4.5 mm to 1.05 mm with exactly this behaviour, so the clamp is not evidence-
    based.  The receipt makes the reversal visible (``commanded_deg`` on the far
    side of ``goal_deg``); if oscillation ever appears in an aim readout, a
    direction guard is the first thing to add.
    """
    start = [float(v) for v in start_deg]
    target = [float(v) for v in target_deg]
    adjusted, applied = list(target), []
    for index, name in enumerate(JOINTS):
        delta = correction_deg(name, start[index], target[index], constants)
        if delta == 0.0:
            continue
        adjusted[index] = target[index] - delta
        applied.append({"joint": name, "correction_deg": round(delta, 3),
                        "commanded_deg": round(adjusted[index], 3),
                        "goal_deg": round(target[index], 3)})
    return adjusted, applied


def receipt(applied: list[dict], constants: dict, bypassed: bool = False) -> dict:
    """The compensation as it rides in a move result: no hidden state."""
    return {"schema": "arm-play-model-receipt/1",
            "applied": bool(applied),
            "bypassed": bool(bypassed),
            "joints": applied,
            "calibrated_at": constants.get("measured_at"),
            "source": constants.get("source", "")}
