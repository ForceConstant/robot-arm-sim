"""Task 56: do not measure an arm that is still moving.

The task-50 IRL run (2026-12-08, ``reports/task50_irl_20261208.md`` 7) recorded
a confident-wrong edge lock of **28 mm at confidence 0.78** on the first frame
after a ``rel`` leg: the frame was sharp, the prior was 147 px off, and the arm
was still settling, so the image and the joint angles described different
poses.  ``capture_view`` already refuses that pair for hand-eye captures; this
module is the same rule as a reusable, testable helper so a measurement loop
can apply it before it believes a number.

Two things must agree between two reads taken ``interval_s`` apart:

* the joint readback (``SETTLE_DEG``), and
* the camera frame, when the caller supplies marker corners (``SETTLE_PX``).

Pure functions and an injectable clock: no camera, no bridge, no sleeping in a
unit test.
"""
from __future__ import annotations

import time

#: The same pair ``capture_view`` uses (2026-11-21): a 300 ms pair further
#: apart than this is a different pose, not a noisy one.
SETTLE_PX = 1.5
SETTLE_DEG = 0.4

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")


class SettleTimeout(RuntimeError):
    """Two reads never agreed inside the budget: the arm is not still."""


def _joint_delta(first: dict, second: dict) -> float:
    moved = 0.0
    for name in JOINTS:
        if name in first and name in second:
            moved = max(moved, abs(float(second[name]) - float(first[name])))
    return moved


def _marker_delta(first: dict, second: dict) -> float:
    moved = 0.0
    for marker_id, corners in second.items():
        if marker_id not in first:
            continue
        a = first[marker_id]
        b = corners
        if len(a) != len(b):
            continue
        for point_a, point_b in zip(a, b):
            moved = max(moved, abs(float(point_b[0]) - float(point_a[0])),
                        abs(float(point_b[1]) - float(point_a[1])))
    return moved


def agree(first: dict, second: dict, *, max_px: float = SETTLE_PX,
          max_deg: float = SETTLE_DEG) -> dict:
    """Compare two reads: ``{"joints": {name: deg}, "markers": {id: corners}}``.

    A read may omit ``markers``; only the joint term is then checked.  Returns
    the numbers and the verdict so a caller can report *why* it waited.
    """
    moved_deg = _joint_delta(first.get("joints") or {},
                             second.get("joints") or {})
    markers_first = first.get("markers") or {}
    markers_second = second.get("markers") or {}
    moved_px = _marker_delta(markers_first, markers_second)
    return {"moved_deg": round(moved_deg, 4),
            "moved_px": round(moved_px, 3),
            "settled": moved_deg <= max_deg and moved_px <= max_px}


def wait_settled(read, *, interval_s: float = 0.3, timeout_s: float = 6.0,
                 max_px: float = SETTLE_PX, max_deg: float = SETTLE_DEG,
                 sleep=time.sleep, clock=time.monotonic) -> tuple[dict, dict]:
    """Read until two consecutive reads agree, then return the newer one.

    ``read()`` returns ``{"joints": {...}, "markers": {...}}`` (markers may be
    ``None``).  Raises :class:`SettleTimeout` with the last disagreement rather
    than returning a moving read: a caller that ignores the verdict is exactly
    the failure this exists to stop.
    """
    started = clock()
    previous = read()
    last = {"moved_deg": float("inf"), "moved_px": float("inf"),
            "settled": False}
    while True:
        sleep(interval_s)
        current = read()
        last = agree(previous, current, max_px=max_px, max_deg=max_deg)
        if last["settled"]:
            return current, last
        if clock() - started >= timeout_s:
            raise SettleTimeout(
                "arm did not settle: joints moved "
                f"{last['moved_deg']:.2f} deg, markers {last['moved_px']:.2f} px "
                f"between reads ({last}, budget {timeout_s:.1f} s)")
        previous = current
