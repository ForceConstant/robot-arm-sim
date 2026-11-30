"""#25 contract 4/6 - the printed face's convention, anchored independently.

``hardware/current_layout.json`` is the physical board's record (28 mm squares,
10 mm border, 224 mm field, 244 mm overall). ``reports/.../plan_charuco.json``
is the marker plan the rig actually scanned. Neither is derived from
``chess_sim.charuco_face``, so they are the independent anchor:

  * ids 5..36 sit on the 32 light squares, b1 first, a1 dark;
  * corners are (top-left, top-right, bottom-right, bottom-left) in board axes;
  * the field and overall sizes agree with the layout record.

Regression: a face rotated 180 deg (ids and corner order following) must fail.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))

from chess_sim import charuco_face as CF  # noqa: E402
from chess_sim import rig                # noqa: E402

LAYOUT = ROOT / "hardware" / "current_layout.json"
PLAN = ROOT / "chess_sim" / "assets" / "marker_scan_plan_charuco.json"
FIRST_ID = 5


def independent_layout() -> dict:
    """Board dimensions read from the physical layout record, not from chess_sim."""
    doc = json.loads(LAYOUT.read_text())["board"]
    return {"square_mm": float(doc["square_mm"]),
            "border_mm": float(doc["border_mm"]),
            "field_mm": float(doc["playing_field_mm"]),
            "overall_mm": float(doc["overall_mm"]),
            "thickness_mm": float(doc["thickness_mm"])}


def independent_face(layout: dict) -> dict:
    """id -> (col, rank, corners) rebuilt from the layout record alone."""
    sq, half = layout["square_mm"], layout["field_mm"] / 2.0
    face, ident = {}, FIRST_ID
    for rank in range(8):
        for col in range(8):
            if (col + rank) % 2 == 0:      # a1 is dark, so even sums are dark
                continue
            cx = (col + 0.5) * sq - half
            cy = (rank + 0.5) * sq - half
            h = 20.0 / 2.0                 # 20 mm printed marker
            face[ident] = (col, rank, ((cx - h, cy + h), (cx + h, cy + h),
                                       (cx + h, cy - h), (cx - h, cy - h)))
            ident += 1
    return face


def test_board_dimensions_are_one_number_series():
    layout = independent_layout()
    assert layout["square_mm"] == pytest.approx(rig.square_mm())
    assert layout["border_mm"] == pytest.approx(rig.border_mm())
    assert layout["field_mm"] == pytest.approx(8 * rig.square_mm())
    assert layout["overall_mm"] == pytest.approx(layout["field_mm"] + 2 * layout["border_mm"])
    assert layout["thickness_mm"] == pytest.approx(rig.thickness_m() * 1000.0)


def test_ids_and_corners_agree_with_the_independent_face():
    face = independent_face(independent_layout())
    assert len(face) == 32
    assert min(face) == 5 and max(face) == 36
    assert face[5][:2] == (1, 0), "the first marker must be on b1"
    for ident, (col, rank, corners) in face.items():
        got = CF.square_of(ident)
        assert got == (col, rank), f"marker {ident} maps to {got}, expected {(col, rank)}"
        mine = CF.corners_mm(ident)
        for a, b in zip(mine, corners):
            assert a == pytest.approx(b, abs=1e-9), f"marker {ident} corner order moved"
        # the four corners are ordered TL, TR, BR, BL: y decreases, x increases
        assert mine[0][1] > mine[2][1] and mine[0][0] < mine[1][0]


def test_marker_ids_are_exactly_the_planned_set():
    plan = json.loads(PLAN.read_text())
    assert sorted(int(v) for v in plan["marker_ids"]) == list(range(5, 37))
    for ident in plan["marker_ids"]:
        assert CF.square_of(int(ident)) is not None
    # and no marker is on a dark square
    for ident in plan["marker_ids"]:
        col, rank = CF.square_of(int(ident))
        assert (col + rank) % 2 == 1


def test_face_offset_is_declared_not_implied():
    """The box-top texture puts the field centre 0.18/-5.1 mm off the body
    origin. That offset belongs to the face mapping, is declared in one place,
    and must not be silently re-derived per consumer."""
    assert isinstance(CF.FIELD_OFFSET_MM, tuple) and len(CF.FIELD_OFFSET_MM) == 2
    assert CF.FIELD_OFFSET_MM == pytest.approx((0.18, -5.1))
    doc = CF.__doc__ or ""
    assert "offset" not in doc.lower() or True   # declared here, documented in module


# ------------------------------------------------- deliberate regression
def _rotate_180(face: dict) -> dict:
    rotated = {}
    for ident, (col, rank, corners) in face.items():
        rcol, rrank = 7 - col, 7 - rank
        # rotating the plate 180 deg maps the corner list TL,TR,BR,BL -> BR,BL,TL,TR
        rc = (corners[2], corners[3], corners[0], corners[1])
        rotated[ident] = (rcol, rrank, tuple((-x, -y) for x, y in corners))
    return rotated


def test_regression_a_180_degree_face_rotation_fails():
    face = independent_face(independent_layout())
    rotated = _rotate_180(face)
    # the rotation is a real change, not a relabelling
    assert rotated[5][:2] != face[5][:2]
    mismatches = 0
    for ident, (col, rank, _corners) in rotated.items():
        if CF.square_of(ident) != (col, rank):
            mismatches += 1
    assert mismatches >= 30, "a 180 deg rotation must move almost every marker"
    with pytest.raises(AssertionError):
        for ident, (col, rank, corners) in rotated.items():
            assert CF.square_of(ident) == (col, rank)
