"""Home tolerance decision (Brian, 2026-11-28).

Exact centring is not required: the stored recovery pose is a repeatable wrist-
camera starting point, and the arm places its own pieces. The 2026-11-27 board
re-registration moved the same physical pose from ~13 mm to ~29 mm in board
coordinates, which falsely failed the old 20 mm gate. These tests pin both the
chosen tolerance and the fact that height is still checked.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

HOME_ARM = Path(__file__).resolve().parents[1] / "tools" / "home_arm.py"
_spec = importlib.util.spec_from_file_location("home_arm", HOME_ARM)
home_arm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(home_arm)


def test_lateral_tolerance_is_50_mm():
    assert home_arm.CENTRE_TOLERANCE_MM == 50.0


def test_height_tolerance_unchanged_at_20_mm():
    assert home_arm.HEIGHT_TOLERANCE_MM == 20.0


def test_current_board_offset_passes_without_widening_further():
    # Reproduced read-only 2026-11-28: same world tip reads 29.3 mm lateral
    # under the re-pinned board, with z 120.4 mm.
    ok, line = home_arm.report("pin:", [18.7, -22.6, 120.4])
    assert ok, line
    assert "29.3 mm from centre" in line


def test_genuinely_wrong_pose_still_fails():
    # 60 mm lateral is beyond the decision and must remain a failure.
    ok, line = home_arm.report("pin:", [60.0, 0.0, 120.0])
    assert not ok
    assert "60.0 mm from centre" in line


def test_height_still_matters():
    # Large lateral offset is allowed; being ~30 mm off in z is not.
    ok, line = home_arm.report("pin:", [10.0, 10.0, 140.0])
    assert not ok
