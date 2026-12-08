"""Regression: the mink roll multi-start prefers continuity, not cost noise.

Task #53.  On a warm c3 descent the console path (``MoveSolver.solve_tip`` ->
``_solve_multi_goal``) used to pick the wrist roll by cost alone.  At 110 mm the
four roll branches were identical in tip error to 0.01 mm and differed in cost
by 0.0008 mm; the strict ``<`` comparison then handed back the 155.385 deg
branch instead of the 43.362 deg one, a 112.17 deg wrist flip between two 10 mm
steps.  The fix keeps the candidate set and, when a previous solution is
supplied, picks the roll closest to it among candidates whose tip and approach
errors are within the accuracy band of the best.

Hermetic: a stub solver returns the exact four candidates measured on the
BC-250 (``reports/task38_solver_compare.json``, 2026-12-08).  No MuJoCo.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LIVE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIVE))

from solver import CONTINUITY_DEG, CONTINUITY_MM, MoveSolver  # noqa: E402

NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
         "wrist_roll", "gripper")


class _Kinematics:
    """Only the attributes the mink multi-start touches.

    ``limits`` is empty on purpose: ``tools/task38_solver_compare.py`` hands the
    solver the *prefixed* calibration limits (``so101:wrist_roll``), so the
    multi-start's unprefixed ``limits.get("wrist_roll")`` falls back to
    ``(-180, 180)``.  These candidates were measured on that path.
    """

    limits: dict = {}


def _result(roll: float, pos_mm: float, approach_deg: float, cost: float) -> dict:
    return {
        "joints_deg": {name: 0.0 for name in NAMES} | {"wrist_roll": round(roll, 3)},
        "position_error_mm": pos_mm,
        "approach_error_deg": approach_deg,
        "cost": cost,
        "starts": 1,
        "solver": "mink",
    }


class _StubMink:
    """Returns one canned candidate per seed roll, like ``MinkArm.solve``."""

    def __init__(self, table: dict[float, dict]):
        self.table = table
        self.calls: list[float] = []

    def solve(self, goal, seed_deg, span_deg=None, freeze_roll=False,
              roll_target_deg=None):
        self.calls.append(float(seed_deg[4]))
        return dict(self.table[round(float(seed_deg[4]), 3)])


#: The four candidates measured at c3 / tip 110 mm, warm-seeded from 43.215.
C3_110 = {
    43.215: _result(43.362, 0.39, 8.403, 0.0003904),
    178.0: _result(155.385, 0.39, 8.404, 0.0003896),
    133.215: _result(133.362, 0.39, 8.403, 0.0003904),
    -46.785: _result(-46.638, 0.39, 8.403, 0.0003904),
}
SEED = [-1.0, 10.0, -20.0, 105.0, 43.215, 38.4]


def solver_with(table: dict[float, dict]) -> MoveSolver:
    solver = MoveSolver(_Kinematics(), use_mink=False)
    solver._mink = _StubMink(table)
    solver.use_mink = True
    return solver


def test_continuity_beats_cost_noise():
    solver = solver_with(C3_110)
    pick = solver._solve_multi_goal(np.eye(4), SEED, None, False,
                                    prev_deg=SEED)
    assert pick["joints_deg"]["wrist_roll"] == 43.362
    assert abs(pick["joints_deg"]["wrist_roll"] - SEED[4]) < CONTINUITY_DEG + 1.0
    note = pick["continuity"]
    assert note["prev_roll_deg"] == 43.215
    assert note["roll_delta_deg"] == 0.147
    assert note["cost_margin_mm"] == pytest.approx(0.0008, abs=0.0002)
    assert note["in_band"] == 4
    assert pick["starts"] == 4


def test_no_previous_solution_keeps_cost_only():
    solver = solver_with(C3_110)
    pick = solver._solve_multi_goal(np.eye(4), SEED, None, False)
    assert pick["joints_deg"]["wrist_roll"] == 155.385
    assert "continuity" not in pick


def test_continuity_does_not_buy_a_worse_ik():
    # A far branch that is genuinely 4 mm better must still win.
    table = dict(C3_110)
    table[178.0] = _result(155.385, 0.10, 8.404, 0.0000100)
    solver = solver_with(table)
    pick = solver._solve_multi_goal(np.eye(4), SEED, None, False,
                                    prev_deg=SEED)
    assert pick["joints_deg"]["wrist_roll"] == 155.385
    assert pick["position_error_mm"] == 0.1


def test_band_is_the_documented_size():
    # The guard may only trade this much accuracy for continuity.
    assert 0.0 < CONTINUITY_MM <= 0.5
    assert 0.0 < CONTINUITY_DEG <= 0.5
