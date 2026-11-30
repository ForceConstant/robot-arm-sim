"""Task 27 plumbing: ``_execute_target`` grades what the arm achieved.

No MuJoCo: a stub kinematics maps 1 joint degree to 2 mm of tip travel, and a
fake bridge can land exactly, move half, or ignore a small command.  What is
pinned here is the wiring the sim matrix relies on:

* the report key ``achieved`` on every move result;
* ``GoalError`` with the report attached when ``min_dz_frac`` is missed;
* no new exception and identical pre-existing keys when no new key is sent;
* ``min_dz_frac`` outside ``mode=rel`` is a bad request, not a silent no-op.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

LIVE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIVE))
os.environ.setdefault("ROBOT_GRIPPER", "cad_parallel")
os.environ.setdefault("ROBOT_GRIPPER_ASSETS",
                      str(LIVE.parent / ".private" / "gripper-assets-5y"))
os.environ.setdefault("LIVE_CONFIG", str(LIVE / "live_config.json"))

from app import JOINTS, GoalError, Live  # noqa: E402

MM_PER_DEG = 2.0


class StubKinematics:
    """Tip = 2 mm per degree on the first three joints; identity frames."""

    limits: dict = {}

    def fk(self, joints):
        pose = np.eye(4)
        pose[:3, 3] = [float(joints[i]) * MM_PER_DEG / 1000.0 for i in range(3)]
        return pose

    def to_board(self, point_m):
        return np.asarray(point_m, dtype=float)

    def violations(self, joints):
        return []

    def report(self, joints):
        return {"joints_deg": [round(float(v), 2) for v in joints]}

    def board_mm(self):
        return {"origin_mm": [0.0, 0.0, 0.0]}


class FakeBridge:
    """A servo with a deadband, a gain, and a memory of every command."""

    def __init__(self, pose, *, deadband_deg=0.0, gain=1.0):
        self.pose = [float(v) for v in pose]
        self.deadband = float(deadband_deg)
        self.gain = float(gain)
        self.commands: list[list[float]] = []
        self.mode = "REMOTE"
        self.armed = True

    def state(self):
        return {"mode": self.mode, "armed": self.armed,
                "joints": {n: self.pose[i] for i, n in enumerate(JOINTS)},
                "limits": {}}

    def command(self, joints, **kwargs):
        goal = [float(v) for v in joints]
        delta = [g - p for g, p in zip(goal, self.pose)]
        if max(abs(d) for d in delta) >= self.deadband:
            self.pose = [p + self.gain * d for p, d in zip(self.pose, delta)]
        self.commands.append(list(self.pose))
        return {"ok": True}


class Harness:
    """``Live``'s move tail over a fake bridge and the stub kinematics."""

    _stream_to = Live._stream_to
    _take_up_request = Live._take_up_request
    _stream_with_take_up = Live._stream_with_take_up
    _take_up_receipt = staticmethod(Live._take_up_receipt)
    _execute_target = Live._execute_target
    _tip_mm = Live._tip_mm
    move = Live.move

    def __init__(self, bridge, config=None):
        self.config = {"speed_scale": 0.25, "backlash_take_up_deg": 0.0,
                       **(config or {})}
        self.command_seq = 0
        self.bridge = bridge
        self.kinematics = StubKinematics()
        self.frame_offset = SimpleNamespace(offset_deg=0.0)
        self.motion = threading.Lock()

    def jaw_frame(self):
        return np.eye(4)

    def _wrist_window(self):
        return None

    def _keep_in_check(self, joints):
        return None

    def _keep_in_problem(self, joints):
        return None

    def _excess(self, joints):
        return 0.0

    def pose_now(self):
        return {"tip_mm": self._tip_mm([self.bridge.pose[i] for i in range(6)])}

    def _require_remote(self):
        return self.bridge.state()

    def _refresh_limits(self, state):
        return None


ANCHOR = [0.0, -30.0, 20.0, 60.0, 0.0, 30.0]


def target_with_dz(dz_mm: float) -> list[float]:
    target = list(ANCHOR)
    target[2] += dz_mm / MM_PER_DEG
    return target


def test_default_move_still_passes_and_keeps_every_old_key():
    """Old behaviour: a leg that does not move keeps its 200 and its keys."""
    harness = Harness(FakeBridge(ANCHOR, deadband_deg=9.0),
                      {"move_tolerance_mm": 5.0})
    result = harness._execute_target(target_with_dz(5.0), list(ANCHOR),
                                     {"settle_deg": 0.7}, {"mode": "rel"},
                                     goal_mm=[0, 0, 5.0])
    for key in ("joints", "error_deg", "commands", "travel_deg", "needed_deg",
                "origin_deg", "take_up", "requested", "pose"):
        assert key in result, key
    assert result["achieved"]["within_goal"] is True       # the old pass
    assert result["achieved"]["frac_of_command"] == 0.0


def test_tolerance_smaller_than_the_step_flips_within_goal():
    """Same leg, two tolerances: the caller's number decides, not the mode."""
    tight = Harness(FakeBridge(ANCHOR, gain=0.5), {"move_tolerance_mm": 5.0})
    loose = Harness(FakeBridge(ANCHOR, gain=0.5), {"move_tolerance_mm": 5.0})
    goal = [0, 0, 5.0]
    short = tight._execute_target(target_with_dz(5.0), list(ANCHOR),
                                  {"settle_deg": 0.7, "tolerance_mm": 1.0},
                                  {"mode": "rel"}, goal_mm=goal)["achieved"]
    old = loose._execute_target(target_with_dz(5.0), list(ANCHOR),
                                {"settle_deg": 0.7},
                                {"mode": "rel"}, goal_mm=goal)["achieved"]
    assert short["achieved_mm"][2] < 0.9 * 5.0      # the leg really is short
    assert short["within_goal"] is False
    assert old["within_goal"] is True               # 5 mm budget still passes
    assert short["error_mm"] == old["error_mm"]


def test_min_dz_frac_refuses_a_leg_that_never_moved():
    harness = Harness(FakeBridge(ANCHOR, deadband_deg=9.0),
                      {"move_tolerance_mm": 5.0})
    with pytest.raises(GoalError) as caught:
        harness._execute_target(target_with_dz(5.0), list(ANCHOR),
                                {"settle_deg": 0.7, "tolerance_mm": 1.0,
                                 "min_dz_frac": 0.6},
                                {"mode": "rel"}, goal_mm=[0, 0, 5.0])
    report = caught.value.report
    assert report["achieved_mm"][2] == 0.0
    assert report["min_dz_frac"] == 0.6
    assert "0%" in str(caught.value)


def test_min_dz_frac_accepts_a_leg_that_did_the_work():
    harness = Harness(FakeBridge(ANCHOR), {"move_tolerance_mm": 5.0})
    result = harness._execute_target(target_with_dz(5.0), list(ANCHOR),
                                     {"settle_deg": 0.7, "tolerance_mm": 1.0,
                                      "min_dz_frac": 0.75},
                                     {"mode": "rel"}, goal_mm=[0, 0, 5.0])
    assert result["achieved"]["frac_of_command"] >= 0.75
    assert result["achieved"]["achieved_mm"][2] > 0.8 * 5.0


def test_min_dz_frac_outside_rel_is_a_bad_request():
    harness = Harness(FakeBridge(ANCHOR))
    with pytest.raises(ValueError):
        harness.move({"mode": "joint", "min_dz_frac": 0.5,
                      "joints": dict(zip(JOINTS, ANCHOR))})


def test_a_move_without_a_rel_command_grades_against_its_solved_target():
    """joint/xyz/aim moves: the command is the solved target pose itself."""
    harness = Harness(FakeBridge(ANCHOR), {"move_tolerance_mm": 5.0})
    result = harness._execute_target(target_with_dz(5.0), list(ANCHOR),
                                     {"settle_deg": 0.7}, {"mode": "joint"})
    achieved = result["achieved"]
    assert achieved["commanded_mm"][2] == pytest.approx(5.0, abs=0.2)
    assert achieved["frac_of_command"] > 0.75
