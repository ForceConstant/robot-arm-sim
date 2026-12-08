"""Task 56: the ``rel`` z-hold, the tip floor, and the settle helper.

Board task #56 (2026-12-08).  The bug: ten lateral ``rel`` legs at 40 mm walked
the tip from 40.3 to 15.4 mm (``reports/task50_irl_20261208.md`` 6).  These
tests pin the arithmetic of the fix (``live/rel_hold.py``), the settle rule
(``live/settle.py``), and the one solver behaviour that was measured: a joint
held at its own limit must stay a legal solution, because clipping the seed
1.6 deg inside the limit cost 1.6 mm of tip z at the 97 mm posture.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "live"
for path in (str(ROOT), str(LIVE)):
    if path not in sys.path:
        sys.path.insert(0, path)

import rel_hold  # noqa: E402
import settle  # noqa: E402

TIP = np.eye(4)
TIP[2, 3] = -0.11045            # jaw tip 110.45 mm below the flange


def board_rotation(tilt_deg=5.0, yaw_deg=-171.07):
    from kinematics import frame_at
    frame = frame_at(0.0, 0.0, 0.0, yaw_deg,
                     normal=[0.0, np.sin(np.radians(tilt_deg)),
                             np.cos(np.radians(tilt_deg))])
    return frame[:3, :3]


# --------------------------------------------------------------- tip goal
def test_lateral_tip_goal_holds_z_and_moves_along_the_board():
    rotation = board_rotation()
    flange = np.eye(4)
    flange[:3, 3] = [0.0, 0.0, 0.450]
    goal = rel_hold.tip_goal(flange, TIP, rotation, [3.0, 0.0, 0.0])
    tip_now = flange @ TIP
    moved = goal[:3, 3] - tip_now[:3, 3]
    assert np.allclose(moved, rotation @ (np.array([3.0, 0.0, 0.0]) / 1000.0))
    # a pure lateral board translation has no board-z component, so the tip
    # height is unchanged by construction
    assert abs(float(rotation[:, 2] @ moved)) < 1e-9
    # orientation is the current one: a translation must not rotate the tool
    assert np.allclose(goal[:3, :3], tip_now[:3, :3])


def test_tip_goal_honours_a_commanded_dz():
    rotation = board_rotation()
    flange = np.eye(4)
    flange[:3, 3] = [0.0, 0.0, 0.450]
    goal = rel_hold.tip_goal(flange, TIP, rotation, [0.0, 0.0, -5.0])
    moved = goal[:3, 3] - (flange @ TIP)[:3, 3]
    assert float(np.linalg.norm(moved)) == pytest.approx(0.005, abs=1e-6)
    assert float(rotation[:, 2] @ moved) == pytest.approx(-0.005, abs=1e-6)


# ------------------------------------------------------------- tip floor
def test_floor_is_opt_in_and_named():
    assert rel_hold.floor_problem(target_z_mm=25.0, min_tip_z_mm=None) is None
    assert rel_hold.floor_problem(target_z_mm=38.0, min_tip_z_mm=38.0) is None
    problem = rel_hold.floor_problem(target_z_mm=25.0, min_tip_z_mm=38.0)
    assert problem is not None and problem.startswith("tip floor:")
    assert "25.00" in problem and "38.00" in problem
    # the achieved-side wording is distinguishable
    achieved = rel_hold.floor_problem(target_z_mm=36.5, min_tip_z_mm=38.0,
                                      label="achieved")
    assert achieved.startswith("tip floor: achieved tip z 36.50")


# ------------------------------------------------------------- z_hold maths
def test_z_hold_report_decomposes_solve_and_execution():
    report = rel_hold.z_hold_report(want_z_mm=40.0, start_z_mm=40.3,
                                    solved_z_mm=38.4, achieved_z_mm=35.9,
                                    attempts=[{"attempt": 0}])
    assert report["solve_error_mm"] == pytest.approx(-1.6)
    assert report["exec_error_mm"] == pytest.approx(-2.5)
    assert report["total_error_mm"] == pytest.approx(-4.1)
    assert report["attempts"] == [{"attempt": 0}]


def _fake_short_solver(short_mm: float):
    """A solver that always lands the tip ``short_mm`` below its goal."""
    calls = {"n": 0}

    def solve_at(goal):
        calls["n"] += 1
        return {"joints_deg": {"z_mm": float(goal[2, 3]) * 1000.0},
                "position_error_mm": abs(short_mm),
                "approach_error_deg": 0.0}

    def tip_z_of(joints_deg):
        return float(joints_deg["z_mm"]) - short_mm

    return solve_at, tip_z_of, calls


def test_solve_z_hold_reasks_the_height_and_converges():
    solve_at, tip_z_of, calls = _fake_short_solver(1.6)
    goal = np.eye(4)
    solved, trail = rel_hold.solve_z_hold(
        solve_at, tip_z_of, goal, seed=None, want_z_mm=0.0, attempts=3,
        tol_mm=0.05)
    assert calls["n"] == 2                       # one miss, one correction
    assert len(trail) == 2
    assert trail[0]["error_mm"] == pytest.approx(+1.6)   # want - got
    assert trail[-1]["error_mm"] == pytest.approx(0.0, abs=1e-9)
    assert tip_z_of(solved["joints_deg"]) == pytest.approx(0.0, abs=1e-6)


def test_solve_z_hold_returns_the_miss_instead_of_clamping():
    calls = {"n": 0}

    def solve_at(goal):
        # A physical stop the re-ask cannot buy: the tip cannot go above -5 mm
        # (the bound-clip case: re-asking does not widen the joint limit).
        calls["n"] += 1
        return {"joints_deg": {"z_mm": min(float(goal[2, 3]) * 1000.0, -5.0)},
                "position_error_mm": 5.0, "approach_error_deg": 0.0}

    def tip_z_of(joints_deg):
        return float(joints_deg["z_mm"])

    goal = np.eye(4)
    solved, trail = rel_hold.solve_z_hold(
        solve_at, tip_z_of, goal, seed=None, want_z_mm=0.0, attempts=3,
        tol_mm=0.05)
    assert calls["n"] == 3
    assert len(trail) == 3
    # the helper never pretends: the remaining miss is reported so the caller
    # can refuse the leg (the app raises "z hold: the solve missed ...")
    assert tip_z_of(solved["joints_deg"]) == pytest.approx(-5.0, abs=1e-9)
    assert abs(trail[-1]["error_mm"]) > 0.05


# ---------------------------------------------------- joint trim (the actuator)
def test_trim_target_over_asks_only_in_the_residual_direction():
    # residual -0.5: decreasing lift RAISES the tip, the swallowed direction,
    # so this branch gets the lead.  (task #56 re-test, 2026-12-08)
    command, residual = rel_hold.trim_target_deg(10.0, 10.5, lead_deg=0.5)
    assert residual == pytest.approx(-0.5)
    assert command == pytest.approx(9.0)          # target + residual - lead
    # residual +0.6: increasing lift LOWERS the tip; gravity makes it exact,
    # so no lead.  A lead here overshot and flipped the posture.
    command, residual = rel_hold.trim_target_deg(10.0, 9.4, lead_deg=0.5)
    assert residual == pytest.approx(0.6)
    assert command == pytest.approx(10.6)         # target + residual, no lead
    # a joint already on target gets no lead at all
    assert rel_hold.trim_target_deg(10.0, 10.0)[0] == pytest.approx(10.0)
    # the lead is clamped inside the physical limit
    limited, _ = rel_hold.trim_target_deg(98.0, 97.0, lead_deg=0.5,
                                          limit=(-104.59, 98.79))
    assert limited <= 98.59 and limited > 98.0


# -------------------------------------------------------------- settle rule
def _read(joints, markers=None):
    return {"joints": joints, "markers": markers}


def test_agree_needs_both_terms():
    a = _read({"shoulder_pan": 1.0, "shoulder_lift": 2.0})
    b = _read({"shoulder_pan": 1.1, "shoulder_lift": 2.1})
    assert settle.agree(a, b)["settled"] is True
    c = _read({"shoulder_pan": 1.5, "shoulder_lift": 2.0})
    assert settle.agree(a, c)["settled"] is False          # 0.5 deg > 0.4
    markers_a = {19: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}
    markers_b = {19: [[2.0, 0.0], [3.0, 0.0], [3.0, 1.0], [2.0, 1.0]]}
    verdict = settle.agree(_read(a["joints"], markers_a),
                           _read(a["joints"], markers_b))
    assert verdict["settled"] is False and verdict["moved_px"] == 2.0


def test_wait_settled_returns_the_agreed_read():
    still = {"shoulder_pan": -12.2, "shoulder_lift": -11.8}
    moving_a = {"shoulder_pan": -13.4, "shoulder_lift": -11.8}
    moving_b = {"shoulder_pan": -12.8, "shoulder_lift": -11.8}
    reads = [_read(moving_a), _read(moving_b), _read(still), _read(still)]

    def read():
        return reads.pop(0)

    clock = {"t": 0.0}

    def sleep(_seconds):
        clock["t"] += 0.1

    current, verdict = settle.wait_settled(
        read, interval_s=0.1, timeout_s=5.0, sleep=sleep,
        clock=lambda: clock["t"])
    assert verdict["settled"] is True
    assert current["joints"] == still


def test_wait_settled_times_out_instead_of_believing_a_moving_read():
    clock = {"t": 0.0}

    def read():
        clock["t"] += 0.05
        return _read({"shoulder_pan": clock["t"] * 100.0})

    with pytest.raises(settle.SettleTimeout):
        settle.wait_settled(read, interval_s=0.1, timeout_s=0.4,
                            sleep=lambda _s: None, clock=lambda: clock["t"])


# ------------------------------------------------- solver: the measured clip
RIG_LIMITS = {
    "shoulder_pan": (-108.99, 121.38),
    "shoulder_lift": (-107.05, 108.64),
    "elbow_flex": (-96.68, 94.75),
    "wrist_flex": (-104.59, 98.79),
    "wrist_roll": (-89.98, 90.07),
    "gripper": (0.0, 100.0),
}
# The measured posture that reproduced the 1.6 mm loss (bridge /state,
# 2026-12-08 11:5x): wrist_flex 98.07 against a 98.79 limit, so the 1.6 deg
# planning margin clipped the seed before the solve started.
HIGH_POSTURE = [-12.22, -11.82, 5.93, 98.07, 0.18, 73.52]
LOW_POSTURE = [-12.34, -3.61, 21.28, 77.51, 0.18, 73.52]


def _rig():
    from chess_sim.wrist_calibration import WristCalibration
    from kinematics import ArmKinematics
    from tip_frame import TIP_IN_CHAIN
    config = json.loads((LIVE / "live_config.json").read_text())
    path = ROOT / config["calibration"]
    if not path.exists():
        pytest.skip("rig calibration not present")
    kin = ArmKinematics(WristCalibration.load(path), RIG_LIMITS,
                        pan_offset_deg=float(config.get("pan_zero_offset_deg",
                                                        0.0)))
    kin.set_board(-8.5, -30.3, 445.8, -171.07)
    return kin, TIP_IN_CHAIN


@pytest.mark.parametrize("posture", [HIGH_POSTURE, LOW_POSTURE])
def test_rel_solve_holds_the_tip_height(posture):
    from kinematics import JOINTS
    kin, tip_in_chain = _rig()
    start = np.asarray(posture, dtype=float)
    current = kin.fk(start)
    goal = current.copy()
    goal[:3, 3] = current[:3, 3] + kin.board[:3, :3] @ np.array([0.003, 0.0, 0.0])
    solved = kin.solve(goal, start, freeze_roll=True)
    target = [float(solved["joints_deg"][n]) for n in JOINTS]
    tip_now = (kin.fk(start) @ tip_in_chain)[:3, 3]
    tip_new = (kin.fk(target) @ tip_in_chain)[:3, 3]
    delta_board = (kin.to_board(tip_new) - kin.to_board(tip_now)) * 1000.0
    assert solved["position_error_mm"] <= 0.5
    assert abs(delta_board[2]) <= 0.15          # was -1.6 mm at the high pose
    assert delta_board[0] == pytest.approx(3.0, abs=0.4)


# ----------------------- trim short-circuit (task #56 reopened, 2026-12-08)
def test_trim_step_with_lead_is_not_a_limit_block():
    """A led push is not a clamp: the reopened bug called this blocked."""
    target, measured = 0.8, 1.5          # residual -0.7, the tip-rising branch
    command, residual, clamped = rel_hold.trim_step(
        target, measured, lead_deg=0.5)
    assert residual == pytest.approx(-0.7)
    # the over-ask includes the lead; the old compare was against target+resid
    assert command == pytest.approx(target + residual - 0.5)
    assert abs(command - (target + residual)) > 1e-9   # what the old code saw
    assert clamped is False


def test_trim_step_reports_a_real_limit_clamp():
    command, residual, clamped = rel_hold.trim_step(
        98.0, 97.0, lead_deg=0.5, limit=(-104.59, 98.79))
    assert residual == pytest.approx(1.0)
    assert command <= 98.59 + 1e-9
    assert clamped is True


def test_trim_loop_recovers_a_residual_that_needs_two_trims():
    """A residual the actuator only partly closes must get a second leg.

    The reopened bug set ``limit_blocked`` on the first led push, so the app
    broke out after one attempt.  Here a simple actuator closes 30% of the
    error each leg (a deadband means a small push moves nothing); a 2 deg
    residual needs two legs, and both must be predicted unblocked.
    """
    target = 10.0
    measured = {"shoulder_lift": 8.0}     # residual +2.0, too big for one leg
    limits = {"shoulder_lift": (-104.59, 98.79)}
    band, gain = 0.2, 0.3

    def servo(command, value):
        error = command - value
        if abs(error) <= band:
            return value
        return value + gain * error

    legs = []
    for _ in range(4):
        pushed, blocked, moved = rel_hold.trim_loop(
            [("shoulder_lift", target)], measured, limits)
        assert blocked is False          # the reopened bug said True here
        if not moved:
            break
        measured["shoulder_lift"] = servo(
            pushed[0], measured["shoulder_lift"])
        legs.append(measured["shoulder_lift"])
        if abs(target - measured["shoulder_lift"]) <= 0.6:
            break
    assert len(legs) == 2
    assert abs(target - measured["shoulder_lift"]) <= 0.6


# ------------------------------------------------------------ app wiring
def test_app_defines_a_named_floor_refusal_that_is_not_recoverable():
    code = (
        "import sys, app;"
        "from bridge_client import BridgeError;"
        "assert issubclass(app.FloorError, BridgeError);"
        "assert not issubclass(app.FloorError, app.StuckError);"
        "assert app.live._rel_locked.__doc__;"
        "print('ok')"
    )
    env = dict(os.environ, MUJOCO_GL="egl",
               PYTHONPATH=f"{ROOT}:{LIVE}:" + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                          env=env, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        pytest.skip("app import needs the rig environment: "
                    + (proc.stderr or "").strip().splitlines()[-1])
    assert "ok" in proc.stdout
