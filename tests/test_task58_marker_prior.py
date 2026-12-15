"""Task 58 seed-source contract for the marker-seeded square prior."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))

import square_prior  # noqa: E402


def _grid():
    # 9x9 board lattice at 10 px per mm-ish for a synthetic 28 mm pitch; the
    # square e4 (col 4, rank 3) has well-defined corners and centre.
    points = [[[100.0 + col * 20.0, 100.0 + rank * 20.0]
               for col in range(9)] for rank in range(9)]
    return {"points": points, "centres": []}


def _snap(source="marker_solve", measured=True, n_markers=4, age=0.1,
          with_board=True):
    markers = [{"id": 20 + i, "corners": [[0, 0], [1, 0], [1, 1], [0, 1]]}
               for i in range(n_markers)]
    board = None
    if with_board:
        board = {"pose_source": source, "measured": measured,
                 "rms_px": 0.4, "n_in_view": n_markers,
                 "rvec": [0.0, 0.0, 0.0], "tvec": [0.0, 0.0, 1.0]}
    camera = np.eye(4)
    camera[:3, 3] = [0.25, 0.0, 0.25]
    return {"result": {"pose_source": source, "prior_measured": measured,
                       "markers": markers, "board": board, "grid": _grid()},
            "age_s": age, "camera_pose_at_solve": camera}


def test_square_parse_and_quad():
    assert square_prior.parse_square("e4") == (4, 3)
    assert square_prior.parse_square("A1") == (0, 0)
    assert square_prior.parse_square("h8") == (7, 7)
    with pytest.raises(ValueError):
        square_prior.parse_square("i4")
    quad, centre = square_prior.quad_from_grid(_grid(), "e4")
    # e4 col 4 rank 3 -> (180,160)..(220,200)
    assert quad.shape == (4, 2)
    assert np.allclose(centre, [190.0, 170.0], atol=1e-6)


def test_marker_solve_prior_is_measured_and_matches_grid():
    payload = square_prior.prior_from_snapshot(_snap(), "e4")
    assert payload["ok"] is True
    assert payload["measured"] is True
    assert payload["seed_source"] == "marker_solve"
    quad, centre = square_prior.quad_from_grid(_grid(), "e4")
    assert payload["quad_px"] == [[180.0, 160.0], [200.0, 160.0],
                                  [200.0, 180.0], [180.0, 180.0]]
    assert payload["centre_px"] == [190.0, 170.0]
    assert np.linalg.norm(np.array(payload["centre_px"], float) - centre) < 5.0


@pytest.mark.parametrize("snap", [
    _snap(source="authority", measured=False, n_markers=2),
    _snap(source="marker_partial", measured=False, n_markers=2),
    _snap(source="marker_solve", measured=False, n_markers=3),
])
def test_non_measured_snapshot_is_refused(snap):
    payload = square_prior.prior_from_snapshot(snap, "e4")
    assert payload["ok"] is False
    assert payload["measured"] is False
    assert payload["quad_px"] is None
    assert payload["seed_source"] != "marker_solve"
    assert payload["reason"]


def test_stale_marker_prior_is_refused():
    payload = square_prior.prior_from_snapshot(_snap(age=5.0), "e4",
                                               max_age_s=1.5)
    assert payload["ok"] is False
    assert payload["measured"] is False
    assert payload["seed_source"] == "none"
    assert payload["state"] == "stale_marker_solve"
    assert payload["quad_px"] is None


def test_too_few_markers_is_refused():
    payload = square_prior.prior_from_snapshot(
        _snap(source="marker_solve", measured=True, n_markers=2), "e4")
    assert payload["ok"] is False
    assert payload["measured"] is False
    assert "need >= 3" in payload["reason"]


def test_marker_board_pose_only_from_measured_marker_snapshot():
    pose = square_prior.marker_board_pose_from_snapshot(_snap())
    assert pose is not None
    assert pose.source == "marker_solve"
    assert pose.usable is True
    assert pose.transform.shape == (4, 4)
    # tvec [0,0,1] in CV axes -> GL axes flips z, then camera translation adds
    assert np.allclose(pose.transform[:3, 3], [0.25, 0.0, -0.75], atol=1e-9)

    assert square_prior.marker_board_pose_from_snapshot(
        _snap(source="authority", measured=False)) is None
    assert square_prior.marker_board_pose_from_snapshot(
        _snap(age=5.0), max_age_s=1.5) is None
    assert square_prior.marker_board_pose_from_snapshot(
        _snap(n_markers=2)) is None
