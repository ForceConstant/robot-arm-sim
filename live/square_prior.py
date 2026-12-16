"""Same-frame marker-seeded square prior (task 58).

The edge detector's prior and the live aim readout must come from a marker
solve taken on the *same frame*.  The FK-lifted board authority is accurate at
home but ~20 mm off at 40 mm standoff (61.8 px on e4), so it is only a labelled,
non-measured fallback when fewer than three markers are visible.

Contract:
  * ``prior_from_snapshot`` returns ``ok=True, measured=True,
    seed_source="marker_solve"`` only for a fresh detector result whose board
    pose came from >=3 same-frame markers.
  * Anything else returns ``ok=False, measured=False`` with a ``seed_source``
    that is not presented as a measurement; callers must refuse it.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from chess_sim.board_authority import BoardPose

MIN_MARKERS = 3
SCHEMA = "square-prior/1"


def parse_square(square: str) -> tuple[int, int]:
    """``e4`` -> (col=4, rank=3); raises ValueError on anything else."""
    text = str(square).strip().lower()
    if len(text) != 2 or text[0] < "a" or text[0] > "h" or text[1] < "1" or text[1] > "8":
        raise ValueError(f"invalid square {square!r}")
    return ord(text[0]) - ord("a"), int(text[1]) - 1


def quad_from_grid(grid: dict, square: str) -> tuple[np.ndarray, np.ndarray]:
    """Square corners and centre (px) from ``Board.grid()['points']``."""
    col, rank = parse_square(square)
    try:
        pts = grid["points"]
        corners = np.array([pts[rank][col], pts[rank][col + 1],
                            pts[rank + 1][col + 1], pts[rank + 1][col]], float)
    except Exception as exc:                         # noqa: BLE001
        raise ValueError(f"grid has no square {square!r}") from exc
    return corners, corners.mean(axis=0)


def _source(result: dict) -> str:
    board = result.get("board") or {}
    return str(result.get("pose_source") or board.get("pose_source") or "none")


def prior_from_snapshot(snap: dict | None, square: str,
                        max_age_s: float = 1.5) -> dict:
    """Build the square-prior payload from an overlay snapshot."""
    parse_square(square)
    snap = snap or {}
    result = snap.get("result") or {}
    board = result.get("board") or {}
    source = _source(result)
    markers = result.get("markers") or []
    ids = sorted(int(m.get("id")) for m in markers if m.get("id") is not None)
    age = snap.get("age_s")
    age_f = None if age is None else round(float(age), 3)
    out = {
        "schema": SCHEMA,
        "ok": False,
        "measured": False,
        "seed_source": "none",
        "snapshot_source": source,
        "square": str(square).strip().lower(),
        "markers": len(markers),
        "ids": ids,
        "age_s": age_f,
        "rms_px": board.get("rms_px"),
        "centre_px": None,
        "quad_px": None,
        "reason": "",
    }
    if not bool(result.get("prior_measured")) or not bool(board.get("measured")):
        out["seed_source"] = "none" if source in ("marker_partial", "marker_solve", "none") else source
        out["reason"] = (f"no marker-seeded prior: {len(markers)} markers at last "
                         f"detection (need >= {MIN_MARKERS})")
        return out
    if source != "marker_solve":
        out["seed_source"] = "none"
        out["reason"] = f"last prior source is {source!r}, not a marker solve"
        return out
    if len(markers) < MIN_MARKERS:
        out["seed_source"] = "none"
        out["reason"] = f"only {len(markers)} markers in view (need >= {MIN_MARKERS})"
        return out
    if age is None or float(age) > float(max_age_s):
        out["seed_source"] = "none"
        out["state"] = "stale_marker_solve"
        out["reason"] = (f"marker prior is stale: {age_f if age_f is not None else 'unknown'} s "
                         f"(limit {float(max_age_s):.2f} s)")
        return out
    try:
        quad, centre = quad_from_grid(result.get("grid") or {}, square)
    except ValueError as exc:
        out["seed_source"] = "none"
        out["reason"] = str(exc)
        return out
    out.update({
        "ok": True,
        "measured": True,
        "seed_source": "marker_solve",
        "quad_px": [[round(float(x), 2), round(float(y), 2)] for x, y in quad],
        "centre_px": [round(float(centre[0]), 2), round(float(centre[1]), 2)],
    })
    return out


def marker_board_pose_from_snapshot(snap: dict | None,
                                    max_age_s: float = 1.5) -> BoardPose | None:
    """The live marker solve as a BoardPose in the arm-base frame, or None.

    Lifted through the calibrated camera pose paired with that frame.  Only a
    fresh >=3-marker detector solve qualifies; an authority/FK or partial seed
    returns None and callers must not treat it as measured.
    """
    snap = snap or {}
    result = snap.get("result") or {}
    board = result.get("board") or {}
    if (_source(result) != "marker_solve"
            or not bool(result.get("prior_measured"))
            or not bool(board.get("measured"))):
        return None
    if len(result.get("markers") or []) < MIN_MARKERS:
        return None
    age = snap.get("age_s")
    if age is None or float(age) > float(max_age_s):
        return None
    camera = snap.get("camera_pose_at_solve")
    if camera is None or "rvec" not in board or "tvec" not in board:
        return None
    try:
        rotation = cv2.Rodrigues(
            np.asarray(board["rvec"], float).reshape(3, 1))[0]
        T_cv_board = np.eye(4)
        T_cv_board[:3, :3] = rotation
        T_cv_board[:3, 3] = np.asarray(board["tvec"], float).reshape(3)
        D4 = np.diag([1.0, -1.0, -1.0, 1.0])
        T_cam_gl_board = D4 @ T_cv_board
        transform = np.asarray(camera, float) @ T_cam_gl_board
    except Exception:                                # noqa: BLE001
        return None
    ids = sorted(int(m.get("id")) for m in (result.get("markers") or [])
                 if m.get("id") is not None)
    return BoardPose(
        transform=transform,
        source="marker_solve",
        age_s=float(age),
        ts=time.time() - float(age),
        frame_id="marker-solve",
        quality={"rms_px": board.get("rms_px"), "n_markers": len(ids),
                 "ids": ids},
        stale=False,
        usable=True,
        degradation_mm=0.0,
        measurement_age_s=float(age),
    )

def marker_board_pose_from_snapshot_min(snap: dict | None, intrinsics,
                                         max_age_s: float = 1.5,
                                         min_markers: int = 2) -> BoardPose | None:
    """Same-frame marker BoardPose that also accepts a 2-marker solve.

    ``marker_board_pose_from_snapshot`` (3-marker rule) leaves the aim readout
    on a carried board frame at close standoff, where the FK-lifted authority
    pose can be ~10 mm off the printed markers in-plane: aim_board_mm then
    points at the wrong place and the aim servo homes ~10 mm off the visible
    square centre (measured 2026-12-16, d5 z60: 9.8 mm).  A 2-marker solve is
    noisier in plane tilt, but keeps the same-frame printed frame.
    """
    snap = snap or {}
    result = snap.get("result") or {}
    markers = result.get("markers") or []
    if len(markers) < int(min_markers):
        return None
    age = snap.get("age_s")
    if age is None or float(age) > float(max_age_s):
        return None
    camera = snap.get("camera_pose_at_solve")
    if camera is None:
        return None
    try:
        from chess_sim.charuco_face import CharucoLayout
        from chess_sim.projection import FLIP, pnp_tool_frame
        layout = CharucoLayout()
        obj, img, ids = [], [], []
        for m in markers:
            mid = int(m.get("id"))
            quad = np.asarray(layout.corners_mm(mid), float) / 1000.0
            obj.append(np.column_stack([quad, np.zeros(4)]))
            img.append(np.asarray(m.get("corners"), float).reshape(4, 2))
            ids.append(mid)
        solved = pnp_tool_frame(np.vstack(obj), np.vstack(img),
                                {"intrinsics": tuple(float(v) for v in intrinsics),
                                 "distortion": (0.0,) * 5})
        if solved is None:
            return None
        transform = solved[0]
        rotation = FLIP @ transform[:3, :3]
        tvec = (FLIP @ transform[:3, 3]).reshape(3, 1)
        rvec, _ = cv2.Rodrigues(rotation)
        T_cv_board = np.eye(4)
        T_cv_board[:3, :3] = cv2.Rodrigues(rvec)[0]
        T_cv_board[:3, 3] = tvec.ravel()
        D4 = np.diag([1.0, -1.0, -1.0, 1.0])
        T = np.asarray(camera, float) @ D4 @ T_cv_board
    except Exception:
        return None
    return BoardPose(
        transform=T,
        source="marker_solve",
        age_s=float(age),
        ts=time.time() - float(age),
        frame_id="marker-solve-2",
        quality={"rms_px": float(solved[1]) if len(solved) > 1 else None,
                 "n_markers": len(ids), "ids": ids},
        stale=False, usable=True, degradation_mm=0.0,
        measurement_age_s=float(age),
    )

