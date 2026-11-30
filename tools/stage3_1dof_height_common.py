"""1-DOF board-height estimators for the wrist camera (pure numpy/cv2, no mujoco).

The wrist camera is rigidly mounted to the tool and the printed board face is
planar, so the height of the tool above the board is one degree of freedom.  This
module holds every estimator Stage 3 evaluates, with no simulator dependency, so
the maths can be unit-tested against a synthetic plane:

* ``solve_plane_pose``  - planar PnP (both IPPE branches refined, lower residual
  wins, exactly the branch rule ``chess_sim.board_target.Board.solve`` uses).
  Feeding it two or more markers is method **A**; one marker is method **B**.
* ``charuco_points``    - ChArUco saddle corners from ``cv2.aruco.CharucoDetector``
  against the board definition that matches this print (method **C**).
* ``solve_plane_translation`` - method **D**, the 1-DOF path: the camera
  orientation is taken from telemetry and the plane pose is cached from the
  approach frame, so only the height is re-measured during the descent.

Frames
------
``board``: x = file a..h, y = rank 1..8, z out of the printed face, origin at
the board centre on that face, millimetres.

``cv camera``: ``X_cam = R @ X_board + t`` with ``X_cam`` in the standard OpenCV
frame (+x right, +y down, +z into the scene).  The camera's height above the
board is therefore ``(-R.T @ t)[2]``.

Corner pairing and the 180-degree face rotation
----------------------------------------------
``chess_sim.charuco_face.corners_mm`` declares where each marker sits on the
printed face.  The simulator renders that face **rotated 180 degrees in-plane**
relative to those declarations (``write_face`` maps the face with V inverted,
and the x axis goes with it).  A 180 degree in-plane rotation leaves the plane,
and therefore any height or range measurement, untouched - which is why every
solve in the repository, all of them height/range work, is unaffected and
nobody noticed.  Anything that uses board-frame x and y (the cached-plane
1-DOF method) is not unaffected: paired with the declared corners the fitted
camera pose comes back rotated 180 degrees, xy negated.

:func:`marker_corners_mm` returns the corners as the simulator actually draws
them, so a fitted pose lands in the true board frame.  Verified against
simulator ground truth in sim: a 7-marker view refits to (-46.06, +20.16,
142.22) mm against a true camera position of (-45.96, +20.13, 142.09) mm.
:func:`marker_square` reports the square the simulator draws a marker on, which
is the 180 degree image of the declared square.

Frame and units: all object points are millimetres, so ``solvePnP`` returns a
translation in millimetres and no scaling is applied anywhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from chess_sim.charuco_face import FIRST_ID, corners_mm, square_of

SQUARE_MM = 28.0
FIELD_MM = 8 * SQUARE_MM

#: docs/hardware.md, the authoritative grasp-height table (mm above the board).
GRASP_HEIGHT_MM = {
    "pawn": 22.4,
    "rook": 10.6,
    "knight": 18.5,
    "bishop": 20.2,
    "queen": 34.3,
    "king": 38.3,
}
#: Nominal tip height for a square with no piece on it.
EMPTY_HEIGHT_MM = 16.0

#: The wrist render is a perfect pinhole at ``ROBOT_WRIST_FOVY`` (reference mount,
#: 47 deg vertical).  f = 240 / tan(47/2 deg) = 551.9 px, measured on renders by
#: reprojecting detected marker corners through the simulator's own camera pose
#: (reports/stage3_1dof_height_20261130.md).  The rig's calibrated 831.9/833.0 px
#: describe a different domain (the undistorted real image at ~32 deg) and are
#: wrong by 1.5x if applied here - see ``RIG_INTRINSICS`` and the diagnostic
#: column the sweep reports.
RENDER_FOVY_DEG = 47.0
RENDER_INTRINSICS = (
    240.0 / math.tan(math.radians(RENDER_FOVY_DEG / 2.0)),
    240.0 / math.tan(math.radians(RENDER_FOVY_DEG / 2.0)),
    320.0,
    240.0,
)
#: The physical mount calibration, kept for the "wrong lens" diagnostic only.
RIG_INTRINSICS = (831.897, 833.014, 320.0, 240.0)


#: MuJoCo/OpenGL camera axes -> OpenCV camera axes (the project's FLIP).
FLIP = np.diag([1.0, -1.0, -1.0])


def camera_matrix(intrinsics) -> np.ndarray:
    """3x3 pinhole matrix from a (fx, fy, cx, cy) sequence, or pass-through for a matrix."""
    matrix = np.asarray(intrinsics, float)
    if matrix.shape == (3, 3):
        return matrix
    fx, fy, cx, cy = (float(v) for v in matrix.reshape(-1)[:4])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], float)


# ------------------------------------------------------------------ board layout
def parity(square: str) -> str:
    """'dark' or 'light' for a square, from the board layout in code.

    a1 is dark (``chess_sim.charuco_face.write_face``: ``dark if (col+rank)%2==0``),
    and the printed markers sit in the **light** squares only.
    """
    file_index = ord(square[0].lower()) - ord("a")
    rank_index = int(square[1:]) - 1
    if not (0 <= file_index < 8 and 0 <= rank_index < 8):
        raise ValueError(f"not a board square: {square!r}")
    return "dark" if (file_index + rank_index) % 2 == 0 else "light"


def carries_marker(square: str) -> bool:
    """True when the printed face carries a ChArUco marker in this square."""
    return parity(square) == "light"


def square_xy(square: str) -> tuple[float, float]:
    """Square centre in board millimetres (centred, y up)."""
    file_index = ord(square[0].lower()) - ord("a")
    rank_index = int(square[1:]) - 1
    return ((file_index + 0.5) * SQUARE_MM - 4.0 * SQUARE_MM,
            (rank_index + 0.5) * SQUARE_MM - 4.0 * SQUARE_MM)


def marker_square(marker_id: int) -> str | None:
    """Square the simulator draws a marker on (the 180 degree image of the declaration)."""
    square = square_of(int(marker_id))
    if square is None:
        return None
    col, rank = square
    return f"{chr(97 + (7 - col))}{(7 - rank) + 1}"


def declared_square(marker_id: int) -> str | None:
    """Square the printed artwork declares for a marker (``charuco_face.square_of``)."""
    square = square_of(int(marker_id))
    if square is None:
        return None
    col, rank = square
    return f"{chr(97 + col)}{rank + 1}"


def marker_corners_mm(marker_id: int) -> np.ndarray:
    """(4, 3) marker corners in board mm where the simulator draws them.

    ``cv2.aruco`` reports a marker's corners top-left, top-right, bottom-right,
    bottom-left as drawn in the image.  ``charuco_face.corners_mm`` is declared
    y-up; the render is that face rotated 180 degrees (see the module docstring),
    so both axes are negated here to pair with the image order.
    """
    corners = np.asarray(corners_mm(int(marker_id)), float)
    out = np.zeros((4, 3))
    out[:, 0] = -corners[:, 0]
    out[:, 1] = -corners[:, 1]
    return out


def marker_usable(marker_id: int) -> bool:
    """A marker that is on the printed face (ids 5..36) has known geometry."""
    return FIRST_ID <= int(marker_id) < FIRST_ID + 32 and square_of(int(marker_id)) is not None


# --------------------------------------------------------------- ChArUco corners
_CHARUCO = {}


def charuco_setup():
    """(board, detector, saddle_mm) for the print's ChArUco layout.

    Id ordering and ``legacyPattern`` are the ones verified 49/49 on the rendered
    print by ``tools/p4_real_charuco_solve.py``; the corner coordinates are
    OpenCV's own ``getChessboardCorners``, shifted to the centred board frame and
    flipped to the y-down convention the detector reports in.
    """
    if "board" in _CHARUCO:
        return _CHARUCO["board"], _CHARUCO["detector"], _CHARUCO["saddle"]
    n = 8
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    id_at = {square_of(m): m for m in range(FIRST_ID, FIRST_ID + 32)}
    order = []
    for image_row in range(n):
        rank = n - 1 - image_row
        for col in range(n):
            if (col + rank) % 2 == 0:
                continue
            order.append(id_at[(col, rank)])
    board = cv2.aruco.CharucoBoard((n, n), SQUARE_MM / 1000.0,
                                   (SQUARE_MM * 20.0 / 28.0) / 1000.0,
                                   dictionary, np.array(order, dtype=int))
    board.setLegacyPattern(True)
    detector = cv2.aruco.CharucoDetector(board)
    chess_points = np.asarray(board.getChessboardCorners(), float).reshape(-1, 3)
    shift = np.array([3.5 * SQUARE_MM, 3.5 * SQUARE_MM, 0.0]) / 1000.0
    saddle = {}
    for cid in range(len(chess_points)):
        q = (chess_points[cid] - shift) * 1000.0
        # the render is the declared face rotated 180 degrees, as for the markers
        saddle[cid] = np.array([-q[0], q[1], 0.0])
    _CHARUCO.update(board=board, detector=detector, saddle=saddle)
    return board, detector, saddle


@dataclass
class Detection:
    """One frame's board evidence."""
    markers: list = field(default_factory=list)      # [(id, (4,2) px)]
    charuco: list = field(default_factory=list)      # [(cid, (2,) px)]

    @property
    def marker_ids(self) -> list[int]:
        return [int(mid) for mid, _ in self.markers]

    @property
    def n_markers(self) -> int:
        return len(self.markers)

    @property
    def n_charuco(self) -> int:
        return len(self.charuco)

    @property
    def n_points(self) -> int:
        """Usable board points: every marker corner plus every ChArUco saddle."""
        return 4 * len(self.markers) + len(self.charuco)


def detect_board_points(frame_rgb: np.ndarray) -> Detection:
    """Marker quads (via the repo's detector) and ChArUco saddle corners in one frame."""
    from chess_sim import fiducials

    found = Detection()
    for detection in fiducials.detect_markers(np.asarray(frame_rgb)):
        marker_id = int(detection.marker_id)
        if not marker_usable(marker_id):
            continue
        found.markers.append((marker_id, np.asarray(detection.corners, float).reshape(4, 2)))
    bgr = cv2.cvtColor(np.asarray(frame_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    _, detector, _ = charuco_setup()
    charuco_corners, charuco_ids, _, _ = detector.detectBoard(bgr)
    if charuco_ids is not None and charuco_corners is not None:
        for cid, pixel in zip(charuco_ids.ravel(), charuco_corners.reshape(-1, 2)):
            found.charuco.append((int(cid), np.asarray(pixel, float)))
    return found


def markers_to_problem(markers) -> tuple[np.ndarray, np.ndarray]:
    """Stack [(id, quad)] into (object mm (N,3), image px (N,2))."""
    obj = np.vstack([marker_corners_mm(mid) for mid, _ in markers])
    img = np.vstack([np.asarray(quad, float).reshape(4, 2) for _, quad in markers])
    return obj, img


def charuco_to_problem(charuco) -> tuple[np.ndarray, np.ndarray]:
    _, _, saddle = charuco_setup()
    obj = np.vstack([saddle[cid][None, :] for cid, _ in charuco])
    img = np.vstack([np.asarray(px, float).reshape(1, 2) for _, px in charuco])
    return obj, img


# ------------------------------------------------------------------- estimation
def _rms(projected: np.ndarray, observed: np.ndarray) -> float:
    error = np.asarray(projected).reshape(-1, 2) - np.asarray(observed).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(error ** 2, axis=1))))


def solve_plane_pose(obj_mm: np.ndarray, img_px: np.ndarray, intrinsics) -> dict | None:
    """Planar PnP -> {R, t, camera_in_board_mm, rms_px, n_points}.

    ``cv2.SOLVEPNP_IPPE`` returns two valid poses for a planar target.  Both are
    refined with ``solvePnPRefineLM`` and the lower reprojection residual wins -
    the rule ``chess_sim.projection.pnp_tool_frame`` settled on after the first
    branch produced a 32 deg outlier (reports/rot_scan_20261127.md).
    """
    obj = np.asarray(obj_mm, float).reshape(-1, 3)
    img = np.asarray(img_px, float).reshape(-1, 2)
    if len(obj) < 4 or len(obj) != len(img):
        return None
    k = camera_matrix(intrinsics)
    try:
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, k, None,
                                                 flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if not ok or len(rvecs) == 0:
        return None
    # IPPE is the repository's planar solver and is exact on real marker geometry,
    # but it degrades badly on some synthetic or very oblique configurations.  If
    # its best branch is not a good fit, add the iterative solver's answer too and
    # let the residual decide; `solver` records which won.
    candidates = []
    refined = []
    for rvec, tvec in zip(rvecs, tvecs):
        refined.append((np.asarray(rvec, float).copy(), np.asarray(tvec, float).copy()))
        try:
            refined[-1] = cv2.solvePnPRefineLM(obj, img, k, np.zeros((1, 5)), rvec, tvec)
        except cv2.error:
            pass
    # keep the raw IPPE poses too: LM refinement on a nearly degenerate planar
    # target can walk a branch downhill into a worse minimum, and the noise-free
    # case must come back exact.
    for rvec, tvec in refined + [(r, t) for r, t in zip(rvecs, tvecs)]:
        rvec = np.asarray(rvec, float).reshape(3, 1)
        tvec = np.asarray(tvec, float).reshape(3, 1)
        projected, _ = cv2.projectPoints(obj, rvec, tvec, k, None)
        rms = _rms(projected.reshape(-1, 2), img)
        if not np.isfinite(rms):
            continue
        rotation = cv2.Rodrigues(rvec)[0]
        translation = np.asarray(tvec, float).ravel()
        candidates.append({
            "R": rotation,
            "t": translation,
            "camera_in_board_mm": -rotation.T @ translation,
            "rms_px": float(rms),
            "n_points": int(len(obj)),
        })
    if candidates and min(c["rms_px"] for c in candidates) > 1.0:
        try:
            ok_iter, rvec_i, tvec_i = cv2.solvePnP(obj, img, k, np.zeros((1, 5)),
                                                   flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            ok_iter = False
        if ok_iter:
            for rvec, tvec in ((rvec_i, tvec_i),):
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(obj, img, k, np.zeros((1, 5)),
                                                      rvec, tvec)
                except cv2.error:
                    pass
                rotation = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
                translation = np.asarray(tvec, float).ravel()
                projected = project_points(obj, rotation, translation, intrinsics)
                rms = _rms(projected, img)
                if np.isfinite(rms):
                    candidates.append({"R": rotation, "t": translation,
                                       "camera_in_board_mm": -rotation.T @ translation,
                                       "rms_px": float(rms), "n_points": int(len(obj)),
                                       "solver": "ITERATIVE"})
    if not candidates:
        return None
    # Physical prior, the one the plane-PnP docstring says the caller must carry:
    # the board's normal faces the camera, i.e. the camera sits above the plane.
    # Without it the two IPPE branches differ only by which side of the board the
    # camera is said to be on, and the height comes back with an unknown sign.
    above = [c for c in candidates if c["camera_in_board_mm"][2] > 0.0]
    pool = above or candidates
    best = min(pool, key=lambda c: c["rms_px"])
    best.setdefault("solver", "IPPE")
    return best


def camera_height_mm(pose: dict) -> float:
    """Camera height above the board plane, mm."""
    return float(pose["camera_in_board_mm"][2])


def project_points(obj_mm: np.ndarray, rotation: np.ndarray, translation: np.ndarray,
                   intrinsics) -> np.ndarray:
    k = camera_matrix(intrinsics)
    rvec = cv2.Rodrigues(np.asarray(rotation, float))[0]
    projected, _ = cv2.projectPoints(np.asarray(obj_mm, float).reshape(-1, 3), rvec,
                                     np.asarray(translation, float).reshape(3, 1), k, None)
    return projected.reshape(-1, 2)


def solve_plane_translation(rotation: np.ndarray, obj_mm: np.ndarray, img_px: np.ndarray,
                            intrinsics, fixed_xy=None) -> dict | None:
    """Method D: height-only fit with the camera orientation known.

    ``rotation`` maps board -> camera and comes from telemetry (orientation only;
    no FK translation is used).  With ``fixed_xy`` the camera's x/y are the plane
    pose cached at the approach frame and only its height is solved - the literal
    1-DOF proposition, identifiable from a single point.  Without it the full
    3-vector is solved, which needs at least two points.
    """
    obj = np.asarray(obj_mm, float).reshape(-1, 3)
    img = np.asarray(img_px, float).reshape(-1, 2)
    if len(obj) < 2 or len(obj) != len(img):
        return None
    rotation = np.asarray(rotation, float)
    k = camera_matrix(intrinsics)

    def residuals(values):
        # `values` carries the camera *height* (or the whole camera position).
        # PnP's tvec is not the camera position: X_cam = R (X_board - c), so
        # tvec = -R c.  Passing the position here was the bug that made every
        # residual in this function meaningless; see the probe in the report.
        if fixed_xy is not None:
            centre = np.array([float(fixed_xy[0]), float(fixed_xy[1]), float(values[0])])
        else:
            centre = np.asarray(values, float)
        translation = -(rotation @ centre)
        projected = project_points(obj, rotation, translation, intrinsics)
        return (projected - img).ravel()

    from scipy.optimize import least_squares

    # Coarse grid first: a zero seed can put a point behind the camera, where the
    # residual is not finite and every local solve refuses to start.  Stepping
    # the height across the whole working range costs nothing and always lands
    # in a finite basin.
    def cost_of(values):
        try:
            residuals(values)
            values = residuals(values)
        except Exception:
            return float("inf")
        if not np.all(np.isfinite(values)):
            return float("inf")
        return float(np.sqrt(np.mean(values ** 2)))

    # A camera measuring board height is physically a few centimetres to a few
    # hundred millimetres above the face.  Bounds keep a mirror or collapsed
    # solution from being reported as a measurement; a planar target can always
    # be explained by a far-away tilted pose with a small residual.
    if fixed_xy is not None:
        grid = [np.array([z]) for z in np.arange(20.0, 320.0, 5.0)]
        bounds = (np.array([15.0]), np.array([400.0]))
    else:
        grid = [np.array([0.0, 0.0, z]) for z in np.arange(20.0, 320.0, 5.0)]
        bounds = (np.array([-170.0, -170.0, 15.0]), np.array([170.0, 170.0, 400.0]))
    best = None
    for seed in grid:
        cost = cost_of(seed)
        if not np.isfinite(cost):
            continue
        if best is None or cost < best[0]:
            best = (cost, seed)
    if best is None:
        return None
    for seed in (best[1],):
        try:
            fit = least_squares(residuals, seed, xtol=1e-10, ftol=1e-10, bounds=bounds)
        except Exception:
            continue
        cost = float(np.sqrt(np.mean(fit.fun ** 2))) if np.all(np.isfinite(fit.fun)) else float("inf")
        if np.isfinite(cost) and cost < best[0]:
            best = (cost, fit.x)
    if best is None:
        return None
    cost, solution = best
    if fixed_xy is not None:
        centre = np.array([float(fixed_xy[0]), float(fixed_xy[1]), float(solution[0])])
    else:
        centre = np.asarray(solution, float)
    return {"t": -(rotation @ centre), "camera_in_board_mm": centre,
            "camera_centre_mm": centre,
            "camera_height_mm": float(centre[2]),
            "rms_px": float(cost), "n_points": int(len(obj))}


def tip_height_mm(camera_height: float, tool_rotation_world: np.ndarray,
                  camera_in_tool: np.ndarray) -> float:
    """Tip height from camera height: ``h_tip = h_cam - (R_tool @ t_cam_in_tool).z``.

    ``camera_in_tool`` is the calibration's 4x4 mount (camera -> tool) and
    ``tool_rotation_world`` maps tool -> world (telemetry/FK orientation only,
    never FK translation).
    """
    mount = np.asarray(camera_in_tool, float)
    offset = np.asarray(tool_rotation_world, float) @ mount[:3, 3]
    return float(camera_height - offset[2] * 1000.0)


def board_rotation_from_camera_xmat(cam_xmat: np.ndarray) -> np.ndarray:
    """board -> OpenCV camera rotation from the simulator's ``cam_xmat``.

    ``cam_xmat`` is the camera frame in world (columns are the camera's axes), so
    world -> camera is its transpose and the OpenCV conversion is ``FLIP``.  The
    board frame is the world frame with z shifted to the printed face.  Verified
    against planar PnP of a 7-marker view: 0.15 deg apart.
    """
    return FLIP @ np.asarray(cam_xmat, float).reshape(3, 3).T


def board_rotation_from_telemetry(tool_rotation_world: np.ndarray,
                                  camera_in_tool: np.ndarray) -> np.ndarray:
    """board -> camera rotation, given tool -> world and the calibrated mount.

    World is the board frame (the board is axis-aligned, z out of its face), so
    world -> board is the identity rotation: ``R_cam_board = (R_tool_world @ R_mount)^T``.
    """
    mount = np.asarray(camera_in_tool, float)
    camera_rotation_world = np.asarray(tool_rotation_world, float) @ mount[:3, :3]
    return camera_rotation_world.T


def percentiles(errors) -> dict:
    """p50/p95/max/mean/rms/n of a list of absolute errors (mm)."""
    values = np.asarray([abs(float(v)) for v in errors if v is not None
                         and np.isfinite(float(v))], float)
    if values.size == 0:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None, "rms": None}
    return {
        "n": int(values.size),
        "p50": round(float(np.percentile(values, 50)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "max": round(float(values.max()), 3),
        "mean": round(float(values.mean()), 3),
        "rms": round(float(np.sqrt(np.mean(values ** 2))), 3),
    }
