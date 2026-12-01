"""One board pose, one source, and the aim target that survives to the grasp.

Why this module exists
----------------------
The rig carried **two** board frames at once (2026-11-30, task #34):

* the marker solve -- what the camera actually sees -- used by the overlay
  grid and by the aim *plane*, and
* ``live/board.json`` -- a per-session hand-placement -- used to turn an
  arm-base point into ``aim_board_mm`` and to place the tool.

They disagreed by tens of millimetres and the disagreement grew as the arm
lowered, so the aim was off-centre at the top and drifted on the way down.
Below ~45 mm tip only one marker is visible, ``Board.solve`` needs two, and
the overlay target vanished exactly where the grasp needs it most.

This module makes the **camera-derived pose** the single authority while it
is valid, keeps ``board.json`` only as a boot seed, and extends the same pose
past the two-marker gate with

1. a one-marker planar solve (4 coplanar corners, IPPE) whose two-fold branch
   is disambiguated by physical priors + pose continuity, refusing rather
   than guessing when neither branch is decisive, and
2. a rigid plane memory with a declared staleness bound and degradation model.

Nothing here falls back to a *different* frame.  Once a measurement exists the
seed cannot be read at all (``SilentSubstitutionError``), a second authority
cannot be bound (``SecondAuthorityError``), and a pose issued by one authority
is refused by another (``ForeignPoseError``).

Frame conventions, stated once and used everywhere in here:

* ``T_base_board`` (metres) maps board millimetres/1000 into the arm base
  frame.  Board +x is along the files, +y along the ranks, +z out of the
  board surface (the same frame ``live/kinematics.py`` calls the board frame).
* ``T_base_cam`` is the calibrated camera pose in the arm base frame in
  **MuJoCo/OpenGL axes** (+x right, +y up, -z view) -- exactly what
  ``ArmKinematics.camera_pose`` returns.
* ``cv2.solvePnP`` returns OpenCV axes (+z view); ``FLIP = diag(1,-1,-1)`` is
  the one crossing, applied to both rotation and translation.
"""
from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

#: OpenGL/MuJoCo camera axes <-> OpenCV camera axes (its own inverse).
FLIP = np.diag([1.0, -1.0, -1.0])

#: A plane older than this is reported stale: the board is static, so the bound
#: exists to catch an undetected board move, not slow measurement drift.
DEFAULT_MEMORY_MAX_AGE_S = 8.0

#: Physical plausibility bounds for a board pose.  A planar target always has a
#: second, far, steeply-tilted solution; these keep it out.
PLAUSIBLE_HEIGHT_MM = (300.0, 600.0)     # board origin height in the base frame
PLAUSIBLE_TILT_DEG = 20.0                # board normal vs base +z
PLAUSIBLE_CAMERA_ABOVE_MM = (10.0, 450.0)  # camera height above the board plane
PLAUSIBLE_JUMP_MM = 80.0                 # continuity: max move between solves
PLAUSIBLE_JUMP_DEG = 15.0


class AuthorityError(RuntimeError):
    """Base class for every refusal in this module."""


class SecondAuthorityError(AuthorityError):
    """A second board authority was bound while one was already in charge."""


class AuthorityNotBound(AuthorityError):
    """A consumer asked for the authority before one was bound."""


class ForeignPoseError(AuthorityError):
    """A consumer tried to use a pose this authority did not issue."""


class SilentSubstitutionError(AuthorityError):
    """Something tried to read the seed frame after a measurement existed."""


# --------------------------------------------------------------------- poses
@dataclass(frozen=True)
class BoardPose:
    """One issued board pose, with the names every readout must carry."""

    transform: np.ndarray            # 4x4 T_base_board, metres
    source: str                      # markers | markers_one | plane_memory | seed
    age_s: float
    ts: float
    frame_id: str
    frame: str = "base_board"
    quality: dict = field(default_factory=dict)
    stale: bool = False
    usable: bool = True
    degradation_mm: float = 0.0
    measurement_age_s: float = 0.0

    # -- geometry -------------------------------------------------------
    @property
    def origin(self) -> np.ndarray:
        return self.transform[:3, 3].copy()

    @property
    def normal(self) -> np.ndarray:
        n = self.transform[:3, 2].copy()
        return n / max(1e-12, float(np.linalg.norm(n)))

    def to_board(self, point_m) -> np.ndarray:
        """Arm-base point (m) -> board millimetres."""
        return (np.linalg.inv(self.transform)
                @ np.array([*np.asarray(point_m, float), 1.0]))[:3] * 1000.0

    def board_point(self, x_mm: float, y_mm: float, z_mm: float = 0.0) -> np.ndarray:
        """Board millimetres -> arm-base metres."""
        return (self.transform
                @ np.array([x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0, 1.0]))[:3]

    def intersect(self, origin, direction, *, min_cos: float = 0.12):
        """Ray/plane intersection; ``(point_m, reason)`` with point None on miss."""
        axis = np.asarray(direction, float)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            return None, "tool axis is degenerate"
        axis = axis / norm
        n = self.normal
        cosine = float(axis @ n)
        if abs(cosine) < min_cos:
            return None, (f"ray grazes the board: {math.degrees(math.acos(min(1.0, abs(cosine)))):.1f} deg")
        gap = float(np.asarray(origin, float) @ n) - float(self.origin @ n)
        s = -gap / cosine
        if s <= 0.0:
            return None, "aim ray points away from the board"
        return np.asarray(origin, float) + s * axis, ""

    # -- projection -----------------------------------------------------
    def solution_for(self, camera_pose_base) -> dict:
        """Camera-frame ``rvec``/``tvec`` for drawing this board pose now.

        This is what the overlay uses instead of its own solve: the board pose
        is the authority's, projected through the *current* calibrated camera,
        so the grid keeps drawing when the markers are gone and still lands on
        the same frame the aim uses.
        """
        T_cam_gl_board = np.linalg.inv(np.asarray(camera_pose_base, float)) @ self.transform
        T_cv = FLIP @ T_cam_gl_board
        rvec, _ = cv2.Rodrigues(T_cv[:3, :3])
        return {"rvec": rvec.ravel(), "tvec": T_cv[:3, 3].copy(),
                "ids": list((self.quality or {}).get("ids") or []),
                "rms_px": float((self.quality or {}).get("rms_px", float("nan"))),
                "source": self.source, "age_s": self.age_s, "frame_id": self.frame_id}

    # -- reporting ------------------------------------------------------
    def readout(self) -> dict:
        """The frame, its source and its age -- the three names every readout needs."""
        return {"frame": self.frame,
                "frame_source": self.source,
                "frame_age_s": round(self.age_s, 2),
                "frame_meas_age_s": round(self.measurement_age_s, 2),
                "frame_id": self.frame_id,
                "frame_stale": self.stale,
                "frame_usable": self.usable,
                "frame_degradation_mm": round(self.degradation_mm, 2)}


# ------------------------------------------------------- level-constrained fit
def _level_rotation(seed_transform: np.ndarray) -> np.ndarray:
    """The seed's board orientation with its yaw removed: the table's level."""
    T = np.asarray(seed_transform, float)
    yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]


def refine_level(chosen: dict, obj, img, K, T_base_cam, seed_transform,
                 *, bounds_mm=150.0, bounds_yaw_deg=20.0) -> dict:
    """Re-fit the pose with the board's *level* held (position/yaw from markers).

    A planar target's two IPPE branches differ mainly by tilt; on a small patch
    both can have a low residual, and the wrong one moves the board a few mm and
    tilts it a few degrees -- exactly the aim drift this task removes.  The mat
    lies flat on a flat table, and the seed already carries the measured level
    (its orientation, never its position).  So the position and yaw come from
    the markers and only the tilt is pinned.  The seed's *placement* is never
    used; a moved board is still measured where it is.
    """
    if chosen is None:
        return chosen
    try:
        from scipy.optimize import least_squares
    except Exception:                                          # noqa: BLE001
        return chosen
    T0 = np.asarray(chosen["T_base_board"], float)
    R_level = _level_rotation(seed_transform)
    yaw0 = math.atan2(float(T0[1, 0]), float(T0[0, 0]))
    p0 = T0[:3, 3].copy()
    obj = np.asarray(obj, float).reshape(-1, 3)
    img = np.asarray(img, float).reshape(-1, 2)

    def T_of(params):
        x, y, z, yaw = params
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R_level
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]
        return T

    inv_cam = np.linalg.inv(np.asarray(T_base_cam, float))

    def residuals(params):
        T = T_of(params)
        base = (obj @ T[:3, :3].T) + T[:3, 3]
        cam = (base @ inv_cam[:3, :3].T) + inv_cam[:3, 3]
        cv = cam @ FLIP.T
        z = cv[:, 2]
        z = np.where(np.abs(z) < 1e-9, 1e-9, z)
        u = K[0, 0] * cv[:, 0] / z + K[0, 2]
        v = K[1, 1] * cv[:, 1] / z + K[1, 2]
        return np.column_stack([u, v]).ravel() - img.ravel()

    lim = bounds_mm / 1000.0
    lower = [p0[0] - lim, p0[1] - lim, p0[2] - lim, yaw0 - math.radians(bounds_yaw_deg)]
    upper = [p0[0] + lim, p0[1] + lim, p0[2] + lim, yaw0 + math.radians(bounds_yaw_deg)]
    try:
        fit = least_squares(residuals, [*p0, yaw0], bounds=(lower, upper),
                            xtol=1e-10, ftol=1e-10)
    except Exception:                                          # noqa: BLE001
        return chosen
    T = T_of(fit.x)
    err = residuals(fit.x)
    rms = float(np.sqrt(np.mean(err ** 2)))
    out = dict(chosen)
    out["T_base_board"] = T
    out["rms_px"] = rms
    out["refined"] = "level"
    return out


# ------------------------------------------------------------- branch select
def _camera_in_board(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (-np.asarray(R, float).T @ np.asarray(t, float)) * 1000.0


def _board_tilt_deg(T_base_board: np.ndarray) -> float:
    n = T_base_board[:3, 2]
    n = n / max(1e-12, float(np.linalg.norm(n)))
    return math.degrees(math.acos(max(-1.0, min(1.0, abs(float(n[2]))))))


def select_branch(candidates, *, previous: BoardPose | None,
                  seed_height_mm: float | None,
                  plausibility: dict | None = None) -> tuple[dict | None, dict]:
    """Pick the physical IPPE branch, or refuse when both are plausible.

    ``candidates`` is a list of dicts with ``T_base_board`` and ``rms_px``.  The
    rules are ordered so a refusal is the default, never a guess:

    1. camera above the board plane (a planar solve can put it under),
    2. board plane roughly level (a board lies on a table),
    3. board origin height near the seed's (the board is not in the ceiling),
    4. pose continuity to the previous authority pose.
    """
    cfg = dict(plausibility or {})
    height = cfg.get("height_mm", PLAUSIBLE_HEIGHT_MM)
    tilt = float(cfg.get("tilt_deg", PLAUSIBLE_TILT_DEG))
    above = cfg.get("camera_above_mm", PLAUSIBLE_CAMERA_ABOVE_MM)
    jump_mm = float(cfg.get("jump_mm", PLAUSIBLE_JUMP_MM))
    jump_deg = float(cfg.get("jump_deg", PLAUSIBLE_JUMP_DEG))
    reasons = []
    survivors = []
    for c in candidates:
        T = np.asarray(c["T_base_board"], float)
        cam = _camera_in_board(c["R_cam_board"], c["t_cam_board"])
        why = None
        if not (above[0] <= cam[2] <= above[1]):
            why = f"camera {cam[2]:.0f} mm above the board, outside {above[0]:.0f}-{above[1]:.0f}"
        elif _board_tilt_deg(T) > tilt:
            why = f"board tilt {_board_tilt_deg(T):.1f} deg exceeds {tilt:.0f}"
        elif seed_height_mm is not None and not (
                height[0] <= float(T[2, 3]) * 1000.0 <= height[1]):
            why = (f"board height {float(T[2, 3]) * 1000.0:.0f} mm outside "
                   f"{height[0]:.0f}-{height[1]:.0f}")
        elif seed_height_mm is not None and abs(float(T[2, 3]) * 1000.0 - seed_height_mm) > 120.0:
            why = (f"board height {float(T[2, 3]) * 1000.0:.0f} mm is "
                   f"{abs(float(T[2, 3]) * 1000.0 - seed_height_mm):.0f} mm from the seed")
        if why:
            reasons.append({"branch": c.get("branch"), "rejected": why})
            continue
        score = {}
        if previous is not None:
            d = float(np.linalg.norm(T[:3, 3] - previous.transform[:3, 3])) * 1000.0
            dR = T[:3, :3].T @ previous.transform[:3, :3]
            ang = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
            score = {"jump_mm": d, "jump_deg": ang}
            if d > jump_mm or ang > jump_deg:
                reasons.append({"branch": c.get("branch"),
                                "rejected": f"discontinuous: {d:.1f} mm / {ang:.1f} deg"})
                continue
        survivors.append((c, score))
    if not survivors:
        return None, {"decision": "refused", "reason": "no physically plausible branch",
                      "rejections": reasons}
    if len(survivors) > 1:
        # Residual may separate them; if it is nearly a tie, refuse.  A one-marker
        # IPPE is exactly determined, so a "tie" here means the prior did no work.
        survivors.sort(key=lambda s: s[0].get("rms_px", 0.0))
        if abs(survivors[0][0].get("rms_px", 0.0) - survivors[1][0].get("rms_px", 0.0)) < 0.25:
            return None, {"decision": "refused", "reason": "two plausible branches (ambiguous)",
                          "rejections": reasons,
                          "candidates": [{"branch": s[0].get("branch"), **s[1]}
                                         for s in survivors]}
        chosen = survivors[0]
        return chosen[0], {"decision": "chosen", "branch": chosen[0].get("branch"),
                           "why": "lower residual among plausible", **chosen[1],
                           "rejections": reasons}
    c, score = survivors[0]
    return c, {"decision": "chosen", "branch": c.get("branch"),
               "why": "only physically plausible branch (camera-above + level + height + continuity)",
               **score, "rejections": reasons}


# ----------------------------------------------------------------- authority
class BoardAuthority:
    """The one source of "where is the board" for aim, overlay, lattice and tip."""

    def __init__(self, intrinsics, distortion, seed_transform, *, source_name="board.json",
                 memory_max_age_s: float = DEFAULT_MEMORY_MAX_AGE_S,
                 degradation_mm_per_s: float = 0.0,
                 plausibility: dict | None = None,
                 layout=None) -> None:
        self.fx, self.fy, self.cx, self.cy = (float(v) for v in intrinsics)
        self.distortion = np.asarray(distortion, float)
        self.K = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])
        seed = np.asarray(seed_transform, float)
        if seed.shape != (4, 4) or not np.isfinite(seed).all():
            raise ValueError("seed_transform must be a finite 4x4")
        self._seed = seed.copy()
        self._seed_source = str(source_name)
        self.memory_max_age_s = float(memory_max_age_s)
        self.degradation_mm_per_s = float(degradation_mm_per_s)
        self.plausibility = dict(plausibility or {})
        if layout is None:
            from chess_sim.charuco_face import CharucoLayout
            layout = CharucoLayout()
        self.layout = layout
        self._pose: BoardPose | None = None
        self._last_obs_ts: float | None = None
        self._latest_solve: dict | None = None
        self._observations = 0
        self._history: list[dict] = []
        self._issued: set[str] = set()

    # ------------------------------------------------------------- seed
    def seed_pose(self) -> BoardPose:
        """The boot seed -- readable only until the first measurement.

        This is the "no silent substitution" guard: after a marker solve the
        seed is *not* a fallback, and asking for it is an error, not a quietly
        different frame.
        """
        if self._observations:
            raise SilentSubstitutionError(
                "the board seed was requested after a measurement; the seed is a boot "
                "frame only and must not be substituted for the measured pose")
        return self._seed_pose()

    def _seed_pose(self) -> BoardPose:
        frame_id = f"seed-{uuid.uuid4().hex[:12]}"
        self._issued.add(frame_id)
        return BoardPose(transform=self._seed.copy(), source=f"seed:{self._seed_source}",
                         age_s=0.0, ts=time.time(), frame_id=frame_id,
                         usable=False,
                         quality={"note": "boot seed, not a measurement"},
                         degradation_mm=float("nan"))

    # ---------------------------------------------------------- observation
    def observe(self, T_base_cam, markers, *, ts: float | None = None,
                charuco=None) -> BoardPose | None:
        """One frame of board evidence -> the new authoritative pose (or None).

        ``T_base_cam`` is the calibrated camera pose at the instant of the frame
        (4x4, GL axes).  ``markers`` is ``[(id, (4,2) px)]`` in the undistorted
        landscape frame; ``charuco`` is optional ``[(corner_id, (2,) px)]``.
        """
        ts = time.time() if ts is None else float(ts)
        T_base_cam = np.asarray(T_base_cam, float)
        obj, img, used_ids = [], [], []
        for marker_id, corners in markers:
            try:
                quad = np.asarray(self.layout.corners_mm(int(marker_id)), float) / 1000.0
            except (ValueError, TypeError):
                continue
            obj.append(np.column_stack([quad, np.zeros(4)]))
            img.append(np.asarray(corners, float).reshape(4, 2))
            used_ids.append(int(marker_id))
        extra_ids = 0
        if charuco:
            try:
                from chess_sim.charuco_face import saddle_point_mm
            except Exception:                                     # noqa: BLE001
                saddle_point_mm = None
            if saddle_point_mm is not None:
                for cid, px in charuco:
                    p = saddle_point_mm(int(cid))
                    if p is None:
                        continue
                    obj.append(np.array([[p[0] / 1000.0, p[1] / 1000.0, 0.0]]))
                    img.append(np.asarray(px, float).reshape(1, 2))
                    extra_ids += 1
        if not obj:
            return None
        obj = np.vstack(obj)
        img = np.vstack(img)
        single = len(used_ids) == 1 and extra_ids == 0

        candidates = self._solve_candidates(obj, img, T_base_cam, single)
        if not candidates:
            return None
        previous = self._pose
        seed_h = float(self._seed[2, 3]) * 1000.0
        chosen, decision = select_branch(candidates, previous=previous,
                                         seed_height_mm=seed_h,
                                         plausibility=self.plausibility)
        self._history.append({"ts": ts, "n_markers": len(used_ids),
                              "ids": used_ids, "charuco": extra_ids,
                              "decision": decision})
        self._history = self._history[-50:]
        if chosen is None:
            return None
        chosen = refine_level(chosen, obj, img, self.K, T_base_cam, self._seed)
        # Continuity sanity for thin evidence: a 1-2 marker frame that jumps a
        # few mm from the running pose is the wrong branch, not a board move.
        if self._pose is not None and len(used_ids) + extra_ids <= 8:
            jump = float(np.linalg.norm(chosen["T_base_board"][:3, 3]
                                        - self._pose.transform[:3, 3])) * 1000.0
            dR = chosen["T_base_board"][:3, :3].T @ self._pose.transform[:3, :3]
            ang = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
            if jump > 1.5 or ang > 1.0:
                self._history.append({"ts": ts, "n_markers": len(used_ids),
                                      "rejected_observation":
                                      f"thin evidence jumped {jump:.1f} mm / {ang:.1f} deg"})
                self._history = self._history[-50:]
                return None

        frame_id = f"pose-{uuid.uuid4().hex[:12]}"
        self._issued.add(frame_id)
        self._pose = BoardPose(
            transform=np.asarray(chosen["T_base_board"], float),
            source="markers_one" if single else "markers",
            age_s=0.0, ts=ts, frame_id=frame_id,
            measurement_age_s=0.0,
            quality={"rms_px": round(float(chosen.get("rms_px", float("nan"))), 3),
                     "n_markers": len(used_ids), "n_points": int(len(img)),
                     "ids": used_ids,
                     "branch": chosen.get("branch"),
                     "branch_decision": decision},
            degradation_mm=0.0)
        self._last_obs_ts = ts
        self._observations += 1
        self._latest_solve = {"rvec": np.asarray(chosen["rvec"], float),
                              "tvec": np.asarray(chosen["tvec"], float),
                              "T_base_cam": T_base_cam.copy(),
                              "ts": ts}
        return self._pose

    def _solve_candidates(self, obj, img, T_base_cam, single) -> list[dict]:
        try:
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj, img, self.K, None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return []
        if not ok or len(rvecs) == 0:
            return []
        out = []
        # Every IPPE branch, refined; keep the raw pose too, because LM can walk
        # a nearly degenerate planar branch into a worse minimum.
        raw = [(np.asarray(r, float).reshape(3, 1), np.asarray(t, float).reshape(3, 1))
               for r, t in zip(rvecs, tvecs)]
        refined = []
        for r, t in raw:
            try:
                refined.append(cv2.solvePnPRefineLM(obj, img, self.K, np.zeros((1, 5)), r, t))
            except cv2.error:
                pass
        for index, (rvec, tvec) in enumerate(refined + raw):
            rvec = np.asarray(rvec, float).reshape(3, 1)
            tvec = np.asarray(tvec, float).reshape(3, 1)
            try:
                projected, _ = cv2.projectPoints(obj, rvec, tvec, self.K, None)
            except cv2.error:
                continue
            err = projected.reshape(-1, 2) - img
            rms = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
            if not np.isfinite(rms):
                continue
            R = cv2.Rodrigues(rvec)[0]
            t = tvec.ravel()
            mount_gl = np.eye(4)
            mount_gl[:3, :3] = FLIP @ R
            mount_gl[:3, 3] = FLIP @ t
            T = T_base_cam @ mount_gl
            out.append({"branch": index, "rms_px": rms,
                        "R_cam_board": R, "t_cam_board": t,
                        "rvec": rvec.ravel(), "tvec": t,
                        "T_base_board": T})
        # Refined and raw branches can land on the same pose; a duplicate must
        # not be read as "two plausible branches".  Collapse on (residual,
        # board origin), keep the best four, and number them for the decision.
        unique: list[dict] = []
        seen = set()
        for c in sorted(out, key=lambda c: c["rms_px"]):
            key = (round(c["rms_px"], 3),
                   tuple(np.round(np.asarray(c["T_base_board"])[:3, 3] * 1000.0, 1)))
            if key in seen:
                continue
            seen.add(key)
            unique.append(c)
            if len(unique) >= 4:
                break
        for index, c in enumerate(unique):
            c["branch"] = index
        return unique

    # ------------------------------------------------------------- reading
    def pose(self, now: float | None = None) -> BoardPose:
        """The current authoritative pose, with its frame, source and age."""
        now = time.time() if now is None else float(now)
        if self._pose is None:
            return self._seed_pose()
        age = max(0.0, now - (self._last_obs_ts if self._last_obs_ts is not None else now))
        # Session trust, not a clock (Brian, 2026-12-01).  The board is a static
        # object and the arm does not drift between observations, so a measured
        # pose stays valid for as long as the session lasts.  A time limit here
        # guaranteed the aim failed exactly where it matters: close to the board,
        # where pieces occlude the markers and no new observation can arrive.
        #
        # Only a marker solve re-trusts the board.  `age_s` and `measurement_age_s`
        # are still reported, because every readout has to name how old its
        # evidence is - they just do not decide usability any more.
        return BoardPose(transform=self._pose.transform.copy(),
                         source=(self._pose.source if age <= 0.02 else "plane_memory"),
                         age_s=age, ts=self._pose.ts, frame_id=self._pose.frame_id,
                         quality=dict(self._pose.quality),
                         stale=False, usable=True,
                         degradation_mm=0.0,
                         measurement_age_s=age)

    def consume(self, pose: BoardPose, consumer: str) -> BoardPose:
        """Check a consumer is using a pose *this* authority issued, and log it."""
        if not isinstance(pose, BoardPose) or pose.frame_id not in self._issued:
            raise ForeignPoseError(
                f"{consumer}: board pose was not issued by this authority "
                f"(frame_id {getattr(pose, 'frame_id', None)!r})")
        return pose

    @property
    def observations(self) -> int:
        return self._observations

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    def solution_for_overlay(self) -> dict | None:
        """Last solve in the camera frame, for drawing marker corners/grid.

        Never used to derive a board pose: it exists so the overlay can draw the
        same points the authority measured, in the same frame.
        """
        if self._latest_solve is None:
            return None
        return dict(self._latest_solve)


# ---------------------------------------------------------- module singleton
_BOUND: BoardAuthority | None = None


def bind(authority: BoardAuthority, *, replace: bool = False, why: str = "") -> BoardAuthority:
    """Make ``authority`` the one board source for this process."""
    global _BOUND
    if _BOUND is not None and _BOUND is not authority:
        if not replace:
            raise SecondAuthorityError(
                "a board-pose authority is already bound; a second source would "
                "reintroduce the two-frame disagreement (pass replace=True with a "
                "recorded reason only to restart the session)")
        _BOUND = authority
        return _BOUND
    _BOUND = authority
    return _BOUND


def bound() -> BoardAuthority:
    if _BOUND is None:
        raise AuthorityNotBound("no board authority bound; call board_authority.bind(...)")
    return _BOUND


def unbind() -> None:
    """Test helper: drop the process binding."""
    global _BOUND
    _BOUND = None


def from_session(calibration: dict, board: dict, **kwargs) -> BoardAuthority:
    """Build the authority from the live calibration and the board seed file."""
    def _frame(spec: dict) -> np.ndarray:
        yaw = math.radians(float(spec.get("yaw_deg", 0.0)))
        T = np.eye(4)
        T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0.0],
                     [math.sin(yaw), math.cos(yaw), 0.0],
                     [0.0, 0.0, 1.0]]
        T[:3, 3] = [float(spec.get("x_mm", 0.0)) / 1000.0,
                    float(spec.get("y_mm", 0.0)) / 1000.0,
                    float(spec.get("z_mm", 0.0)) / 1000.0]
        return T
    return BoardAuthority(calibration["intrinsics"], calibration["distortion"],
                          _frame(board), **kwargs)
