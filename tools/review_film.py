#!/usr/bin/env python3
"""The only encoder for review films.

Four films shipped on 2026-11-30, each wrong in a different way, because each
harness chose its own camera:

  1. a raw landscape frame while the console showed a rotated view;
  2. a substitute mount that hid one jaw behind the gripper base;
  3. an overlay drawn from a *different* camera than the frame (80.80 mm /
     162.9 deg apart) while reporting sub-millimetre aim error on the wrong
     square;
  4. the lens changed 47 -> 32.14 deg with no stated delta, so the aspect
     looked wrong.

This module makes those four drift modes impossible rather than discouraged:

* callers pass only ``(square, tip_mm)`` steps and an optional overlay
  callback.  Camera (``wrist_landscape``: rolled -90 deg, fovy 35.6995),
  source (``reference``), rotation (``none``) and resolution (640x480) come
  from ``reports/review_baseline/manifest.json`` and cannot be overridden;
* exactly one ``delta`` may be declared per film (``lens``, ``mount``,
  ``rotation``, ``pose``, ``scene``).  Two is a refusal, and the declared
  delta is written into every caption and into the film manifest;
* an **identity gate** renders the baseline pose before anything is encoded
  and compares it to ``reports/review_baseline/e4_home.png``.  A film claiming
  ``render: baseline`` must match it exactly (0 differing pixels).  Any
  undeclared visual change is a hard refusal -- no GIF, no stills, nothing.

Every declared delta is implemented here, not by the caller: ``lens`` renders
at the measured bench lens (32.1445 deg), ``mount`` builds the older 4c mount,
``rotation`` applies the console's 90 deg CW turn to the finished frame,
``pose`` is the caller's step list, ``scene`` empties the board.  So the
declared caption line names a change this file made, and nobody can quietly
make a different one.

Usage
-----
    # rebuild the anchor (only after deliberately re-rendering the baseline)
    python tools/review_film.py --build-baseline --force

    # stills first, inspect, then encode
    python tools/review_film.py --step e4:120 --step e4:60 --stills-only \\
        --out-dir reports/my_film_frames
    python tools/review_film.py --step e4:120 --step e4:60 --delta pose \\
        --out reports/my_film.gif

Exit codes: 0 encoded, 2 refused or bad arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASELINE_MANIFEST = ROOT / "reports" / "review_baseline" / "manifest.json"
PROFILE_PATH = ROOT / "rig_profile" / "static.json"

SCHEMA_BASELINE = "review-render/1"
SCHEMA_FILM = "review-film/1"

#: The one variable a film may vary.  Anything not named here is a refusal.
DELTAS = ("lens", "mount", "rotation", "pose", "scene")

#: The measured bench lens -- failure #4's 32.14 deg, now a *declared* value.
LENS_DELTA_FOVY_DEG = 32.1445

#: The camera every film is rendered through.
#:
#: ``wrist_landscape`` is the model's sim-vs-IRL comparison camera
#: (``scene._add_wrist_camera``): ``camera_in_gripper()`` rolled -90 deg about
#: its optical axis at ``WRIST_COMPARISON_FOVY_DEG``.  Brian confirmed it
#: against a live capture on 2026-11-30 -- it is the frame the rig actually
#: sees.  The perception camera (``Camera.WRIST``, fovy 47.0, no roll) is a
#: different view and is not evidence about what the camera sees.
REFERENCE_CAMERA = "wrist_landscape"
REFERENCE_CAMERA_ROLL_DEG = -90.0

#: Caption text for a film that varies nothing.  Reviewers grep for this line.
BASELINE_CAPTION = "render: baseline"

CAPTION_BAND = 38          # px of dark band at the bottom of every frame
CAPTION_FONT_PX = 14

_FONT_CANDIDATES = (
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


class ReviewFilmRefused(RuntimeError):
    """The requested film would not be evidence, so it is not encoded."""


# --------------------------------------------------------------------- misc
def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def frame_pixel_sha(frame: np.ndarray) -> str:
    """Hash of the pixels themselves - the frame identity, not the file bytes."""
    return sha256_bytes(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())


def png_bytes(frame: np.ndarray) -> bytes:
    from PIL import Image
    import io

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def load_manifest(path: Path = BASELINE_MANIFEST) -> dict:
    try:
        manifest = json.loads(Path(path).read_text())
    except FileNotFoundError as exc:
        raise ReviewFilmRefused(
            f"baseline manifest missing: {path}. Build it with "
            f"`python tools/review_film.py --build-baseline`."
        ) from exc
    if manifest.get("schema") != SCHEMA_BASELINE:
        raise ReviewFilmRefused(
            f"baseline manifest schema is {manifest.get('schema')!r}, "
            f"expected {SCHEMA_BASELINE!r}: {path}"
        )
    return manifest


def resolve_delta(values: Sequence[str] | None) -> str | None:
    """Exactly zero or one delta.  Two is an error, as is an unknown name."""
    values = list(values or [])
    if not values:
        return None
    if len(values) > 1:
        raise ReviewFilmRefused(
            f"--delta takes exactly one of {'|'.join(DELTAS)}; got {len(values)} "
            f"({', '.join(values)}). A film varies one thing so a reviewer can "
            f"see what changed."
        )
    value = values[0]
    if value not in DELTAS:
        raise ReviewFilmRefused(
            f"unknown delta {value!r}; accepted: {', '.join(DELTAS)}"
        )
    return value


def _pin_reference_rig() -> dict:
    """Point the process at the committed rig and refuse any experiment override.

    The scene reads ROBOT_GRIPPER / ROBOT_GRIPPER_ASSETS / ROBOT_WRIST_CAMERA /
    ROBOT_WRIST_FOVY at import.  A review film is the reference path, so an
    override that disagrees with the profile (or an experiment label) is a
    refusal, not a film.
    """
    profile = json.loads(PROFILE_PATH.read_text())
    tool = profile.get("tool", {})
    capture = profile.get("capture", {})
    wanted = {
        "ROBOT_GRIPPER": str(tool.get("gripper")),
        "ROBOT_GRIPPER_ASSETS": str((ROOT / str(tool.get("asset_pack"))).resolve()),
        "ROBOT_WRIST_CAMERA": str(capture.get("camera_source")),
    }
    for key, value in wanted.items():
        present = os.environ.get(key)
        if present is not None and present.strip() != value:
            raise ReviewFilmRefused(
                f"{key}={present!r} is not the committed reference value {value!r}; "
                f"a review film is the reference path, not an experiment."
            )
        os.environ[key] = value
    fovy_override = os.environ.get("ROBOT_WRIST_FOVY")
    if fovy_override is not None:
        try:
            differs = abs(float(fovy_override) - float(capture.get("fovy_deg"))) > 1e-6
        except ValueError:
            differs = True
        if differs:
            raise ReviewFilmRefused(
                f"ROBOT_WRIST_FOVY={fovy_override!r} is not the reference "
                f"{capture.get('fovy_deg')} deg; that is failure #4 -- declare a "
                f"lens delta instead of overriding the lens."
            )
        os.environ.pop("ROBOT_WRIST_FOVY")
    if os.environ.get("RIG_EXPERIMENT_LABEL"):
        raise ReviewFilmRefused(
            "RIG_EXPERIMENT_LABEL is set: this process is a declared rig "
            "experiment, so it cannot produce a reference review film."
        )
    os.environ.setdefault("MUJOCO_GL", "egl")
    return profile


def _font(size: int = CAPTION_FONT_PX):
    from PIL import ImageFont

    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def _split_square_tip(step) -> tuple[str, float]:
    if isinstance(step, dict):
        return str(step["square"]), float(step["tip_mm"])
    square, tip = step
    return str(square), float(tip)


def _home_pose_sim(env) -> np.ndarray:
    """``env.home_pose()`` with the wrist roll mapped into the sim convention.

    ``ARM_REST`` carries ``wrist_roll = 0`` in the *operator* convention (0 = the
    gripper base level), and ``sim_wrist_roll()`` is the documented conversion to
    ``so101:wrist_roll``.  ``home_pose()`` returns it un-converted, so feeding it
    straight into qpos parked the wrist 72.5 deg away from where the real arm
    parks -- the camera, rigid on the jaw, then showed a view rotated by that
    much.  This is the "aim points 90 deg the wrong way" signature.
    """
    import math as _math

    from chess_sim.config import sim_wrist_roll

    home = np.asarray(env.home_pose(), dtype=float).copy()
    home[4] = _math.radians(sim_wrist_roll(_math.degrees(home[4])))
    return home


def _measured_pose() -> dict | None:
    """The frozen capture the reference path is rendered from, if present."""
    if not MEASURED_POSE.exists():
        return None
    return json.loads(MEASURED_POSE.read_text())


def _joints_to_qpos(env, joints_deg: dict) -> np.ndarray:
    """Operator joint angles -> sim qpos, with the wrist roll converted."""
    import math as _math

    from chess_sim.config import sim_wrist_roll

    names = ("shoulder_pan", "shoulder_lift", "elbow_flex",
             "wrist_flex", "wrist_roll", "gripper")
    q = np.asarray(env.home_pose(), dtype=float).copy()
    for i, n in enumerate(names):
        if n not in joints_deg:
            continue
        v = float(joints_deg[n])
        if n == "wrist_roll":
            v = sim_wrist_roll(v)
        q[i] = _math.radians(v)
    return q


# ----------------------------------------------------------------- renderer
class ReviewRenderer:
    """Renders frames from the baseline path only.

    Construct once per process: building the scene (full 32-piece position) and
    settling it costs about four seconds.  Every knob a harness used to turn is
    read from the manifest and checked against the compiled model, and a
    mismatch is a refusal.
    """

    def __init__(self, manifest: dict | None = None, *,
                 _test_lens_override_deg: float | None = None,
                 servo_model=None):
        self.manifest = manifest or load_manifest()
        self._profile = _pin_reference_rig()
        #: Test hook ONLY: simulates a harness that quietly re-lensed the
        #: camera.  It cannot produce a film -- the identity gate refuses it
        #: unless a lens delta is declared, and a declared lens delta renders
        #: its own value, not this one.
        self._test_lens_override = _test_lens_override_deg
        self._scenes: dict[str, object] = {}
        self._cams: dict[str, int] = {}
        #: Opt-in joint-boundary hardware-error profile (task #54).  ``None``
        #: or an inert profile leaves the rigid sim exactly as it was; a
        #: non-inert profile makes the achieved qpos (and therefore FK and the
        #: camera) differ from the commanded one.
        self._servo_model = servo_model

    def set_servo_model(self, servo_model) -> None:
        """Attach (or clear) the joint-boundary error model."""
        self._servo_model = servo_model

    # -- scene ----------------------------------------------------------
    @property
    def env(self):
        return self.scene("reference")

    def camera_name(self) -> str:
        """The compiled model's name for the manifest camera.

        The manifest names the enum member (``WRIST``); the model names the
        camera ``wrist``.  Resolve through ``Camera`` so the two cannot drift.
        """
        from chess_sim.config import Camera

        wanted = str(self.manifest["camera"])
        if wanted.upper() in Camera.__members__:
            return str(Camera[wanted.upper()])
        return wanted

    def _check_model(self, env, kind: str) -> None:
        import mujoco

        manifest = self.manifest
        cam_name = self.camera_name()
        cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam < 0:
            raise ReviewFilmRefused(
                f"the compiled model has no camera {cam_name!r}; the reference "
                f"path cannot be rendered."
            )
        width, height = (int(v) for v in manifest["resolution"])
        size = tuple(int(v) for v in env.config.control.image_size)
        if size != (width, height):
            raise ReviewFilmRefused(
                f"renderer resolution {size} is not the baseline {width}x{height}"
            )
        if str(manifest["rotation"]).lower() != "none":
            raise ReviewFilmRefused(
                f"baseline rotation is {manifest['rotation']!r}, not 'none': the "
                f"reference path renders the raw landscape frame (failure #1)."
            )
        fovy = float(env.model.cam_fovy[cam])
        wanted = float(manifest["fovy_deg"])
        if kind == "mount":
            if abs(fovy - wanted) < 1e-6:
                raise ReviewFilmRefused(
                    f"declared mount delta compiled the reference lens ({fovy:.4f} "
                    f"deg): the substitute mount did not apply."
                )
        elif abs(fovy - wanted) > 1e-6:
            raise ReviewFilmRefused(
                f"model lens is {fovy:.4f} deg, baseline declares {wanted:.4f} deg. "
                f"This is failure #4 (a silent lens change); fix the rig or "
                f"declare a lens delta."
            )
        self._cams[kind] = cam

    def _build(self, kind: str) -> None:
        """Build the scene for the reference path or one declared delta."""
        from chess_sim.env import ChessSimEnv, EnvConfig

        os.environ["MUJOCO_GL"] = os.environ.get("MUJOCO_GL", "egl")
        patched = None
        if kind == "mount":
            # The declared substitute mount: the older calibrated 4c camera,
            # built by switching the one module constant the scene reads at
            # build time.  Restored immediately so nothing else sees it.
            from chess_sim import scene as scene_mod

            patched = scene_mod.CAMERA_SOURCE
            scene_mod.CAMERA_SOURCE = "4c"
        try:
            snapshot = _measured_pose() if kind == "reference" else None
            env = ChessSimEnv(EnvConfig(
                board=_board_config(None if snapshot is None else snapshot.get("board"))))
            self._check_model(env, kind)
            env.reset()
            if kind == "scene":
                env.reset("8/8/8/8/8/8/8/8 b - - 0 1")
        finally:
            if patched is not None:
                from chess_sim import scene as scene_mod

                scene_mod.CAMERA_SOURCE = patched
        self._scenes[kind] = env

    def scene(self, kind: str = "reference"):
        if kind not in self._scenes:
            self._build(kind)
        return self._scenes[kind]

    # -- pose + frame ---------------------------------------------------
    def pose(self, square: str, tip_mm: float, *, kind: str = "reference",
             seed_qpos=None) -> dict:
        """Put the tool tip over `square` at `tip_mm` above the board surface.

        `seed_qpos`, when given, is the six-arm-joint qpos (radians) the solve
        starts from instead of the home pose.  Task #38: solving every waypoint
        of a height sweep from home lets the local QP land in a different joint
        basin halfway down; a caller walking a descent passes the previous
        solution here and the branch stays continuous.  Default behaviour is
        unchanged.
        """
        import mujoco

        env = self.scene(kind)
        x, y = env.board.square_center(square)
        target = np.array([x, y, env.board.top + tip_mm / 1000.0], dtype=float)
        home = _home_pose_sim(env)
        start = home if seed_qpos is None else np.asarray(seed_qpos, dtype=float)
        env.data.qpos[env._joint_qpos] = start
        mujoco.mj_forward(env.model, env.data)
        solved = env.ik.solve(env.data, target)
        joints = home.copy()
        joints[:5] = solved.q
        if self._servo_model is not None:
            joints = np.asarray(self._servo_model.apply_radians(joints), dtype=float)
        env.data.qpos[env._joint_qpos] = joints
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "so101:gripperframe")
        tip = None if site < 0 else np.asarray(env.data.site_xpos[site], dtype=float)
        tip_mm_out = None if tip is None else [round(float(v) * 1000.0, 3) for v in tip]
        error = None if tip is None else round(float(np.linalg.norm(tip - target)) * 1000.0, 3)
        result = {
            "square": square,
            "tip_mm": float(tip_mm),
            "target_world_mm": [round(float(v) * 1000.0, 3) for v in target],
            "tip_world_mm": tip_mm_out,
            "ik_error_mm": error,
            "tilt_deg": round(float(np.degrees(solved.tilt)), 3),
            "joints": [round(float(v), 6) for v in joints],
            "qpos": [round(float(v), 9) for v in joints],
        }
        if self._servo_model is not None and not self._servo_model.is_inert:
            result["servo"] = dict(self._servo_model.profile_receipt,
                                   move=self._servo_model.last_receipt)
        return result

    def frame(self, square: str, tip_mm: float, *, kind: str = "reference",
              lens_override_deg: float | None = None) -> np.ndarray:
        """Render one frame at `square`/`tip_mm` through the baseline camera."""
        import mujoco

        env = self.scene(kind)
        self.pose(square, tip_mm, kind=kind)
        lens = lens_override_deg
        if lens is None:
            lens = self._test_lens_override
        cam = self._cams[kind]
        if lens is not None:
            env.model.cam_fovy[cam] = float(lens)
            mujoco.mj_forward(env.model, env.data)
        try:
            frame = env.render(camera=self.camera_name())
        finally:
            if lens is not None:
                env.model.cam_fovy[cam] = float(self.manifest["fovy_deg"])
        return np.ascontiguousarray(frame)

    def frame_at_joints(self, joints_deg: dict, *, kind: str = "reference",
                        lens_override_deg: float | None = None) -> np.ndarray:
        """Render the arm exactly where it was measured, through the baseline camera.

        A square name is not a pose: IK to "c3" lands in a different arm
        configuration than the rig (53 deg of shoulder lift apart on 2026-11-30)
        and the frame then shows different markers.  The only pose that matches a
        capture is the measured one.
        """
        import mujoco

        env = self.scene(kind)
        qpos = _joints_to_qpos(env, joints_deg)
        if self._servo_model is not None:
            qpos = np.asarray(self._servo_model.apply_radians(qpos), dtype=float)
        env.data.qpos[env._joint_qpos] = qpos
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        lens = lens_override_deg
        if lens is None:
            lens = self._test_lens_override
        cam = self._cams[kind]
        if lens is not None:
            env.model.cam_fovy[cam] = float(lens)
            mujoco.mj_forward(env.model, env.data)
        try:
            return np.ascontiguousarray(env.render(camera=self.camera_name()))
        finally:
            if lens is not None:
                env.model.cam_fovy[cam] = float(self.manifest["fovy_deg"])

    def frame_baseline(self) -> np.ndarray:
        """The anchor pose: the measured capture if one is frozen, else IK."""
        pose = self.manifest.get("pose", {})
        joints = pose.get("joints_deg")
        if joints:
            return self.frame_at_joints(joints)
        return self.frame(str(pose["square"]), float(pose["tip_mm"]))

    # -- identity gate --------------------------------------------------
    def identity(self, *, kind: str = "reference",
                 lens_override_deg: float | None = None) -> dict:
        """Render the baseline pose now and compare it to the stored anchor."""
        from PIL import Image

        manifest = self.manifest
        reference_path = (ROOT / manifest["reference_frame"]).resolve()
        reference_sha = str(manifest["reference_sha256"])
        exists = reference_path.exists()
        reference_png = reference_path.read_bytes() if exists else b""
        stored = np.asarray(Image.open(reference_path).convert("RGB")) if exists else None

        posed = manifest.get("pose", {})
        if posed.get("joints_deg"):
            rendered = self.frame_at_joints(posed["joints_deg"], kind=kind,
                                            lens_override_deg=lens_override_deg)
        else:
            rendered = self.frame(str(posed["square"]), float(posed["tip_mm"]),
                                   kind=kind, lens_override_deg=lens_override_deg)
        rendered_png = png_bytes(rendered)
        differing = None
        if stored is not None:
            if stored.shape == rendered.shape:
                differing = int(np.count_nonzero(np.any(stored != rendered, axis=2)))
            else:
                differing = int(stored.shape[0] * stored.shape[1])
        return {
            "reference_frame": manifest["reference_frame"],
            "reference_sha256": reference_sha,
            "reference_present": exists,
            "reference_png_matches_manifest": bool(
                exists and sha256_bytes(reference_png) == reference_sha),
            "rendered_sha256": sha256_bytes(rendered_png),
            "rendered_pixel_sha256": frame_pixel_sha(rendered),
            "differing_pixels": differing,
            "total_pixels": int(rendered.shape[0] * rendered.shape[1]),
            "exact": bool(differing == 0 and sha256_bytes(rendered_png) == reference_sha),
            "frame": rendered,
        }


# ------------------------------------------------------------------ caption
def delta_caption(delta: str | None, identity: dict) -> str:
    if delta is None:
        return BASELINE_CAPTION
    diff = identity.get("differing_pixels")
    note = {
        "lens": f"fovy {float(identity.get('fovy_deg', 47.0)):.2f}->{LENS_DELTA_FOVY_DEG:.2f} deg (measured bench lens)",
        "mount": "camera_source reference->4c (declared substitute mount)",
        "rotation": "console rotation 90 deg CW; anchor unchanged",
        "pose": "pose varies across steps; anchor unchanged",
        "scene": "board emptied; anchor unchanged",
    }[delta]
    return f"delta: {delta} | {note} | diff {diff} px vs reference"


def _burn_caption(frame: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    image = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8)).convert("RGB")
    width, height = image.size
    canvas = Image.new("RGB", (width, height + CAPTION_BAND), (10, 10, 12))
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    colour = (120, 240, 120) if text.startswith(BASELINE_CAPTION) else (255, 210, 110)
    draw.text((8, height + 10), text, fill=colour, font=_font(CAPTION_FONT_PX))
    return np.asarray(canvas)


def _apply_rotation(frame: np.ndarray, delta: str | None) -> np.ndarray:
    if delta == "rotation":
        return np.ascontiguousarray(np.rot90(frame, k=-1))   # 90 deg clockwise
    return frame


# -------------------------------------------------------------------- film
def _normalise_steps(steps: Iterable) -> list[tuple[str, float]]:
    rows = [_split_square_tip(step) for step in steps]
    if not rows:
        raise ReviewFilmRefused("a film needs at least one --step SQUARE:TIP_MM")
    return rows


def _encode_gif(frames: list[np.ndarray], out: Path, fps: float) -> dict:
    from PIL import Image

    out.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1, int(round(1000.0 / max(fps, 0.1))))
    images = [Image.fromarray(f).convert("RGB") for f in frames]
    images[0].save(out, save_all=True, append_images=images[1:],
                   duration=[duration] * (len(images) - 1) + [max(duration, 1500)],
                   loop=0, optimize=True, disposal=2)
    numbers = {"path": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
               "bytes": out.stat().st_size, "frames": len(images),
               "sha256": sha256_bytes(out.read_bytes())}
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,nb_frames,duration,codec_name", "-of", "json", str(out)],
            capture_output=True, text=True, timeout=30)
        if probe.returncode == 0:
            numbers["ffprobe"] = json.loads(probe.stdout or "{}").get("streams", [{}])[0]
    except (FileNotFoundError, subprocess.SubprocessError):
        numbers["ffprobe"] = "unavailable"
    return numbers


def render_film(steps: Iterable, *, delta: str | Sequence[str] | None = None,
                out: str | Path | None = None, stills_only: bool = False,
                out_dir: str | Path | None = None,
                overlay: Callable[[np.ndarray, dict, str], np.ndarray] | None = None,
                manifest_out: str | Path | None = None, fps: float = 2.0,
                renderer: ReviewRenderer | None = None,
                title: str | None = None) -> dict:
    """Render a film.  Steps are ``(square, tip_mm)`` rows; nothing else.

    `delta` may be a single name or a one-item sequence (the CLI passes the
    repeated flag).  Two names raise.  The identity gate runs before any file
    is written; if it fails this function raises and nothing is encoded.
    """
    if isinstance(delta, str):
        declared = resolve_delta([delta])
    else:
        declared = resolve_delta(delta)

    rows = _normalise_steps(steps)
    if declared == "pose" and len({(s, t) for s, t in rows}) < 2:
        raise ReviewFilmRefused(
            "declared delta 'pose' but every step is the same square and tip "
            "height; there is no pose change to show."
        )

    renderer = renderer or ReviewRenderer()
    kind = "mount" if declared == "mount" else "reference"
    lens = LENS_DELTA_FOVY_DEG if declared == "lens" else None
    identity = renderer.identity(kind=kind, lens_override_deg=lens)
    identity["fovy_deg"] = float(renderer.manifest["fovy_deg"])
    differing = identity["differing_pixels"]

    if not identity["reference_present"]:
        raise ReviewFilmRefused(
            f"reference frame missing: {identity['reference_frame']}. "
            f"Build the baseline with --build-baseline."
        )
    if not identity["reference_png_matches_manifest"]:
        raise ReviewFilmRefused(
            f"reference frame does not match manifest sha256: "
            f"{identity['reference_frame']} is not the committed anchor."
        )

    # --- the gate ------------------------------------------------------
    if declared is None:
        if not identity["exact"]:
            raise ReviewFilmRefused(
                f"undeclared visual change: the baseline pose now renders "
                f"{differing} differing pixels of {identity['total_pixels']} vs "
                f"{identity['reference_frame']} (rendered sha "
                f"{identity['rendered_sha256'][:16]}..., reference sha "
                f"{identity['reference_sha256'][:16]}...). Refusing to encode: a "
                f"film claiming 'render: baseline' must match exactly. Restore "
                f"the reference path or declare exactly one --delta "
                f"({'|'.join(DELTAS)})."
            )
    elif declared in ("lens", "mount"):
        if differing == 0:
            raise ReviewFilmRefused(
                f"declared delta {declared!r} produced 0 differing pixels against "
                f"the reference: the delta did not actually apply, so the caption "
                f"would lie. Refusing to encode."
            )
    else:   # rotation / pose / scene leave the anchor itself untouched
        if differing != 0:
            raise ReviewFilmRefused(
                f"declared delta {declared!r} must leave the anchor unchanged, but "
                f"the baseline pose renders {differing} differing pixels. Something "
                f"else changed too -- that is a second, undeclared variable."
            )

    caption = delta_caption(declared, identity)
    frame_kind = "scene" if declared == "scene" else kind
    # --- frames --------------------------------------------------------
    frames: list[np.ndarray] = []
    records: list[dict] = []
    for index, (square, tip_mm) in enumerate(rows):
        applied = renderer.frame(square, tip_mm, kind=frame_kind)
        applied = _apply_rotation(applied, declared)
        step_caption = f"{caption} | {square} tip {tip_mm:g} mm [{index + 1}/{len(rows)}]"
        if overlay is not None:
            drawn = overlay(applied.copy(), {"square": square, "tip_mm": tip_mm,
                                             "index": index, "delta": declared},
                            step_caption)
            if drawn is not None:
                applied = np.ascontiguousarray(drawn)
        composed = _burn_caption(applied, step_caption)
        frames.append(composed)
        png = png_bytes(composed)
        records.append({"index": index, "square": square, "tip_mm": tip_mm,
                        "caption": step_caption,
                        "pixel_sha256": frame_pixel_sha(composed),
                        "png_sha256": sha256_bytes(png)})

    out_path = Path(out) if out is not None else None
    out_dir_path = Path(out_dir) if out_dir is not None else None
    written: list[dict] = []

    if stills_only:
        directory = out_dir_path or (out_path.with_suffix("") if out_path else
                                     ROOT / "reports" / "review_stills")
        directory.mkdir(parents=True, exist_ok=True)
        for record, frame in zip(records, frames):
            name = (f"{directory.name}_step{record['index'] + 1:02d}_{record['square']}"
                    f"_{record['tip_mm']:g}mm.png")
            path = directory / name
            path.write_bytes(png_bytes(frame))
            record["png"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            written.append({"path": record["png"], "bytes": path.stat().st_size})
        film_output = None
    else:
        if out_path is None:
            raise ReviewFilmRefused("encoding needs --out PATH.gif (or use --stills-only)")
        film_output = _encode_gif(frames, out_path, fps)

    document = {
        "schema": SCHEMA_FILM,
        "encoder": "tools/review_film.py",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "title": title,
        "baseline_manifest": str(BASELINE_MANIFEST.relative_to(ROOT)),
        "baseline_manifest_sha256": sha256_bytes(BASELINE_MANIFEST.read_bytes()),
        "baseline": {key: renderer.manifest[key] for key in
                     ("camera", "camera_source", "fovy_deg", "rotation",
                      "resolution", "pose")},
        "delta": declared,
        "caption": caption,
        "identity": {key: identity[key] for key in
                     ("reference_frame", "reference_sha256", "reference_present",
                      "reference_png_matches_manifest", "rendered_sha256",
                      "rendered_pixel_sha256", "differing_pixels", "total_pixels",
                      "exact")},
        "steps": records,
        "stills_only": bool(stills_only),
        "film": film_output,
        "written": written,
    }
    target = (Path(manifest_out) if manifest_out is not None
              else (out_dir_path / "film_manifest.json" if stills_only and out_dir_path
                    else (out_path.with_suffix(".json") if out_path
                          else ROOT / "reports" / "review_stills" / "film_manifest.json")))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2) + "\n")
    document["manifest_path"] = str(target)
    return document


# --------------------------------------------------------------- baseline
MEASURED_POSE = ROOT / "live" / "renders" / "pose_measured.json"


def _anchor_pose(snapshot: dict | None) -> dict:
    """The anchor is a measured pose when one is frozen, else an IK pose."""
    if not snapshot or "joints_deg" not in snapshot:
        return {"square": "e4", "tip_mm": 120.0, "scene": "full", "source": "ik"}
    joints = {k: float(v) for k, v in snapshot["joints_deg"].items()}
    tip = snapshot.get("tip_mm") or [0.0, 0.0, 0.0]
    return {
        "source": "measured",
        "measured_from": str(MEASURED_POSE.relative_to(ROOT)),
        "joints_deg": joints,
        "tip_mm": float(tip[2]),
        "scene": "full",
    }


def _board_config(row: dict | None = None):
    """The board as it actually sits on the table.

    ``EnvConfig()`` defaults to ``BoardConfig()`` -- origin (0, 0), yaw 180 deg --
    which is 39.4 mm and 14.5 deg away from the board the arm is over.  An anchor
    rendered on the default board cannot be compared with a capture.  The pose
    comes from ``live/board.json``, the same session snapshot the live app uses.
    """
    import math

    from chess_sim.config import BoardConfig

    if row is None:
        row = json.loads((ROOT / "live" / "board.json").read_text())
    return BoardConfig(
        face="charuco",
        origin=(row["x_mm"] / 1e3, row["y_mm"] / 1e3),
        yaw=math.radians(row["yaw_deg"]),
        mat=0.0,
        table_top=row["z_mm"] / 1e3 - 0.0032,
    )


def build_baseline(force: bool = False) -> dict:
    """Render the anchor once and commit it as data (manifest + PNG)."""
    directory = BASELINE_MANIFEST.parent
    reference = directory / "e4_home.png"
    if reference.exists() and not force:
        raise ReviewFilmRefused(
            f"{reference} already exists; the anchor is not rebuilt on a whim "
            f"(pass --force after deliberately re-rendering the reference path)."
        )
    profile = _pin_reference_rig()
    capture = profile["capture"]
    from chess_sim import scene as _scene  # after the rig env is pinned

    snapshot = _measured_pose()
    provisional = {
        "schema": SCHEMA_BASELINE,
        "camera": REFERENCE_CAMERA,
        "camera_roll_deg": REFERENCE_CAMERA_ROLL_DEG,
        "camera_source": str(capture["camera_source"]),
        "fovy_deg": float(_scene.WRIST_COMPARISON_FOVY_DEG),
        "rotation": "none",
        "resolution": [int(capture["width"]), int(capture["height"])],
        "pose": _anchor_pose(snapshot),
        "reference_frame": "reports/review_baseline/e4_home.png",
        "reference_sha256": "",
    }
    renderer = ReviewRenderer(manifest=provisional)
    raw = renderer.frame_baseline()
    directory.mkdir(parents=True, exist_ok=True)
    blob = png_bytes(raw)
    reference.write_bytes(blob)
    manifest = dict(provisional)
    import math as _math

    _row = json.loads((ROOT / "live" / "board.json").read_text())
    manifest.update({
        "board_session": {
            "source": "live/board.json (session snapshot, not enforced)",
            "x_mm": float(_row["x_mm"]), "y_mm": float(_row["y_mm"]),
            "z_mm": float(_row["z_mm"]), "yaw_deg": float(_row["yaw_deg"]),
        },
        "reference_sha256": sha256_bytes(blob),
        "reference_pixel_sha256": frame_pixel_sha(raw),
        "reference_bytes": len(blob),
        "render_call": f"env.render(camera={REFERENCE_CAMERA!r})",
        "pose_source": ("So101Ik.solve from the home pose to the e4 square centre "
                        "+120 mm above board top; scene reset to START_FEN. Home "
                        "wrist_roll converted through sim_wrist_roll()."),
        "rig": {
            "gripper": str(profile["tool"].get("gripper")),
            "gripper_pack": str(profile["tool"].get("asset_pack")),
            "gripper_pack_sha256": profile["tool"].get("pack_sha256"),
            "profile": "rig_profile/static.json",
        },
        "note": ("Re-baselined 2026-11-30 (#39 redo): the comparison camera "
                 "wrist_landscape -- camera_in_gripper() rolled -90 deg about the "
                 "optical axis at fovy 35.6995 -- which Brian confirmed against a "
                 "live capture. The previous anchor used the perception camera "
                 "(WRIST, 47 deg, no roll), which is a different view. Landscape, "
                 "no post-rotation. The anchor every film is compared against."),
    })
    BASELINE_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return {"manifest": manifest, "path": str(BASELINE_MANIFEST),
            "png_bytes": len(blob)}


# -------------------------------------------------------------------- CLI
def _parse_step(text: str) -> tuple[str, float]:
    try:
        square, tip = text.split(":", 1)
        return square.strip(), float(tip)
    except ValueError as exc:
        raise ReviewFilmRefused(f"--step wants SQUARE:TIP_MM, got {text!r}") from exc


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build-baseline", action="store_true",
                        help="render and store the reference anchor (manifest + PNG)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing anchor")
    parser.add_argument("--step", action="append", default=[], metavar="SQUARE:TIP_MM",
                        help="one (square, tip height) frame; repeatable")
    parser.add_argument("--delta", action="append", default=[], choices=list(DELTAS),
                        help="the single variable this film varies (default: none)")
    parser.add_argument("--out", help="GIF path")
    parser.add_argument("--out-dir", help="stills directory")
    parser.add_argument("--stills-only", action="store_true",
                        help="render one PNG per step, encode no GIF")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)

    try:
        if args.build_baseline:
            made = build_baseline(force=args.force)
            print(f"wrote {made['path']} and its anchor ({made['png_bytes']} bytes)")
            return 0
        if not args.step:
            parser.error("nothing to render: pass --step SQUARE:TIP_MM or --build-baseline")
        document = render_film(
            [_parse_step(text) for text in args.step],
            delta=args.delta, out=args.out, out_dir=args.out_dir,
            stills_only=args.stills_only, fps=args.fps, title=args.title)
    except ReviewFilmRefused as refused:
        print(f"REFUSED: {refused}", file=sys.stderr)
        return 2

    identity = document["identity"]
    print(f"caption: {document['caption']}")
    print(f"identity: {identity['differing_pixels']} differing pixels of "
          f"{identity['total_pixels']} (exact={identity['exact']})")
    if document.get("film"):
        probe = document["film"].get("ffprobe")
        print(f"film: {document['film']['path']} {document['film']['bytes']} bytes "
              f"frames={document['film']['frames']} ffprobe={probe}")
    for row in document["written"]:
        print(f"still: {row['path']} {row['bytes']} bytes")
    print(f"manifest: {document['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
