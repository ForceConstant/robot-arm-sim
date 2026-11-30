"""One resolver for every consumer of the static rig.

``rig_profile/static.json`` is the committed fact (#32).  ``live/rig_profile.py``
is the *enforcer*: it resolves what a process would use, compares it to the
profile and refuses on disagreement.  This module is the *consumer accessor*:
the only thing sim/live/tool code should call when it needs a camera mount, a
focal length, a gripper identity, a tip transform, a board dimension or a servo
constant.  It reads the same committed file, so there is still exactly one
declared rig.

Why a second module rather than "import live.rig_profile everywhere":
``live/`` is the service tree and importing it drags in nothing today, but the
sim must stay importable from a bare checkout and from a MuJoCo-only venv.  This
module is stdlib-only (json/hashlib/pathlib/os) and has no sim or service
imports, so ``chess_sim.config`` can call it at class-definition time without a
circular import or a heavyweight dependency.

Two classes of value, kept apart exactly as in the profile:

static   committed, resolved, comparable.  A consumer that disagrees is a
         finding, not a pass: every accessor returns (value, source, static_ok)
         through ``resolved()`` and a plain value through the typed getters.
session  board pose, wrist zero, home pose, per-run measurements.  Recorded in
         the run header, never enforced.  ``session()`` delegates to the live
         resolver so there is one implementation of "record, don't enforce".

Environment overrides are allowed only as a *declared experiment*: setting
``ROBOT_GRIPPER``/``ROBOT_WRIST_CAMERA``/``ROBOT_WRIST_FOVY``/``ROBOT_GRIPPER_ASSETS``
to something other than the profile value requires ``RIG_EXPERIMENT_LABEL``.
An undeclared override cannot appear in a report (``report_header`` raises) and
is a mismatch everywhere else.  That is what stops a "quick" 4c render from
being mistaken for the rig.

Nothing here changes a calibration value.  It reads, names and stamps them.
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "rig_profile" / "static.json"
MANIFEST_PATH = ROOT / "rig_profile" / "static.manifest.json"

SCHEMA_PROFILE = "robot-arm-rig-profile/1"
SCHEMA_REPORT = "robot-arm-rig-report/1"

#: The only environment variables a consumer may use to select rig behaviour.
RIG_ENV_KEYS = ("ROBOT_GRIPPER", "ROBOT_GRIPPER_ASSETS",
                "ROBOT_WRIST_CAMERA", "ROBOT_WRIST_FOVY")
EXPERIMENT_ENV = "RIG_EXPERIMENT_LABEL"

_MISSING = object()
_WARNED: set[str] = set()


class RigProfileMissing(RuntimeError):
    """No committed profile on disk and no explicit fallback was offered."""


class RigProfileMismatch(RuntimeError):
    """The committed profile disagrees with its own manifest."""


class RigExperimentViolation(RuntimeError):
    """An undeclared environment override was used for something reportable."""


# --------------------------------------------------------------------- load
_CACHE: dict[str, object] = {}


def _canonical_sha256(doc: dict) -> str:
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode()
    return hashlib.sha256(blob).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load() -> tuple[dict, dict]:
    """The committed profile and manifest, verified against each other."""
    if "profile" in _CACHE:
        return _CACHE["profile"], _CACHE["manifest"]          # type: ignore[return-value]
    if not PROFILE_PATH.exists():
        raise RigProfileMissing(
            f"committed rig profile missing: {PROFILE_PATH}. The rig is declared "
            "in git; run tools/rig_profile_build.py --write to regenerate it.")
    if not MANIFEST_PATH.exists():
        raise RigProfileMissing(f"rig profile manifest missing: {MANIFEST_PATH}")
    doc = json.loads(PROFILE_PATH.read_text())
    man = json.loads(MANIFEST_PATH.read_text())
    if doc.get("schema") != SCHEMA_PROFILE:
        raise RigProfileMismatch(f"unsupported rig profile schema {doc.get('schema')!r}")
    if _sha256_file(PROFILE_PATH) != man.get("file_sha256"):
        raise RigProfileMismatch(
            "rig_profile/static.json was edited without regenerating its manifest")
    if _canonical_sha256(doc) != man.get("canonical_sha256"):
        raise RigProfileMismatch("rig profile canonical hash mismatch")
    _CACHE["profile"] = doc
    _CACHE["manifest"] = man
    return doc, man


def profile() -> dict:
    return load()[0]


def manifest() -> dict:
    return load()[1]


def reload() -> None:
    _CACHE.clear()


def _warn_fallback(key: str, fallback, why: str) -> None:
    msg = (f"rig profile has no committed value for {key!r}; using the "
           f"{fallback!r} fallback ({why}). This is NOT the rig - it is a "
           "labelled default and every reader must treat it as unverified.")
    if (key, str(why)) not in _WARNED:
        _WARNED.add((key, str(why)))
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def value(key_path: str, fallback=_MISSING):
    """Profile value at ``a.b.c``.  A missing profile entry falls back only when
    the caller names the fallback, and that always warns (never silent)."""
    doc = profile()
    node = doc
    for part in key_path.split("."):
        if not isinstance(node, dict) or part not in node:
            if fallback is _MISSING:
                raise KeyError(f"rig profile has no entry {key_path!r}")
            _warn_fallback(key_path, fallback, "absent from the profile")
            return fallback
        node = node[part]
    return node


# ------------------------------------------------------------------ stamp
def stamp() -> dict:
    """Identity of the rig every report must carry."""
    doc, man = load()
    return {"schema": SCHEMA_REPORT,
            "profile_id": doc["name"],
            "revision": doc.get("revision"),
            "file_sha256": man["file_sha256"],
            "canonical_sha256": man["canonical_sha256"],
            "path": str(PROFILE_PATH.relative_to(ROOT))}


# ---------------------------------------------------------------- overrides
def _env(env: dict | None) -> dict:
    return dict(os.environ if env is None else env)


def _profile_env_value(key: str) -> str | None:
    cap, tool = profile()["capture"], profile()["tool"]
    return {"ROBOT_GRIPPER": tool["gripper"],
            "ROBOT_GRIPPER_ASSETS": str((ROOT / tool["asset_pack"]).resolve()),
            "ROBOT_WRIST_CAMERA": cap["camera_source"],
            "ROBOT_WRIST_FOVY": str(cap["fovy_deg"])}.get(key)


def overrides(env: dict | None = None) -> dict:
    """Environment values that disagree with the profile, with their source."""
    env = _env(env)
    out: dict[str, dict] = {}
    for key in RIG_ENV_KEYS:
        if key not in env or env[key] == "":
            continue
        want = _profile_env_value(key)
        got = env[key]
        if key == "ROBOT_GRIPPER_ASSETS":
            same = Path(str(got)).expanduser().resolve() == Path(str(want)).resolve()
        elif key == "ROBOT_WRIST_FOVY":
            try:
                same = abs(float(got) - float(want)) <= 1e-9
            except ValueError:
                same = False
        else:
            same = str(got) == str(want)
        if not same:
            out[key] = {"value": got, "profile": want, "env": f"env:{key}"}
    return out


def experiment(env: dict | None = None) -> dict:
    """Declared-experiment descriptor, or empty when nothing is overridden.

    An override without ``RIG_EXPERIMENT_LABEL`` is *undeclared*: it resolves
    (so a deliberate regression can run) but cannot be reported as the rig.
    """
    env = _env(env)
    over = overrides(env)
    label = (env.get(EXPERIMENT_ENV) or "").strip()
    return {"declared": bool(label), "label": label or None,
            "overrides": over, "profile": stamp(),
            "undeclared": bool(over) and not label}


def require_declared(env: dict | None = None) -> dict:
    """Raise if an environment override is in play without a declared label."""
    exp = experiment(env)
    if exp["undeclared"]:
        names = ", ".join(sorted(exp["overrides"]))
        raise RigExperimentViolation(
            f"undeclared rig override in play ({names}). This is an experiment, "
            f"not the rig: set {EXPERIMENT_ENV}=<name> so the run header says so, "
            "or unset the variable.")
    return exp


def report_header(report: dict | None = None, *, component: str,
                  env: dict | None = None) -> dict:
    """Attach the resolved profile id + hash (and any experiment) to a report."""
    exp = require_declared(env)
    out = dict(report or {})
    out["rig"] = dict(stamp(), component=component)
    out["rig"]["experiment"] = {"label": exp["label"],
                                "overrides": sorted(exp["overrides"])}
    return out


# ------------------------------------------------------- env-resolved values
def _resolve(key: str, env: dict, *, fallback: str, fallback_why: str,
             valid: tuple[str, ...] | None = None) -> dict:
    """value / source / static_ok for an env-selectable static entry."""
    env = _env(env)
    want = _profile_env_value(key)
    got = env.get(key)
    if got is None or got == "":
        return {"value": fallback, "source": fallback_why,
                "profile": want, "static_ok": False, "env": f"unset:{key}"}
    if valid is not None and got not in valid:
        raise ValueError(f"{key} must be one of {valid}, got {got!r}")
    ok = _env_equal(key, got, want)
    return {"value": got, "source": f"env:{key}", "profile": want,
            "static_ok": ok, "env": f"env:{key}"}


def _env_equal(key: str, got: str, want: str | None) -> bool:
    if want is None:
        return False
    if key == "ROBOT_GRIPPER_ASSETS":
        return Path(str(got)).expanduser().resolve() == Path(str(want)).resolve()
    if key == "ROBOT_WRIST_FOVY":
        try:
            return abs(float(got) - float(want)) <= 1e-9
        except ValueError:
            return False
    return str(got) == str(want)


def camera_source(env: dict | None = None) -> dict:
    """Which wrist mount the scene will compile ('reference' or '4c')."""
    return _resolve("ROBOT_WRIST_CAMERA", _env(env),
                    fallback=value("capture.camera_source"),
                    fallback_why="committed profile capture.camera_source",
                    valid=("reference", "4c"))


def fovy_reference_deg(env: dict | None = None) -> float:
    """The render fovy of the accepted wrist mount, in degrees."""
    row = _resolve("ROBOT_WRIST_FOVY", _env(env),
                   fallback=str(value("capture.fovy_deg")),
                   fallback_why="committed profile capture.fovy_deg")
    return float(row["value"])


def fovy_model_deg() -> float:
    """fovy implied by the bench lens fy at the 480 px reference height.

    The number the calibrated mount compiles with (``WRIST_CAMERA_MEASURED``),
    kept as a measured constant and cross-checked against 2*atan(240/fy).
    """
    return float(value("capture.bench_calibration.fovy_model_deg", 32.1445))


def focal_px() -> float:
    return float(value("capture.focal_px"))


def comparison_fovy_deg() -> float:
    return float(value("capture.comparison_fovy_deg", 35.6995))


def render_size() -> tuple[int, int]:
    """(width, height) of the capture the optics are declared for."""
    return int(value("capture.width")), int(value("capture.height"))


def bench_intrinsics() -> tuple[float, float, float, float]:
    fx, fy, cx, cy = value("capture.bench_calibration.intrinsics_px")
    return float(fx), float(fy), float(cx), float(cy)


def distortion() -> tuple[float, ...]:
    return tuple(float(v) for v in value("capture.bench_calibration.distortion"))


def calibration_path() -> Path:
    return ROOT / value("capture.bench_calibration.path")


def camera_in_tool():
    """4x4 hand-eye matrix as committed (verified against the profile hash)."""
    path = calibration_path()
    if not path.exists():
        raise RigProfileMissing(f"calibration file missing: {path}")
    got = _sha256_file(path)
    want = value("capture.bench_calibration.sha256")
    if want and got != want:
        raise RigProfileMismatch(
            f"{path} sha256 {got} disagrees with the committed profile {want}")
    cal = json.loads(path.read_text())
    return cal["camera_in_tool"]


def gripper_kind(env: dict | None = None) -> dict:
    return _resolve("ROBOT_GRIPPER", _env(env),
                    fallback="stock",
                    fallback_why="chess_sim/gripper.py silent default 'stock' "
                                 "- not the committed profile",
                    valid=("stock", "cad_parallel"))


def asset_pack(env: dict | None = None) -> dict:
    """Resolved gripper asset pack directory + whether it is the committed one."""
    row = _resolve("ROBOT_GRIPPER_ASSETS", _env(env),
                   fallback=str((ROOT / "chess_sim" / "assets" /
                                 "custom_gripper").resolve()),
                   fallback_why="chess_sim/gripper.py stock asset default")
    row["path"] = Path(str(row["value"])).expanduser().resolve()
    return row


def tip_in_chain_m() -> float:
    return float(value("tool.tip_in_chain_m"))


def stock_tip_m() -> float:
    return float(value("tool.tool_frame_table.stock_tip_m"))


def tip_in_chain_stamp() -> dict:
    return dict(value("tool.tool_tip_stamp"))


def mount_gap_mm() -> float:
    return float(value("tool.mount_gap_mm"))


def parked_tip_mm() -> float:
    return float(value("tool.parked_tip_mm"))


def tool_frame_table() -> dict:
    return dict(value("tool.tool_frame_table"))


# ----------------------------------------------------------------- board
def square_m() -> float:
    return float(value("board.square_m"))


def square_mm() -> float:
    return float(value("board.square_mm"))


def border_m() -> float:
    return float(value("board.border_mm")) / 1000.0


def border_mm() -> float:
    return float(value("board.border_mm"))


def thickness_m() -> float:
    return float(value("board.thickness_mm")) / 1000.0


def grid() -> tuple[int, int]:
    n, _ = value("board.grid")
    return int(n), int(_)


def board_half_mm() -> float:
    return float(value("board.board_half_mm"))


def layout_offset_mm() -> float:
    return float(value("board.layout_offset_mm"))


def plan_path() -> Path:
    return ROOT / value("board.plan_path")


def layout_path() -> Path:
    return ROOT / value("board.layout_path")


# ---------------------------------------------------------------- motion
def motion(key: str) -> float:
    return float(value(f"motion.{key}"))


# --------------------------------------------------------------- session
def session() -> dict:
    """Record-only class, delegated to the one live implementation."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rig_profile_live", ROOT / "live" / "rig_profile.py")
    if spec is None or spec.loader is None:      # pragma: no cover - defensive
        return {"class": "session", "enforced": False, "entries": {}}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.session_class()


# ---------------------------------------------------------------- snapshot
def snapshot(env: dict | None = None) -> dict:
    """Every static value a consumer can ask for, with source and verdict.

    This is the machine-readable half of the consumer map: a report that quotes
    a rig value can quote this alongside it.
    """
    env = _env(env)
    cam = camera_source(env)
    grip = gripper_kind(env)
    pack = asset_pack(env)
    rows = {
        "capture.mode": {"value": f"wrist_{cam['value']}_{value('capture.width')}"
                                  f"x{value('capture.height')}",
                         "source": "derived: camera_source + render size",
                         "static_ok": True},
        "capture.camera_source": cam,
        "capture.fovy_deg": {"value": fovy_reference_deg(env),
                             "source": cam["source"],
                             "static_ok": cam["static_ok"]},
        "capture.focal_px": {"value": focal_px(),
                             "source": "committed profile capture.focal_px",
                             "static_ok": True},
        "capture.width": {"value": render_size()[0], "source": "committed profile",
                          "static_ok": True},
        "capture.height": {"value": render_size()[1], "source": "committed profile",
                           "static_ok": True},
        "capture.bench_calibration": {"value": str(calibration_path()),
                                      "source": "committed profile path",
                                      "static_ok": calibration_path().exists()},
        "tool.gripper": grip,
        "tool.asset_pack": {"value": str(pack["path"]), "source": pack["source"],
                            "static_ok": pack["static_ok"]},
        "tool.tip_in_chain_m": {"value": tip_in_chain_m(),
                                "source": "committed profile tool.tip_in_chain_m",
                                "static_ok": True},
        "board.square_mm": {"value": square_mm(), "source": "committed profile",
                            "static_ok": True},
        "board.border_mm": {"value": border_mm(), "source": "committed profile",
                            "static_ok": True},
        "board.grid": {"value": list(grid()), "source": "committed profile",
                       "static_ok": True},
        "motion.max_step_mm": {"value": motion("max_step_mm"),
                               "source": "committed profile", "static_ok": True},
    }
    return {"rig": stamp(), "experiment": experiment(env), "rows": rows}
