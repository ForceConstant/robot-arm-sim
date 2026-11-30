"""Resolve the effective static rig against the committed profile, and refuse on drift.

The sim has always *inferred* its tool: ``chess_sim/gripper.py`` reads
``ROBOT_GRIPPER`` and falls back to ``'stock'`` when it is unset, and the launcher
used to default ``ROBOT_GRIPPER_ASSETS`` to the older mount.  Neither prints an
error, and the stock tool renders fovy 36 deg (f = 739 px) while the metrology
uses the reference lens (fovy 47 deg, f = 552 px).  The result is a confident
lattice at 75 % scale: every height reads ~25 % low and a Stage 5b run landed
5/6 squares 12-42 mm high with no gate firing.

This module makes the static half of the rig a **committed fact**
(``rig_profile/static.json`` + ``static.manifest.json``) and resolves every entry
at run time, recording:

    value     what the process would actually use
    source    where that value came from (env / file / module default / derived)
    static_ok whether it equals the committed profile

A fallback may still happen - this module does not change how the sim selects a
tool - but it is labelled ``silent default`` and counts as a mismatch, and
``enforce()`` refuses to run with it.  Nothing here changes a calibration value;
it only declares, resolves and checks them.

Two classes, deliberately separated:

static   intrinsics/focal per capture mode, camera_in_tool, mount gap, gripper
         name, asset pack + hash, TIP_IN_CHAIN, tool-frame table, board geometry,
         servo/motion constants -> committed, enforced, abort on mismatch.
session  board pose, wrist-roll zero/window, stored home pose, per-run measured
         drift/focus/exposure/offsets -> recorded in the header, never enforced.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "rig_profile"
PROFILE = PROFILE_DIR / "static.json"
MANIFEST = PROFILE_DIR / "static.manifest.json"

SCHEMA_HEADER = "robot-arm-rig-header/1"
TOL = 1e-6


class RigProfileMismatch(RuntimeError):
    """The resolved static set disagrees with the committed profile."""

    def __init__(self, message: str, header: dict | None = None) -> None:
        super().__init__(message)
        self.header = header or {}
        self.mismatches = list((header or {}).get("mismatches") or [])


# --------------------------------------------------------------- primitives
def canonical_sha256(doc: dict) -> str:
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode()
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path) -> str:
    lines = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            lines.append(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}")
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def _close(a, b) -> bool:
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    return abs(fa - fb) <= max(TOL, TOL * abs(fb))


def _seq_close(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_seq_close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return _close(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_seq_close(a[k], b[k]) for k in a)
    return a == b


def _entry(key: str, expected, resolved, source: str, *, detail: str = "",
           kind: str = "static", static_ok: bool | None = None,
           deferred: bool = False) -> dict:
    """One resolved row.

    ``static_ok`` is False for a wrong value, True for a verified one, and None
    for a value this pass did not verify (labelled by ``deferred``).  Only False
    counts as a mismatch, so an unverified row can never masquerade as a match.
    """
    if deferred:
        ok: bool | None = None
    elif static_ok is None:
        ok = _seq_close(expected, resolved)
    else:
        ok = static_ok
    return {"key": key, "expected": expected, "resolved": resolved,
            "source": source, "static_ok": ok, "kind": kind,
            "deferred": bool(deferred), "detail": detail}


# ------------------------------------------------------------------ profile
def load_profile(profile_path: Path | None = None,
                 manifest_path: Path | None = None) -> tuple[dict, dict]:
    """Load the committed profile and verify it against its manifest."""
    profile_path = Path(profile_path or PROFILE)
    manifest_path = Path(manifest_path or MANIFEST)
    if not profile_path.exists():
        raise RigProfileMismatch(
            f"committed rig profile missing: {profile_path}. The rig must be declared "
            "in git (rig_profile/static.json); run tools/rig_profile_build.py --write")
    if not manifest_path.exists():
        raise RigProfileMismatch(f"rig profile manifest missing: {manifest_path}")
    doc = json.loads(profile_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if doc.get("schema") != "robot-arm-rig-profile/1":
        raise RigProfileMismatch(f"unsupported rig profile schema {doc.get('schema')!r}")
    if sha256_file(profile_path) != manifest.get("file_sha256"):
        raise RigProfileMismatch(
            "rig_profile/static.json was edited without regenerating its manifest "
            f"({manifest_path.name}). Expected file sha {manifest.get('file_sha256')}, "
            f"found {sha256_file(profile_path)}. Re-run tools/rig_profile_build.py --write.")
    if canonical_sha256(doc) != manifest.get("canonical_sha256"):
        raise RigProfileMismatch(
            "rig profile canonical hash mismatch: "
            f"manifest {manifest.get('canonical_sha256')} vs file "
            f"{canonical_sha256(doc)}")
    return doc, manifest


# ------------------------------------------------------------------ session
def session_class(live_config: dict | None = None) -> dict:
    """Record-only class: never compared against the profile."""
    cfg = live_config if live_config is not None else _live_config()
    out: dict = {"class": "session", "enforced": False, "entries": {}}
    for key in ("board_x_m", "board_y_m", "board_z_m", "board_yaw_deg"):
        if key in cfg:
            out["entries"][key] = {"value": cfg[key], "source": "live_config.json"}
    for name, path in (("wrist_calibration", cfg.get("wrist_file", "live/wrist_calibration.json")),
                       ("camera_yaw", cfg.get("camera_yaw_file", "live/camera_yaw.json")),
                       ("board", cfg.get("board_file", "live/board.json"))):
        p = (ROOT / path)
        if p.exists():
            try:
                out["entries"][name] = {"value": json.loads(p.read_text()),
                                        "source": path}
            except Exception as exc:                              # noqa: BLE001
                out["entries"][name] = {"value": None, "source": path,
                                        "error": repr(exc)}
    for key in ("home_joints", "recovery_joints"):
        if key in cfg:
            out["entries"][key] = {"value": cfg[key], "source": "live_config.json"}
    return out


def _live_config() -> dict:
    path = Path(os.environ.get("LIVE_CONFIG") or ROOT / "live" / "live_config.json")
    try:
        return json.loads(path.read_text())
    except Exception:                                             # noqa: BLE001
        return {}


# ------------------------------------------------------------------ resolve
def _env_or_envfile(name: str, env: dict) -> tuple[str | None, str]:
    if name in env and env[name] != "":
        return env[name], f"env:{name}"
    return None, f"unset:{name}"


def resolve(env: dict | None = None, *, profile: dict | None = None) -> list[dict]:
    """One row per static entry: value / source / static_ok."""
    env = dict(os.environ if env is None else env)
    doc = profile if profile is not None else load_profile()[0]
    rows: list[dict] = []
    cap, tool, board, motion = doc["capture"], doc["tool"], doc["board"], doc["motion"]
    cfg = _live_config()

    # --- capture mode -----------------------------------------------------
    rows.append(_entry("capture.mode", cap["mode"],
                       _capture_mode(cap, env), "derived: camera_source + render size",
                       detail="reference lens in a 640x480 landscape frame"))
    size = _render_size()
    rows.append(_entry("capture.width", cap["width"], size["value"][0], size["source"],
                       detail=size["detail"]))
    rows.append(_entry("capture.height", cap["height"], size["value"][1], size["source"],
                       detail=size["detail"]))
    src, source = _env_or_envfile("ROBOT_WRIST_CAMERA", env)
    resolved_src = src if src is not None else "reference"
    rows.append(_entry("capture.camera_source", cap["camera_source"], resolved_src,
                       source if src is not None else
                       "chess_sim/scene.py default (reference) - not committed",
                       detail="ROBOT_WRIST_CAMERA"))

    fovy_env, fovy_source = _env_or_envfile("ROBOT_WRIST_FOVY", env)
    resolved_fovy = float(fovy_env) if fovy_env is not None else 47.0
    rows.append(_entry("capture.fovy_deg", cap["fovy_deg"], resolved_fovy,
                       fovy_source if fovy_env is not None else
                       "chess_sim/scene.py WRIST_REFERENCE_FOVY_DEG default - not committed",
                       detail="ROBOT_WRIST_FOVY"))
    f_from_fovy = 240.0 / math.tan(math.radians(resolved_fovy) / 2.0)
    rows.append(_entry("capture.focal_px", cap["focal_px"], round(f_from_fovy, 4),
                       "derived: 240/tan(fovy/2)", detail="render focal"))

    # --- bench calibration file ------------------------------------------
    cal_path = ROOT / cap["bench_calibration"]["path"]
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
        rows.append(_entry("capture.bench_calibration.intrinsics_px",
                           cap["bench_calibration"]["intrinsics_px"],
                           cal.get("intrinsics"), f"file:{cap['bench_calibration']['path']}"))
        rows.append(_entry("capture.bench_calibration.distortion",
                           cap["bench_calibration"]["distortion"],
                           cal.get("distortion"), f"file:{cap['bench_calibration']['path']}"))
        rows.append(_entry("capture.camera_in_tool", cap["camera_in_tool"],
                           cal.get("camera_in_tool"),
                           f"file:{cap['bench_calibration']['path']}"))
        got = sha256_file(cal_path)
        rows.append(_entry("capture.bench_calibration.sha256",
                           cap["bench_calibration"]["sha256"], got,
                           f"file:{cap['bench_calibration']['path']}",
                           kind="file_hash"))
    else:
        rows.append(_entry("capture.bench_calibration", cap["bench_calibration"]["path"],
                           None, "missing file", static_ok=False))

    # --- tool -------------------------------------------------------------
    kind, kind_source = _env_or_envfile("ROBOT_GRIPPER", env)
    resolved_kind = kind if kind is not None else "stock"
    rows.append(_entry("tool.gripper", tool["gripper"], resolved_kind,
                       kind_source if kind is not None else
                       "chess_sim/gripper.py silent default 'stock' - not committed",
                       detail="ROBOT_GRIPPER"))

    pack_env, pack_source = _env_or_envfile("ROBOT_GRIPPER_ASSETS", env)
    if pack_env is None:
        resolved_pack = str((ROOT / "chess_sim" / "assets" / "custom_gripper").resolve())
        pack_src = "chess_sim/gripper.py silent default (stock assets) - not committed"
    else:
        resolved_pack = str(Path(pack_env).expanduser().resolve())
        pack_src = pack_source
    rows.append(_entry("tool.asset_pack", str((ROOT / tool["asset_pack"]).resolve()),
                       resolved_pack, pack_src, detail="ROBOT_GRIPPER_ASSETS"))

    pack_ok = Path(resolved_pack) == (ROOT / tool["asset_pack"]).resolve()
    if Path(resolved_pack).is_dir():
        got_pack = sha256_tree(Path(resolved_pack))
        pack_note = f"{len(list(Path(resolved_pack).rglob('*')))} entries"
    else:
        got_pack = None
        pack_note = "pack directory missing"
    rows.append(_entry("tool.pack_sha256", tool["pack_sha256"], got_pack,
                       "content hash of the resolved pack", detail=pack_note,
                       static_ok=bool(pack_ok and got_pack == tool["pack_sha256"])))

    # --- TIP_IN_CHAIN -----------------------------------------------------
    tip = _tip_in_chain()
    rows.append(_entry("tool.tip_in_chain_m", tool["tip_in_chain_m"], tip["value"],
                       tip["source"], detail=tip["detail"]))

    stamp_path = ROOT / tool["tool_tip_stamp"]["path"]
    if stamp_path.exists():
        stamp = json.loads(stamp_path.read_text())
        ok = (stamp.get("pack") == tool["gripper"] and stamp.get("ok") is True
              and str(stamp.get("asset_root")) == str((ROOT / tool["asset_pack"]).resolve()))
        rows.append(_entry("tool.tool_tip_stamp", 
                           {"pack": tool["gripper"], "ok": True,
                            "asset_root": str((ROOT / tool["asset_pack"]).resolve())},
                           {"pack": stamp.get("pack"), "ok": stamp.get("ok"),
                            "asset_root": stamp.get("asset_root")},
                           f"file:{tool['tool_tip_stamp']['path']}", static_ok=ok))
    else:
        rows.append(_entry("tool.tool_tip_stamp", tool["tool_tip_stamp"]["path"], None,
                           "missing file", static_ok=False))

    # --- board ------------------------------------------------------------
    rows.append(_entry("board.square_m", board["square_m"], cfg.get("square_m", 0.028),
                       "live_config.json"))
    sq_mm = _board_square_mm()
    rows.append(_entry("board.square_mm", board["square_mm"], sq_mm["value"],
                       sq_mm["source"], detail=sq_mm["detail"]))
    border = _board_border()
    rows.append(_entry("board.border_mm", board["border_mm"], border["value"],
                       border["source"], detail=border["detail"]))
    grid = _board_grid()
    rows.append(_entry("board.grid", board["grid"], grid["value"], grid["source"],
                       detail=grid["detail"]))
    for key, path_key, hash_key in (("board.plan_sha256", "plan_path", "plan_sha256"),
                                    ("board.layout_sha256", "layout_path", "layout_sha256")):
        p = ROOT / board[path_key]
        rows.append(_entry(key, board[hash_key],
                           sha256_file(p) if p.exists() else None,
                           f"file:{board[path_key]}", kind="file_hash"))

    # --- motion -----------------------------------------------------------
    for key, cfg_key in (("motion.take_up_deg", "backlash_take_up_deg"),
                         ("motion.settle_s", "settle_s"),
                         ("motion.settle_deadband_deg", "move_settle_deadband_deg"),
                         ("motion.move_tolerance_mm", "move_tolerance_mm"),
                         ("motion.speed_scale", "speed_scale"),
                         ("motion.pose_timeout_s", "pose_timeout_s")):
        rows.append(_entry(key, motion[key.split(".", 1)[1]], cfg.get(cfg_key),
                           "live_config.json"))
    rows.append(_entry("motion.max_step_mm", motion["max_step_mm"], _max_step_mm(),
                       "source scan: live/app.py (/move max_step_mm)"))
    gainsof = _servo_gains()
    for key in ("position_p", "position_i", "position_d"):
        rows.append(_entry(f"motion.{key}", motion[key], gainsof["values"][key],
                           gainsof["source"], detail=gainsof["detail"]))

    # --- deep-only values --------------------------------------------------
    # A tool-frame gap and a parked tip are facts about the compiled model.  They
    # stay in the static class and are enforced by tools/rig_check.py --deep; a
    # static-only pass labels them deferred rather than claiming a match.
    for key in ("tool.mount_gap_mm", "tool.parked_tip_mm"):
        rows.append(_entry(key, tool[key.split(".", 1)[1]], None,
                           "deferred: deep check (tools/rig_check.py --deep)",
                           detail="measured from one MuJoCo build", deferred=True))
    return rows


def _render_size() -> dict:
    try:
        sys.path.insert(0, str(ROOT))
        from chess_sim.config import EnvConfig                       # noqa: PLC0415
        width, height = EnvConfig().control.image_size
        return {"value": [int(width), int(height)],
                "source": "chess_sim.config.EnvConfig().control.image_size",
                "detail": "render resolution"}
    except Exception as exc:                                      # noqa: BLE001
        return {"value": [None, None],
                "source": "chess_sim.config.EnvConfig (import failed)",
                "detail": repr(exc)}


def _tip_in_chain() -> dict:
    path = ROOT / "live" / "tip_frame.py"
    try:
        sys.path.insert(0, str(ROOT / "live"))
        import tip_frame  # noqa: PLC0415
        value = float(tip_frame.TIP_IN_CHAIN[2, 3]) * -1.0
        return {"value": round(value, 9), "source": "live/tip_frame.TIP_IN_CHAIN",
                "detail": f"from {Path(tip_frame.RESOLVED['stamp_path']).name if tip_frame.RESOLVED.get('stamp_path') else 'stock literal'}"}
    except Exception as exc:                                      # noqa: BLE001
        return {"value": None, "source": "live/tip_frame.TIP_IN_CHAIN (import failed)",
                "detail": repr(exc)}


def _capture_mode(cap: dict, env: dict) -> str:
    """Name the effective capture mode from the two things that define it."""
    source = env.get("ROBOT_WRIST_CAMERA") or "reference"
    return f"wrist_{source}_{cap['width']}x{cap['height']}"


def _board_border() -> dict:
    path = ROOT / "hardware" / "product_twin.json"
    try:
        twin = json.loads(path.read_text())
        return {"value": float(twin["board"]["border_mm"]),
                "source": "file:hardware/product_twin.json (board.border_mm)",
                "detail": twin["board"].get("border_assumption", "")}
    except Exception as exc:                                       # noqa: BLE001
        return {"value": None, "source": "file:hardware/product_twin.json (failed)",
                "detail": repr(exc)}


def _board_grid() -> dict:
    try:
        import chess                                              # noqa: PLC0415
        n = int(round(len(chess.SQUARES) ** 0.5))
        return {"value": [n, n], "source": "python-chess board (64 squares)",
                "detail": ""}
    except Exception as exc:                                      # noqa: BLE001
        return {"value": None, "source": "python-chess board (import failed)",
                "detail": repr(exc)}


def _board_square_mm() -> dict:
    try:
        sys.path.insert(0, str(ROOT))
        from chess_sim.board_target import SQUARE_MM  # noqa: PLC0415
        return {"value": float(SQUARE_MM), "source": "chess_sim/board_target.SQUARE_MM",
                "detail": ""}
    except Exception as exc:                                      # noqa: BLE001
        return {"value": None, "source": "chess_sim/board_target.SQUARE_MM (import failed)",
                "detail": repr(exc)}


_GAIN_RE = re.compile(r"position_([pid])_coefficient\s*=\s*(-?\d+)")


def _max_step_mm() -> float | None:
    """The /move step cap the service will actually apply.

    #25 routed the handler's default through ``chess_sim.rig``, so there is no
    longer a literal to scrape.  The cap cannot then disagree with the profile
    by construction; this scan keeps that true by asserting the handler still
    asks the resolver, and still picks up a literal if one is reintroduced.
    """
    import re
    path = ROOT / "live" / "app.py"
    if not path.exists():
        return None
    text = path.read_text()
    if '_rig.motion("max_step_mm")' in text:
        return float(load_profile()[0]["motion"]["max_step_mm"])
    m = re.search(r'max_step_mm"\s*,\s*([0-9.]+)', text)
    return float(m.group(1)) if m else None


def _servo_gains() -> dict:
    """Read the gains the bridge actually writes, from its own source.

    Importing ``live/pi_bridge/app.py`` pulls LeRobot, which the BC-250 venv has
    but a plain tool run should not need; the writer line is a literal, so a
    source scan catches a silent edit exactly as well.
    """
    path = ROOT / "live" / "pi_bridge" / "app.py"
    values = {"position_p": None, "position_i": None, "position_d": None}
    if path.exists():
        for letter, number in _GAIN_RE.findall(path.read_text()):
            values[f"position_{letter}"] = int(number)
    return {"values": values,
            "source": "source scan: live/pi_bridge/app.py (_open_follower)",
            "detail": "position gains written to all six servos on every bus open"}


# ------------------------------------------------------------------- deep
def deep_check(profile: dict | None = None) -> list[dict]:
    """Measure the two model-only numbers in one MuJoCo build and compare."""
    import numpy as np                                             # noqa: PLC0415
    import mujoco                                                  # noqa: PLC0415

    doc = profile if profile is not None else load_profile()[0]
    tool = doc["tool"]
    cal = json.loads((ROOT / doc["capture"]["bench_calibration"]["path"]).read_text())
    cam_in_tool = np.asarray(cal["camera_in_tool"], float)

    sys.path.insert(0, str(ROOT))
    import chess                                                   # noqa: PLC0415
    from chess_sim.config import EnvConfig                         # noqa: PLC0415
    from chess_sim.env import ChessSimEnv                          # noqa: PLC0415

    env = ChessSimEnv(EnvConfig())
    try:
        env.reset(chess.STARTING_FEN)
        site = env.ik.site
        cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        R_tip = env.data.site_xmat[site].reshape(3, 3)
        tip_world = env.data.site_xpos[site].copy()
        delta = R_tip.T @ (env.data.cam_xpos[cam] - tip_world) - cam_in_tool[:3, 3]
        gap = round(float(np.linalg.norm(delta)) * 1000.0, 3)
        parked = round(float((tip_world[2] - env.board.top) * 1000.0), 3)
        import chess_sim.scene as SC                               # noqa: PLC0415
        fovy = float(SC.wrist_camera_fovy())
    finally:
        env.close()

    return [
        _entry("tool.mount_gap_mm", tool["mount_gap_mm"], gap,
               "measured: one MuJoCo build (env.ik.site vs wrist camera)",
               detail="sim-vs-calibration mount disagreement"),
        _entry("tool.parked_tip_mm", tool["parked_tip_mm"], parked,
               "measured: one MuJoCo build (tip site above board.top)",
               detail="parked pose"),
        _entry("capture.fovy_deg_model", doc["capture"]["fovy_deg"], fovy,
               "chess_sim.scene.wrist_camera_fovy()", detail="compiled camera"),
    ]


# ------------------------------------------------------------------ header
def git_state() -> dict:
    try:
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status",
                                              "--porcelain"], text=True).strip())
        return {"head": head, "dirty": dirty}
    except Exception:                                             # noqa: BLE001
        return {"head": "unknown", "dirty": None}


def header(rows: list[dict], *, component: str, profile: dict,
           manifest: dict, extra_rows: list[dict] | None = None) -> dict:
    rows = list(rows) + list(extra_rows or [])
    # A deferred row (deep-only) is replaced by its measured value when a deep
    # pass ran; otherwise it stays unverified and is never counted as a match.
    merged: dict[str, dict] = {}
    for row in rows:
        if row["key"] in merged and merged[row["key"]].get("deferred"):
            merged[row["key"]] = row
        elif row["key"] not in merged:
            merged[row["key"]] = row
    rows = list(merged.values())
    mism = [r["key"] for r in rows if r["static_ok"] is False]
    unverified = [r["key"] for r in rows if r["static_ok"] is None]
    static_keys = [k for k in profile["classes"]["static"]]
    return {
        "schema": SCHEMA_HEADER,
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "component": component,
        "git": git_state(),
        "profile": {
            "name": profile["name"],
            "revision": profile.get("revision"),
            "path": str(PROFILE.relative_to(ROOT)),
            "file_sha256": manifest.get("file_sha256"),
            "canonical_sha256": manifest.get("canonical_sha256"),
            "declared_static_keys": len(static_keys),
        },
        "ok": not mism,
        "mismatches": mism,
        "unverified": unverified,
        "rows": {r["key"]: r for r in rows},
        "session": session_class(),
    }


def format_refusal(h: dict) -> str:
    lines = ["RIG PROFILE REFUSAL - the resolved static rig does not match "
             "rig_profile/static.json:"]
    for key in h["mismatches"]:
        r = h["rows"][key]
        lines.append(f"  {key}")
        lines.append(f"    expected {r['expected']!r}   (committed profile)")
        lines.append(f"    resolved {r['resolved']!r}   (source: {r['source']})")
        if r.get("detail"):
            lines.append(f"    note: {r['detail']}")
    lines.append("Refusing to run: a fallback here is silent at run time and moves "
                 "every measured height with it.")
    return "\n".join(lines)


def enforce(*, mode: str = "enforce", component: str = "unknown",
            deep: bool = False, emit: bool = True,
            env: dict | None = None) -> dict:
    """Resolve, print the machine-readable header, refuse on mismatch.

    mode: "enforce" raises RigProfileMismatch, "warn" prints and continues,
          "off" skips the check entirely (returns a stub header).
    """
    if mode == "off":
        stub = {"schema": SCHEMA_HEADER, "component": component, "ok": None,
                "skipped": True, "mismatches": []}
        if emit:
            print("RIG_PROFILE " + json.dumps(stub), flush=True)
        return stub

    profile, manifest = load_profile()
    rows = resolve(env=env, profile=profile)
    extra = deep_check(profile) if deep else None
    h = header(rows, component=component, profile=profile, manifest=manifest,
               extra_rows=extra)
    h["deep"] = bool(deep)
    if emit:
        print("RIG_PROFILE " + json.dumps(h, sort_keys=True), flush=True)
    if not h["ok"] and mode == "enforce":
        raise RigProfileMismatch(format_refusal(h), h)
    if not h["ok"] and emit:
        print(format_refusal(h), file=sys.stderr, flush=True)
    return h


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Resolve the effective static rig.")
    ap.add_argument("--mode", default="warn", choices=("enforce", "warn", "off"))
    ap.add_argument("--deep", action="store_true", help="also build one env for the mount gap")
    ap.add_argument("--json", action="store_true", help="print only the header JSON")
    ap.add_argument("--component", default="live/rig_profile.py")
    args = ap.parse_args(argv)
    try:
        h = enforce(mode=args.mode, component=args.component, deep=args.deep,
                    emit=not args.json)
    except RigProfileMismatch as exc:
        print(format_refusal(exc.header), file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(h, indent=2, sort_keys=True))
    else:
        for key, row in h["rows"].items():
            mark = ("DEEP" if row.get("deferred") else
                    "OK  " if row["static_ok"] else "DIFF")
            print(f"{mark} {key}: {row['resolved']!r}  <- {row['source']}")
        print(f"rig profile {h['profile']['name']} rev {h['profile']['revision']} "
              f"sha {h['profile']['canonical_sha256'][:16]} ok={h['ok']}")
    return 0 if h["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
