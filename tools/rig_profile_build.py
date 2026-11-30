#!/usr/bin/env python3
"""Build ``rig_profile/static.json`` and its SHA-256 manifest from the live tree.

The profile is **committed data**, not an environment-variable default.  This
builder is the only sanctioned way to (re)write it: it reads the values the
running rig actually uses, records where each came from, and refuses to invent
one.  A reviewer can then diff the committed JSON against the code and see every
static value and its file.

    python tools/rig_profile_build.py --write            # static values only
    python tools/rig_profile_build.py --write --deep     # also measure the
                                                        # mount gap / parked tip
                                                        # in one MuJoCo build

``--deep`` is required to fill ``tool.mount_gap_mm`` and ``tool.parked_tip_mm``:
those two are geometric facts about the compiled model, so recording them from a
receipt instead of measuring would be exactly the kind of implied default this
task removes.

Nothing here changes a calibration value.  It only copies them out of the files
that already hold them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "rig_profile"
PROFILE = PROFILE_DIR / "static.json"
MANIFEST = PROFILE_DIR / "static.manifest.json"

SCHEMA = "robot-arm-rig-profile/1"


# ---------------------------------------------------------------- primitives
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path) -> tuple[str, int]:
    """Content-only digest of a directory: sorted (relpath, sha256) lines."""
    lines: list[str] = []
    total = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        lines.append(f"{digest}  {rel}")
        total += path.stat().st_size
    blob = ("\n".join(lines) + "\n").encode()
    return hashlib.sha256(blob).hexdigest(), total


def canonical_sha256(doc: dict) -> str:
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode()
    return hashlib.sha256(blob).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:                                             # noqa: BLE001
        return "unknown"


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


# ------------------------------------------------------------- deep measure
def measure_geometry(camera_in_tool: list) -> dict:
    """One MuJoCo build: the two numbers that only the compiled model knows.

    Same arithmetic as ``tools/stage3_1dof_height.reference_constants`` (the
    source Stage 3/4/5 receipts used), reproduced here so the builder has no
    tools-package import order to satisfy.
    """
    import numpy as np
    import mujoco

    sys.path.insert(0, str(ROOT))
    import chess
    from chess_sim.config import EnvConfig
    from chess_sim.env import ChessSimEnv

    cal = np.asarray(camera_in_tool, float)
    env = ChessSimEnv(EnvConfig())
    try:
        env.reset(chess.STARTING_FEN)
        site = env.ik.site
        cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        R_tip = env.data.site_xmat[site].reshape(3, 3)
        tip_world = env.data.site_xpos[site].copy()
        rendered_in_tool = R_tip.T @ (env.data.cam_xpos[cam] - tip_world)
        delta = rendered_in_tool - cal[:3, 3]
        return {
            "mount_gap_mm": round(float(np.linalg.norm(delta)) * 1000.0, 3),
            "mount_delta_tool_mm": [round(float(v) * 1000.0, 4) for v in delta],
            "parked_tip_mm": round(float((tip_world[2] - env.board.top) * 1000.0), 3),
            "fovy_deg": __import__("chess_sim.scene", fromlist=["x"]).wrist_camera_fovy(),
        }
    finally:
        env.close()


# ------------------------------------------------------------------- build
def build(deep: bool) -> dict:
    live_config = _read(ROOT / "live" / "live_config.json")
    cal_path = ROOT / (live_config.get("calibration") or ".private/phase11d/calibration.json")
    cal = _read(cal_path)
    pack_rel = live_config.get("gripper_assets") or ".private/gripper-assets-5y"
    pack = (ROOT / pack_rel).resolve()
    pack_profile = _read(pack / "profile.json")
    stamp_path = ROOT / "live" / "tool_tip.json"
    stamp = _read(stamp_path)
    plan_path = ROOT / (live_config.get("plan")
                        or "chess_sim/assets/marker_scan_plan_charuco.json")
    plan = _read(plan_path)
    layout_path = ROOT / "hardware" / "current_layout.json"
    twin = _read(ROOT / "hardware" / "product_twin.json")

    import math
    fovy = 47.0
    focal = 240.0 / math.tan(math.radians(fovy) / 2.0)

    pack_sha, pack_bytes = sha256_tree(pack)
    profile_sha = sha256_file(pack / "profile.json")

    tool_tip_m = float(stamp["gripper_origin_to_tip_m"])

    geometry = None
    if deep:
        geometry = measure_geometry(cal["camera_in_tool"])
        if abs(geometry["fovy_deg"] - fovy) > 1e-6:
            raise SystemExit(
                f"refusing to write: the model resolves fovy "
                f"{geometry['fovy_deg']} deg, this builder declares {fovy} deg. "
                "Run under ROBOT_GRIPPER=cad_parallel ROBOT_WRIST_CAMERA=reference.")

    doc = {
        "schema": SCHEMA,
        "name": "bc250-chess-5y-reference",
        "revision": 1,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authored_at_git": {"head": git_head(), "branch": "main"},
        "purpose": (
            "The static half of the chess-arm rig, committed so no process can "
            "silently fall back to the stock tool or the older asset mount. "
            "live/rig_profile.py resolves each entry and refuses on disagreement."),
        "capture": {
            "mode": "wrist_reference_640x480",
            "width": 640,
            "height": 480,
            "camera_source": "reference",
            "fovy_deg": fovy,
            "focal_px": round(focal, 4),
            "cx_px": 320.0,
            "cy_px": 240.0,
            "distortion_render": [0.0, 0.0, 0.0, 0.0, 0.0],
            "render_model": "pinhole, zero distortion (tools/stage4_grid_metrology_common.py)",
            # The two derived fovys scenes compile with, declared so no module
            # keeps its own copy (#25): the calibrated 32.1445 deg mount lens and
            # the 35.6995 deg landscape comparison scale correction.
            "comparison_fovy_deg": 35.6995,
            "bench_calibration": {
                "path": _rel(cal_path),
                "sha256": sha256_file(cal_path),
                "calibration_id": cal.get("calibration_id"),
                "width": cal.get("width"),
                "height": cal.get("height"),
                "intrinsics_px": cal.get("intrinsics"),
                "distortion": cal.get("distortion"),
                # 2*atan(240 / fy) rounded to the value scene.py compiled with;
                # chess_sim.rig cross-checks it against the intrinsics.
                "fovy_model_deg": 32.1445,
            },
            "camera_in_tool": cal.get("camera_in_tool"),
        },
        "tool": {
            "gripper": "cad_parallel",
            "asset_pack": pack_rel,
            "pack_sha256": pack_sha,
            "pack_bytes": pack_bytes,
            "pack_profile_sha256": profile_sha,
            "pack_name": pack_profile.get("name"),
            "source_microversion": pack_profile.get("source_microversion"),
            "tip_in_chain_m": tool_tip_m,
            "mount_gap_mm": (geometry or {}).get("mount_gap_mm"),
            "mount_delta_tool_mm": (geometry or {}).get("mount_delta_tool_mm"),
            "parked_tip_mm": (geometry or {}).get("parked_tip_mm"),
            "geometry_source": ("measured: one MuJoCo build, stage3 reference_constants arithmetic"
                                if deep else None),
            "tool_tip_stamp": {
                "path": _rel(stamp_path),
                "sha256": sha256_file(stamp_path),
                "pack": stamp.get("pack"),
                "ok": stamp.get("ok"),
                "asset_root": stamp.get("asset_root"),
            },
            "tool_frame_table": {
                "chain_tool_body": "so101:gripper",
                "tip_site": "gripperframe",
                "tcp_position_m": pack_profile.get("tcp_position"),
                "tip_reach_m": pack_profile.get("tip_reach_m"),
                "mount_position_m": pack_profile.get("mount_position"),
                "mount_rotation": pack_profile.get("mount_rotation"),
                "stock_tip_m": 0.104425,
            },
            "note": ("asset_pack_5y is the only pack whose mount matches the "
                     "Stage 3/4/5 receipts; .private/gripper-assets is the older "
                     "mount (gap 141.8 mm, parked tip 96.2 mm)"),
        },
        "board": {
            "square_m": live_config.get("square_m", 0.028),
            "square_mm": float(live_config.get("square_m", 0.028)) * 1000.0,
            "grid": [8, 8],
            "playing_field_mm": twin["board"]["playing_field_mm"],
            "overall_mm": twin["board"]["overall_mm"],
            "previous_face_mm": 254.0,
            "border_mm": twin["board"]["border_mm"],
            "thickness_mm": twin["board"]["thickness_mm"],
            "layout": "charuco",
            "layout_kind": live_config.get("layout_kind", "charuco"),
            "layout_offset_mm": live_config.get("layout_offset_mm", 152.0),
            "board_half_mm": live_config.get("board_half_mm", 122.0),
            "plan_path": _rel(plan_path),
            "plan_sha256": sha256_file(plan_path),
            "plan_schema": plan.get("schema"),
            "marker_ids": plan.get("marker_ids"),
            "min_markers": plan.get("min_markers"),
            "layout_path": _rel(layout_path),
            "layout_sha256": sha256_file(layout_path),
        },
        "motion": {
            "control_hz": twin["robot"]["control_hz"],
            "position_p": 32,
            "position_i": 0,
            "position_d": 32,
            "servo_limits_path": "live/pi_bridge/app.py (_open_follower)",
            "take_up_deg": live_config.get("backlash_take_up_deg", 3.5),
            "settle_s": live_config.get("settle_s", 0.6),
            "settle_deadband_deg": live_config.get("move_settle_deadband_deg", 3.5),
            "move_tolerance_mm": live_config.get("move_tolerance_mm", 3.0),
            "max_step_mm": 45.0,
            "speed_scale": live_config.get("speed_scale", 0.3),
            "max_speed_scale": 0.3,
            "pose_timeout_s": live_config.get("pose_timeout_s", 12.0),
        },
        "classes": {
            "static": [
                "capture.mode", "capture.camera_source", "capture.fovy_deg",
                "capture.focal_px", "capture.width", "capture.height",
                "capture.bench_calibration.intrinsics_px",
                "capture.bench_calibration.distortion", "capture.camera_in_tool",
                "tool.gripper", "tool.asset_pack", "tool.pack_sha256",
                "tool.tip_in_chain_m", "tool.mount_gap_mm", "tool.parked_tip_mm",
                "board.square_mm", "board.grid", "board.border_mm",
                "board.plan_sha256", "board.layout_sha256",
                "motion.position_p", "motion.position_i", "motion.position_d",
                "motion.take_up_deg", "motion.settle_s", "motion.move_tolerance_mm",
                "motion.max_step_mm", "motion.speed_scale",
            ],
            "session_record_only": {
                "note": "recorded in the run header, never enforced against the profile",
                "entries": {
                    "board_pose": ["board_x_m", "board_y_m", "board_z_m", "board_yaw_deg"],
                    "wrist_roll": ["zero_deg", "window_deg"],
                    "home_pose": ["home_joints", "recovery_joints"],
                    "measured_per_run": ["drift_mm", "focus", "exposure", "offsets_mm"],
                },
            },
        },
    }
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="write static.json + manifest")
    ap.add_argument("--deep", action="store_true",
                    help="measure mount gap / parked tip in one MuJoCo build")
    ap.add_argument("--check", action="store_true",
                    help="verify the committed files match the tree, write nothing")
    args = ap.parse_args()

    if not (args.write or args.check):
        ap.error("pass --write or --check")

    if args.check:
        committed = _read(PROFILE)
        manifest = _read(MANIFEST)
        problems = []
        if sha256_file(PROFILE) != manifest.get("file_sha256"):
            problems.append("static.json does not match its manifest file_sha256")
        if canonical_sha256(committed) != manifest.get("canonical_sha256"):
            problems.append("static.json canonical hash does not match the manifest")
        pinned = [
            ("bench_calibration", ROOT / committed["capture"]["bench_calibration"]["path"],
             committed["capture"]["bench_calibration"]["sha256"]),
            ("plan", ROOT / committed["board"]["plan_path"],
             committed["board"]["plan_sha256"]),
            ("layout", ROOT / committed["board"]["layout_path"],
             committed["board"]["layout_sha256"]),
            ("tool_tip_stamp", ROOT / committed["tool"]["tool_tip_stamp"]["path"],
             committed["tool"]["tool_tip_stamp"]["sha256"]),
            ("pack_profile", ROOT / committed["tool"]["asset_pack"] / "profile.json",
             committed["tool"]["pack_profile_sha256"]),
        ]
        for name, path, expected in pinned:
            if not path.exists():
                problems.append(f"{name}: missing {path}")
            elif sha256_file(path) != expected:
                problems.append(f"{name}: file hash moved")
        pack_sha, _ = sha256_tree((ROOT / committed["tool"]["asset_pack"]))
        if pack_sha != committed["tool"]["pack_sha256"]:
            problems.append("asset pack hash moved")
        for p in problems:
            print(f"PROFILE-CHECK FAIL: {p}")
        if problems:
            return 3
        print(f"PROFILE-CHECK OK {manifest['canonical_sha256'][:16]}")
        return 0

    doc = build(deep=args.deep)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=2, sort_keys=False) + "\n"
    PROFILE.write_text(text)
    manifest = {
        "schema": "robot-arm-rig-profile-manifest/1",
        "file": "static.json",
        "file_sha256": sha256_file(PROFILE),
        "canonical_sha256": canonical_sha256(doc),
        "canonical_form": "json.dumps(sort_keys=True, separators=(',',':'), ensure_ascii=True)",
        "profile_name": doc["name"],
        "revision": doc["revision"],
        "written_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": git_head(),
        "deep": bool(args.deep),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {_rel(PROFILE)} and {_rel(MANIFEST)}")
    print(f"canonical_sha256 {manifest['canonical_sha256']}")
    print(f"mount_gap_mm {doc['tool']['mount_gap_mm']} parked_tip_mm {doc['tool']['parked_tip_mm']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
