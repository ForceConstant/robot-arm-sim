#!/usr/bin/env python3
"""The #25 consumer map: every reader of a static or session rig value.

    python tools/rig_consumer_map.py --write      # regenerate the JSON
    python tools/rig_consumer_map.py --check      # verify it is current
    python tools/rig_consumer_map.py --table      # print the markdown table

The annotations (what it reads, precedence, units, frame, what it drives) are
hand-authored below; the ``file:line`` is *derived* by locating the token, so it
cannot quietly point at the wrong line.  ``tests/test_rig_profile_contract.py``
re-verifies every entry, which makes a stale map a test failure rather than a
stale doc.

status values
  routed    the consumer asks chess_sim.rig (or a module that does) and cannot
            invent a value;
  session   record-only: never enforced, recorded in the run header;
  bypass    still reads a literal/file directly.  Every bypass carries a named
            reason and the trade-off of routing it (finding id in ``note``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "task25_consumer_map.json"

# file, token, occurrence, id, reads, source, precedence, units, frame, drives, status, note
T = [
    # ---------------------------------------------------------------- capture
    ("chess_sim/scene.py", "rig.camera_source()", 1, "SC-01", "capture.camera_source",
     "committed profile (env override = declared experiment)", "env > profile", "-",
     "wrist mount selector", "rendering", "routed",
     "chooses reference vs 4c before the model is compiled"),
    ("chess_sim/scene.py", "WRIST_REFERENCE_FOVY_DEG =", 1, "SC-02", "capture.fovy_deg",
     "committed profile", "env ROBOT_WRIST_FOVY > profile", "deg",
     "wrist camera (reference mount)", "rendering", "routed",
     "47.0 deg, f = 551.96 px at 480 px height"),
    ("chess_sim/scene.py", "WRIST_COMPARISON_FOVY_DEG =", 1, "SC-03",
     "capture.comparison_fovy_deg", "committed profile", "profile only", "deg",
     "wrist_landscape comparison camera", "rendering (comparison only)", "routed",
     "35.6995 deg scale correction, not a lens property"),
    ("chess_sim/scene.py", "fovy=rig.fovy_model_deg())", 1, "SC-04",
     "capture.bench_calibration.fovy_model_deg", "committed profile", "profile only", "deg",
     "wrist camera (calibrated 4c mount)", "rendering", "routed",
     "32.1445 deg = 2 atan(240 / 833.014)"),
    ("chess_sim/scene.py", "pos, rot = tool_reference.camera_in_gripper()", 1, "SC-05",
     "capture.camera_in_tool (via tool_reference frame map)", "committed profile + tool_reference",
     "profile", "m", "so101:gripper body frame", "rendering", "routed",
     "reference mount; W -> G is a declared -90 deg roll, not an unnamed offset"),
    ("chess_sim/scene.py", "WRIST_CAMERA_MEASURED = CameraMountMeasured(", 1, "SC-06",
     "4c calibrated mount (legacy copy)", "hardcoded literal in scene.py", "module literal",
     "m", "so101:gripper body frame", "rendering (4c branch only)", "bypass",
     "F-01: this pose is NOT capture.camera_in_tool (93.2 mm apart). It is the older 4c "
     "scene mount pinned to reproduce the 4c comparison branch; routing it to the profile "
     "bed would change every 4c render. #29 to reconcile."),
    ("chess_sim/scene.py", "fovy = wrist_camera_fovy()", 1, "SC-07", "capture.fovy_deg / model fovy",
     "committed profile", "derived by branch", "deg", "wrist camera", "rendering", "routed",
     "the branch mirror that keeps the banner and the compiled camera equal"),
    ("chess_sim/scene.py", "fovy=WRIST_COMPARISON_FOVY_DEG)", 1, "SC-08",
     "capture.comparison_fovy_deg", "committed profile", "profile only", "deg",
     "wrist_landscape", "rendering (comparison only)", "routed",
     "one of two compiled comparison cameras"),

    # ------------------------------------------------------------------ tool
    ("chess_sim/gripper.py", "KIND = rig.gripper_kind()['value']", 1, "GR-01", "tool.gripper",
     "committed profile (env override = declared experiment)", "env > profile", "-",
     "tool identity", "rendering + physics + IK", "routed",
     "unset env still resolves 'stock' but is now labelled, not silent"),
    ("chess_sim/gripper.py", "ASSET_ROOT = rig.asset_pack()['path']", 1, "GR-02",
     "tool.asset_pack", "committed profile (env override = declared experiment)",
     "env > profile", "path", "tool assets", "rendering + physics", "routed",
     "the pack hash is enforced separately by live/rig_profile.py"),
    ("chess_sim/gripper.py", "PROFILE = json.loads((ASSET_ROOT", 1, "GR-03",
     "pack profile.json (gaps, tip reach, jaw joints)", "gitignored pack file",
     "pack file", "m / rad", "tool", "physics + IK", "routed",
     "read from the resolved pack; the pack hash is in the profile"),
    ("chess_sim/gripper.py", "GAP_AT_ZERO = 0.0158", 1, "GR-04",
     "stock jaw gap calibration", "hardcoded literal", "module literal", "m", "stock tool",
     "physics (stock tool only)", "bypass",
     "F-02: stock-tool calibration, not in the profile. Unused when the committed pack is "
     "selected; routing it would need a stock entry in a later profile revision."),
    ("live/tip_frame.py", "STOCK_TIP_M = 0.104425", 1, "TF-01", "tool.tool_frame_table.stock_tip_m",
     "hardcoded literal equal to the profile", "module literal", "m",
     "stock tool tip", "live motion (stock only)", "bypass",
     "F-03: equal to the committed 0.104425 today, so behaviour is unchanged; the literal is "
     "kept as tip_frame's own documented stock constant. Cross-checked by tools/audit_tip_frame.py."),
    ("live/tip_frame.py", "RESOLVED = resolve()", 1, "TF-02", "tool.tip_in_chain_m",
     "live/tool_tip.json stamp, hash-pinned in the profile", "stamp > stock literal", "m",
     "chain tool body -> jaw tip", "live motion", "routed",
     "the stamp is the measured value; live/rig_profile.py compares it to the profile"),
    ("chess_sim/config.py", "jaw_tip_mm: float = 83.0", 1, "CF-01",
     "tip-referenced target lift", "hardcoded literal", "module literal", "mm",
     "so101:gripper -> tip along approach", "sim IK / tools", "bypass",
     "F-04: the sim's own 83 mm lift, 27.45 mm from the committed 110.45 mm tip. Different "
     "quantity (lift from the final frame, not the tip origin) - routing it would move every "
     "sim grasp target. Named for #29, not changed."),

    # ----------------------------------------------------------------- board
    ("chess_sim/config.py", "square: float = rig.square_m()", 1, "CF-02", "board.square_m",
     "committed profile", "profile", "m", "board", "rendering + physics + reach", "routed",
     "BoardConfig default"),
    ("chess_sim/config.py", "border: float = rig.border_m()", 1, "CF-03", "board.border_mm",
     "committed profile", "profile", "m", "board", "rendering + physics", "routed",
     "BoardConfig default"),
    ("chess_sim/config.py", "thickness: float = rig.thickness_m()", 1, "CF-04",
     "board.thickness_mm", "committed profile", "profile", "m", "board", "rendering + physics",
     "routed", "BoardConfig default"),
    ("chess_sim/board_target.py", "SQUARE_MM = rig.square_mm()", 1, "BT-01", "board.square_mm",
     "committed profile", "profile", "mm", "board plane", "inference", "routed",
     "the whole P1 perception path keys off this one number"),
    ("chess_sim/board_target.py", "self.camera_in_tool = np.asarray(calibration", 1, "BT-02",
     "capture.camera_in_tool", "calibration file named in the profile", "profile path", "m",
     "camera in tool", "inference", "routed",
     "looked up through the calibration file the profile pins by hash"),
    ("chess_sim/charuco_face.py", "MARKER_RATIO = MARKER_MM / rig.square_mm()", 1, "CH-01",
     "board.square_mm + 20 mm printed marker", "committed profile + printed marker size",
     "profile", "-", "board face", "rendering (texture) + inference", "routed",
     "20/28 ratio; the 20 mm marker is a print property, declared here"),
    ("chess_sim/charuco_face.py", "def corners_mm(marker_id: int", 1, "CH-02",
     "board.square_mm", "committed profile", "profile", "mm", "board face", "inference",
     "routed", "default arguments resolve at call time"),
    ("chess_sim/charuco_face.py", "FIELD_OFFSET_MM = (0.18, -5.1)", 1, "CH-03",
     "printed field centre offset", "measured constant (2026-11-25 fit)", "module literal",
     "mm", "board body -> printed field", "inference + calibration", "bypass",
     "F-05: a measured texture-mapping offset, not in the profile. Applied by the consumer "
     "(handeye_bundle UV_RANK_FLIP path), not here. Candidate for #29 profile v2."),
    ("chess_sim/fiducials.py", "DEFAULT_BOARD_THICKNESS = 0.0032", 1, "FD-01",
     "board.thickness_mm", "hardcoded literal equal to the profile", "module literal", "m",
     "mat markers", "rendering (mat-marker scenes only)", "bypass",
     "F-06: equal to 3.2 mm today; only used for mat-mounted marker scenes, which the ChArUco "
     "board does not use."),
    ("chess_sim/aim_laser.py", "return 8 * rig.square_m()", 1, "AL-01",
     "board width (8 squares + 2 borders)", "committed profile", "profile", "m", "board",
     "rendering (aim laser)", "routed", "board width recomputed from the profile"),
    ("chess_sim/marker_scan.py", "layout_offset_mm: float = rig.layout_offset_mm()", 1, "MS-01",
     "board.layout_offset_mm", "committed profile", "profile (plan may override)", "mm",
     "board -> marker plan", "inference (scan planning)", "routed", "plan dataclass default"),
    ("chess_sim/marker_scan.py", "rig.layout_offset_mm())),", 1, "MS-02",
     "board.layout_offset_mm", "committed profile", "plan > profile", "mm",
     "board -> marker plan", "inference (scan planning)", "routed", "plan_from_json default"),

    # ---------------------------------------------------------------- optics
    ("chess_sim/tool_reference.py", '"intrinsics": dict(zip(("fx"', 1, "TR-01",
     "capture.bench_calibration.intrinsics_px", "committed profile", "profile", "px",
     "bench lens", "rendering (reference mount) + inference", "routed",
     "the reference arrangement's lens is now the profile's lens"),
    ("chess_sim/tool_reference.py", 'ASPECT = {"width": rig.render_size()[0]', 1, "TR-02",
     "capture.width / height", "committed profile", "profile", "px", "image", "rendering",
     "routed", "aspect recorded, not implied"),
    ("chess_sim/tool_reference.py", "def fovy_deg() -> float:", 1, "TR-03",
     "capture.bench_calibration.intrinsics_px", "committed profile", "profile", "deg",
     "bench lens", "inference", "routed", "vertical fov from fy at the declared height"),
    ("chess_sim/vision_geometry.py", "fovy = np.deg2rad(float(model.cam_fovy[cid]))", 1, "VG-01",
     "compiled camera fovy", "the compiled model", "model", "deg", "camera", "inference",
     "routed", "derives K from the camera that actually exists - cannot disagree with it"),
    ("chess_sim/env.py", "camera.fovy[:] = fovy", 1, "EN-01",
     "overhead camera fovy", "AppearanceConfig (24 deg published)", "config", "deg",
     "overhead camera", "rendering", "bypass",
     "F-07: the overhead camera's 24 deg is a published-rig appearance value, not in the "
     "static profile (it does not measure depth). Out of scope for #25."),
    ("live/app.py", 'focal = float(live.config.get("assumed_focal_px", 690.0))', 1, "AP-01",
     "assumed_focal_px", "live_config.json (690.0) or literal", "config > literal", "px",
     "overlay scale", "display only", "bypass",
     "F-08: 690 px is 138 px away from the committed 552.0 px render focal. Routing it would "
     "move overlay pixels; it is a display-only scale guess. #29 to decide."),

    # ---------------------------------------------------------------- motion
    ("live/app.py", '"max_step_mm", _rig.motion("max_step_mm")', 1, "AP-02",
     "motion.max_step_mm", "committed profile", "request body > profile", "mm", "world",
     "live motion", "routed", "/move step cap"),
    ("live/app.py", '"board_half_mm": _rig.board_half_mm()', 1, "AP-03",
     "board.board_half_mm", "committed profile", "live_config > profile", "mm", "board",
     "live motion + display", "routed", "keep-in half extent"),
    ("live/app.py", '"square_m": _rig.square_m()', 1, "AP-04", "board.square_m",
     "committed profile", "live_config > profile", "m", "board", "live motion + display",
     "routed", "board square"),
    ("live/app.py", '"layout_offset_mm": _rig.layout_offset_mm()', 1, "AP-05",
     "board.layout_offset_mm", "committed profile", "live_config > profile", "mm", "board",
     "inference", "routed", "marker layout offset"),
    ("live/kinematics.py", "SQUARE_MM = __import__(\"chess_sim.rig\"", 1, "KM-01",
     "board.square_mm", "committed profile", "profile", "mm", "board", "live motion",
     "routed", "square naming and offsets"),
    ("live/aim.py", "DEFAULT_BOARD_HALF_MM = __import__(\"chess_sim.rig\"", 1, "AM-01",
     "board.board_half_mm", "committed profile", "profile", "mm", "board", "display",
     "routed", "aim overlay default"),
    ("live/wrist_scan_runner.py", 'config.get("square_m", rig.square_m())', 1, "WR-01",
     "board.square_m", "committed profile", "config > profile", "m", "board",
     "inference (scan)", "routed", "scan square"),
    ("live/wrist_scan_runner.py", 'config.get("square_m", rig.square_m())),', 1, "WR-02",
     "board.square_m", "committed profile", "config > profile", "m", "board",
     "inference (scan)", "routed", "scan plan square"),

    # ------------------------------------------------------------- historical
    ("tools/stage3_1dof_height_common.py", "RENDER_FOVY_DEG = 47.0", 1, "HX-01",
     "render fovy for the Stage 3 receipt", "hardcoded literal", "module literal", "deg",
     "stage-3 render", "historical experiment (receipt)", "bypass",
     "F-09: pinned to the receipt it produced. Re-pointing it at the profile would silently "
     "make old receipts look regenerated; leave pinned, note in #29."),
    ("tools/stage4_grid_metrology_common.py", "FOCAL_PX = 240.0 / np.tan(np.radians(47.0) / 2.0)", 1,
     "HX-02", "render focal for the Stage 4 receipt", "hardcoded literal", "module literal",
     "px", "stage-4 render", "historical experiment (receipt)", "bypass",
     "F-10: same reason as HX-01."),
    ("tools/sim_keypoint_corpus.py", "W, H, FOVY = 640, 480, 47.0", 1, "HX-03",
     "render fovy for a saved corpus", "hardcoded literal", "module literal", "deg",
     "corpus render", "historical experiment (dataset)", "bypass",
     "F-11: a corpus already rendered; changing its fovy would make the corpus and the "
     "generator disagree."),

    # ---------------------------------------------------------------- session
    ("live/board.json", '"yaw_deg"', 1, "SS-01", "board pose (x, y, z, yaw)",
     "gitignored session file", "session file", "mm / deg", "world",
     "live motion + inference", "session", "recorded in the run header, never enforced"),
    ("live/wrist_calibration.json", '"zero_deg"', 1, "SS-02", "wrist-roll zero / window",
     "gitignored session file", "session file", "deg", "wrist roll",
     "live motion", "session", "recorded, never enforced"),
    ("live/camera_yaw.json", '"offset_deg"', 1, "SS-03", "camera yaw offset",
     "gitignored session file", "session file", "deg", "camera yaw", "inference", "session",
     "recorded, never enforced"),
    ("live/live_config.json", '"home_joints"', 1, "SS-04", "home pose",
     "committed live config (not the static profile)", "session file", "deg", "joint space",
     "live motion", "session", "recorded, never enforced"),
    ("live/app.py", '"recovery_joints"', 1, "SS-05", "recovery pose",
     "live/app.py DEFAULTS", "session default", "deg", "joint space", "live motion", "session",
     "recorded, never enforced"),
    ("live/aim.json", '"z_mm"', 1, "SS-06", "aim target for the overlay",
     "gitignored session file", "session file", "mm", "board plane", "display", "session",
     "recorded, never enforced"),
    ("live/tip_center.json", '"pixel"', 1, "SS-07", "tip centre pixel",
     "gitignored session file", "session file", "px", "image", "display", "session",
     "recorded, never enforced"),
    ("live/live_config.json", '"assumed_focal_px"', 1, "SS-08", "overlay focal",
     "committed live config (690.0)", "session file", "px", "image", "display", "session",
     "see F-08: recorded, but it is a scale guess, not an optic"),
]

HEADER = {
    "schema": "robot-arm-rig-consumer-map/1",
    "generated_by": "tools/rig_consumer_map.py",
    "profile": "rig_profile/static.json",
    "resolver": "chess_sim.rig (accessor) / live/rig_profile.py (enforcer)",
    "note": ("Every static value is declared in the committed profile and read through "
             "chess_sim.rig. 'bypass' rows are named findings with a reason, not silent "
             "defaults: F-01..F-11."),
}


def locate(rel: str, token: str, nth: int) -> int:
    path = ROOT / rel
    if not path.exists():
        raise SystemExit(f"{rel}: missing")
    lines = path.read_text().splitlines()
    hits = [i + 1 for i, line in enumerate(lines) if token in line]
    if len(hits) < nth:
        raise SystemExit(f"{rel}: token {token!r} occurrence {nth} of {len(hits)} not found")
    return hits[nth - 1]


def build() -> dict:
    entries = []
    for rel, token, nth, ident, reads, source, prec, units, frame, drives, status, note in T:
        entries.append({"id": ident, "file": rel, "line": locate(rel, token, nth),
                        "token": token.strip(), "reads": reads, "actual_source": source,
                        "precedence": prec, "units": units, "frame": frame,
                        "drives": drives, "status": status, "note": note})
    counts = {}
    for entry in entries:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    return dict(HEADER, counts=counts, total=len(entries), entries=entries)


def table(doc: dict) -> str:
    rows = ["| id | file:line | reads | actual source | status | drives |",
            "|---|---|---|---|---|---|"]
    for e in doc["entries"]:
        rows.append(f"| {e['id']} | `{e['file']}:{e['line']}` | {e['reads']} | "
                    f"{e['actual_source']} | {e['status']} | {e['drives']} |")
    return "\n".join(rows)


def main() -> int:
    ap = __import__("argparse").ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    doc = build()
    if args.table:
        print(table(doc))
        return 0
    if args.check:
        if not OUT.exists():
            print("MISSING reports/task25_consumer_map.json")
            return 3
        if json.loads(OUT.read_text()) != doc:
            print("STALE reports/task25_consumer_map.json")
            return 3
        print(f"OK {doc['total']} consumers {doc['counts']}")
        return 0
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"wrote {OUT.relative_to(ROOT)} ({doc['total']} consumers, {doc['counts']})")
        return 0
    print(json.dumps(doc["counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
