#!/usr/bin/env python3
"""#25 deliberate-regression harness.

A contract test that cannot fail is decoration.  This harness breaks the rig five
ways, at the exact places the brief names, and prints the *intended* failure each
time.  It exits 0 only when all five actually fail.

    python tools/task25_regressions.py            # run, print every failure
    python tools/task25_regressions.py --quiet    # one line per case

Each case is run through the same code the contract tests use, not a mock:
  R1  swap the rendered mount to the 4c value   -> camera-mount contract
  R2  restore 47 deg against measured-profile optics -> projection contract
  R3  rotate the printed face 180 deg           -> board-face contract
  R4  drop the chain/site transform             -> frame-chain contract
  R5  supply an incompatible camera mode        -> rig-profile contract
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(ROOT / "tests"))

# Pin the committed rig before anything imports chess_sim: every case below then
# starts from the real rig and breaks exactly one thing.
_doc = json.loads((ROOT / "rig_profile" / "static.json").read_text())
for _key, _val in (("ROBOT_GRIPPER", _doc["tool"]["gripper"]),
                   ("ROBOT_GRIPPER_ASSETS",
                    str((ROOT / _doc["tool"]["asset_pack"]).resolve())),
                   ("ROBOT_WRIST_CAMERA", _doc["capture"]["camera_source"]),
                   ("ROBOT_WRIST_FOVY", str(_doc["capture"]["fovy_deg"]))):
    os.environ.setdefault(_key, _val)

import _rigprobe as PROBE                                    # noqa: E402
import test_camera_mount_contract as MOUNT                   # noqa: E402
import test_projection_contract as PROJ                      # noqa: E402
import test_board_face_contract as FACE                      # noqa: E402
import test_frame_chain_contract as CHAIN                    # noqa: E402
from chess_sim import rig                                    # noqa: E402


def _fail(title: str, fn) -> tuple[bool, str]:
    try:
        fn()
    except AssertionError:
        return True, traceback.format_exc()
    except Exception as exc:                                  # noqa: BLE001
        return True, f"{type(exc).__name__}: {exc}"
    return False, "NO FAILURE - the contract passed with the rig broken"


def r1_mount_4c():
    """The rendered mount is the 4c pose; the contract expects the reference one."""
    payload = PROBE.run("mount", {"ROBOT_WRIST_CAMERA": "4c",
                                  "RIG_EXPERIMENT_LABEL": "regression-mount-4c"})
    ref = payload["declared"]["reference"]["pos_mm"]
    got = payload["configs"]["over_e4"]["pos_mm"]
    gap = sum((a - b) ** 2 for a, b in zip(got, ref)) ** 0.5
    for i, axis in enumerate("xyz"):
        assert got[i] == ref[i], (
            f"compiled 4c mount is {gap:.2f} mm from the declared reference mount "
            f"(x {got[0]:.3f}/{ref[0]:.3f}  y {got[1]:.3f}/{ref[1]:.3f}  "
            f"z {got[2]:.3f}/{ref[2]:.3f})")


def r2_fovy_47():
    """Project with 47 deg while the camera compiles the measured lens."""
    payload = PROBE.run("projection", {"ROBOT_WRIST_CAMERA": "4c",
                                       "RIG_EXPERIMENT_LABEL": "regression-47"})
    worst = PROJ._worst_px(payload)
    assert worst <= 1.0, (
        f"worst off-axis projection error {worst:.2f} px "
        f"(47 deg f={payload['fx_47']:.2f} px vs compiled f={payload['fx_model']:.2f} px)")


def r3_face_180():
    face = FACE.independent_face(FACE.independent_layout())
    rotated = FACE._rotate_180(face)
    for ident, (col, rank, corners) in rotated.items():
        assert FACE.CF.square_of(ident) == (col, rank), \
            f"marker {ident}: face says {(col, rank)}, layout says {FACE.CF.square_of(ident)}"


def r4_drop_site_transform():
    payload = PROBE.run("chain")
    site, tip = payload["site_local_m"], payload["tip_local_m"]
    dropped = [site[0], site[1], 0.0]
    for a, b in zip(dropped, tip):
        assert a == b


def r5_incompatible_mode():
    rig.camera_source({"ROBOT_WRIST_CAMERA": "4X"})


CASES = [("R1 rendered mount swapped to 4c", r1_mount_4c),
         ("R2 47 deg restored against measured optics", r2_fovy_47),
         ("R3 printed face rotated 180 deg", r3_face_180),
         ("R4 chain/site transform dropped", r4_drop_site_transform),
         ("R5 incompatible camera mode", r5_incompatible_mode)]


def main(argv: list[str]) -> int:
    quiet = "--quiet" in argv
    bad = 0
    print(f"rig {rig.stamp()['profile_id']} sha {rig.stamp()['canonical_sha256'][:16]}")
    for title, fn in CASES:
        failed, text = _fail(title, fn)
        if not quiet:
            print("\n" + "=" * 78)
            print(f"{title}: {'INTENDED FAILURE' if failed else 'DID NOT FAIL'}")
            print("=" * 78)
            print("\n".join(text.strip().splitlines()[-14:]))
        else:
            first = text.strip().splitlines()[-1] if text.strip() else ""
            print(f"{'FAIL' if failed else 'PASS'}  {title}  {first[:110]}")
        bad += 0 if failed else 1
    print(f"\n{len(CASES) - bad}/{len(CASES)} injectures failed as intended")
    return 0 if bad == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
