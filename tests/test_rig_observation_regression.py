"""#25 contract 6/6 - held-out physical observations, without per-test refitting.

What this test wants: physical frames whose marker pixel positions were measured
*and never used* to fit the mount, lens, board pose or face.  Predicting those
pixels from the committed chain + ``camera_in_tool`` + face, and comparing, is a
true observation regression - it cannot be passed by refitting.

What the tree actually has: four capture sets (``live/captures_boardreg_20261127``
and the ``handeye_*`` sets) that record joints and marker *ids*, but not marker
corners, and all of them fed a fit (the 35.6995 deg comparison scale, the 4c
mount, the board pose).  None is held out, and none stores the pixel positions a
regression needs.

So this is an explicit SKIP with a named reason, not a fake pass.  The body is
implemented and will run the moment a manifest appears at
``reports/task25_heldout_manifest.json``:

    {"schema": "robot-arm-heldout-observations/1",
     "fit_used": false,
     "entries": [{"image": "reports/heldout/x.jpg",
                  "joints_deg": {"shoulder_pan": ..., ...},
                  "marker_corners_px": {"5": [[u, v], ...4 corners...], ...}}]}

Run ``python tools/task25_heldout_manifest.py --check`` to see what is missing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))

MANIFEST = ROOT / "reports" / "task25_heldout_manifest.json"
REASON = (
    "no held-out physical observation set exists in the tree: the four capture "
    "sets record joints and marker ids only (no marker corner pixels), and every "
    "one of them contributed to a fit (4c mount, 35.6995 deg comparison scale, "
    "board pose), so none is held out. Implementing a predictor now would be a "
    "test that refits, i.e. a fake. Unblock: record >=5 physical views with "
    "marker corner pixels after the mount is frozen, and write "
    "reports/task25_heldout_manifest.json (schema robot-arm-heldout-observations/1, "
    "fit_used: false)."
)


def _search_radius_mm(joints_deg: dict, marker_corners: dict, tol_px: float = 4.0) -> dict:
    """Predict each marker's pixel corners from the chain and score them.

    Kept import-light on purpose: the prediction path is the same one the live
    solver uses (chain FK -> camera_in_tool -> pinhole), with no board solve and
    no mount refit.  The board pose is fixed by the four mat tags, not fitted
    per entry.
    """
    import numpy as np
    from chess_sim import projection
    from chess_sim.board_target import Board
    from chess_sim import rig

    cal = json.loads(rig.calibration_path().read_text())
    board = Board(cal)
    pose = board.camera_from_joints([joints_deg[k] for k in
                                     ("shoulder_pan", "shoulder_lift", "elbow_flex",
                                      "wrist_flex", "wrist_roll", "gripper")])
    residuals = []
    for ident, corners in marker_corners.items():
        obj = np.asarray([[*c, 0.0] for c in
                          __import__("chess_sim.charuco_face", fromlist=["x"]).corners_mm(int(ident))],
                         float) / 1000.0
        cam = (obj - pose[:3, 3]) @ pose[:3, :3]
        depth = np.where(-cam[:, 2] > 1e-6, -cam[:, 2], 1e-6)
        fx, fy, cx, cy = cal["intrinsics"]
        pred = np.stack([cx + fx * cam[:, 0] / depth, cy - fy * cam[:, 1] / depth], axis=1)
        got = np.asarray(corners, float)
        residuals.append(float(np.sqrt(np.mean(np.sum((pred - got) ** 2, axis=1)))))
    return {"rms_px": round(float(np.sqrt(np.mean(np.square(residuals)))), 3),
            "max_px": round(float(np.max(residuals)), 3),
            "n_markers": len(residuals), "tol_px": tol_px}


@pytest.mark.skipif(not MANIFEST.exists(), reason=REASON)
def test_held_out_physical_observations_agree():
    doc = json.loads(MANIFEST.read_text())
    assert doc.get("schema") == "robot-arm-heldout-observations/1"
    assert doc.get("fit_used") is False, "a manifest that fed a fit is not held out"
    assert len(doc["entries"]) >= 5
    for entry in doc["entries"]:
        out = _search_radius_mm(entry["joints_deg"], entry["marker_corners_px"])
        assert out["rms_px"] <= out["tol_px"], (entry["image"], out)
