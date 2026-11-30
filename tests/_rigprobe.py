"""Subprocess probes for the #25 contract tests.

Each test needs a *specific* rig environment (a camera source, a labelled
experimental override, a broken mount).  Setting env vars in-process would leak
between tests and cannot re-import ``chess_sim.scene``, whose mount selection is
resolved once at import.  So every probe here runs in a fresh interpreter with
an explicit environment and prints one JSON object on stdout.

This module is imported by the tests, never collected by pytest (leading ``_``).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def committed_env() -> dict:
    """The four rig variables at their committed profile values."""
    doc = json.loads((ROOT / "rig_profile" / "static.json").read_text())
    return {
        "ROBOT_GRIPPER": doc["tool"]["gripper"],
        "ROBOT_GRIPPER_ASSETS": str((ROOT / doc["tool"]["asset_pack"]).resolve()),
        "ROBOT_WRIST_CAMERA": doc["capture"]["camera_source"],
        "ROBOT_WRIST_FOVY": str(doc["capture"]["fovy_deg"]),
    }


def run(what: str, extra_env: dict | None = None, timeout: int = 300) -> dict:
    env = dict(os.environ)
    for key in ("ROBOT_GRIPPER", "ROBOT_GRIPPER_ASSETS", "ROBOT_WRIST_CAMERA",
                "ROBOT_WRIST_FOVY", "RIG_EXPERIMENT_LABEL"):
        env.pop(key, None)
    env.update(committed_env())
    env.update({"MUJOCO_GL": "egl", "PYTHONPATH": str(ROOT),
                "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    env.update(extra_env or {})
    out = subprocess.run([PYTHON, str(Path(__file__)), what], cwd=str(ROOT), env=env,
                         capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise AssertionError(f"probe {what!r} failed rc={out.returncode}\n"
                             f"stdout:\n{out.stdout}\nstderr:\n{out.stderr}")
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not line:
        raise AssertionError(f"probe {what!r} printed no JSON:\n{out.stdout}\n{out.stderr}")
    return json.loads(line[-1])


# --------------------------------------------------------------------- probes
JOINT_CONFIGS = {
    "parked": [0.0, -0.6, 0.9, 0.7, 0.0],
    "over_e4": [-0.0756, -0.4710, 0.1407, 1.6718, 0.0],
    "well_left": [0.55, -0.35, 0.55, 1.05, -0.9],
}


def _env():
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):        # scene prints a banner
        from chess_sim.config import EnvConfig
        from chess_sim.env import ChessSimEnv
        env = ChessSimEnv(EnvConfig())
    return env, buf.getvalue()


def probe_mount() -> dict:
    import numpy as np
    import mujoco
    import chess_sim.scene as S
    from chess_sim import rig, tool_reference

    env, _ = _env()
    try:
        body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "so101:gripper")
        cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        rows = {}
        for name, q in JOINT_CONFIGS.items():
            env.data.qpos[env.ik.qpos_adr] = np.asarray(q, float)
            mujoco.mj_forward(env.model, env.data)
            Rb = env.data.xmat[body].reshape(3, 3)
            pb = env.data.xpos[body]
            p_local = Rb.T @ (env.data.cam_xpos[cam] - pb)
            Rc = env.data.cam_xmat[cam].reshape(3, 3)
            R_local = Rb.T @ Rc
            rows[name] = {
                "pos_mm": [round(float(v) * 1000.0, 6) for v in p_local],
                "xyaxes": [round(float(v), 9) for v in
                           (R_local[:, 0].tolist() + R_local[:, 1].tolist())],
                "view_z": [round(float(v), 9) for v in R_local[:, 2]],
            }
        out = {"configs": rows,
               "fovy_model": float(env.model.cam_fovy[cam]),
               "fovy_scene": float(S.wrist_camera_fovy()),
               "camera_source": S.CAMERA_SOURCE,
               "declared": {
                   "reference": {"pos_mm": [round(float(v) * 1000.0, 6) for v in
                                            tool_reference.camera_in_gripper()[0]],
                                 "xyaxes": [round(float(v), 9) for v in
                                            tool_reference.camera_xyaxes()]},
                   "measured_4c": {"pos_mm": [67.656, -2.916, -10.885],
                                   "xyaxes": [-0.845366, 0.155227, 0.511136,
                                              -0.218268, -0.973702, -0.065290]},
               },
               "profile_fovy": rig.fovy_reference_deg(),
               "focal_model_px": float(env.config.control.image_size[1] /
                                       (2.0 * np.tan(np.radians(env.model.cam_fovy[cam]) / 2.0)))}
        return out
    finally:
        env.close()


def probe_projection() -> dict:
    """Predicted pixels from the declared optics vs the compiled camera's own K."""
    import numpy as np
    import mujoco
    from chess_sim import rig, projection

    env, _ = _env()
    try:
        cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        mujoco.mj_forward(env.model, env.data)
        pos = env.data.cam_xpos[cam].copy()
        R = env.data.cam_xmat[cam].reshape(3, 3)
        fovy_model = float(env.model.cam_fovy[cam])
        W, H = env.config.control.image_size
        # off-axis points at three depths along the optical axis (-z)
        pts = []
        for depth, (ox, oy) in ((0.10, (0.035, 0.028)), (0.20, (0.070, -0.045)),
                                (0.34, (0.105, 0.070))):
            world = pos + R @ np.array([ox, oy, -depth])
            pts.append([float(v) for v in world])

        def k(fovy):
            f = H / (2.0 * np.tan(np.radians(fovy) / 2.0))
            return f

        rows = []
        for world in pts:
            pc = R.T @ (np.asarray(world) - pos)
            depth = -pc[2]
            rows.append({"world": [round(v, 9) for v in world],
                         "cam": [round(float(v), 9) for v in pc]})
        fx_model = k(fovy_model)
        fx_profile = rig.focal_px()
        fx47 = k(rig.fovy_reference_deg())
        fx_measured = k(rig.fovy_model_deg())
        pred_model = [[W / 2.0 + fx_model * r["cam"][0] / -r["cam"][2],
                       H / 2.0 - fx_model * r["cam"][1] / -r["cam"][2]] for r in rows]
        pred_profile = [[W / 2.0 + fx_profile * r["cam"][0] / -r["cam"][2],
                         H / 2.0 - fx_profile * r["cam"][1] / -r["cam"][2]] for r in rows]
        # the same points through the project's canonical lens
        K = {"intrinsics": (fx_profile, fx_profile, W / 2.0, H / 2.0),
             "distortion": (0.0,) * 5}
        cv = projection.project_tool_frame(rows and
                                           [np.asarray(r["cam"]) for r in rows], K)
        return {"fovy_model": fovy_model, "fovy_profile": rig.fovy_reference_deg(),
                "fovy_measured_declared": rig.fovy_model_deg(),
                "fx_model": fx_model, "fx_profile": fx_profile, "fx_47": fx47,
                "fx_measured": fx_measured,
                "rows": rows,
                "pred_model": [[round(float(v), 6) for v in p] for p in pred_model],
                "pred_profile": [[round(float(v), 6) for v in p] for p in pred_profile],
                "canonical": [[round(float(v), 6) for v in p] for p in cv]}
    finally:
        env.close()


def probe_chain_simple() -> dict:
    """chain -> tip -> site composition, plus the live mink model's own site."""
    import numpy as np
    import mujoco
    from chess_sim import rig

    env, _ = _env()
    try:
        body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "so101:gripper")
        site = env.ik.site
        mujoco.mj_forward(env.model, env.data)
        Rb = env.data.xmat[body].reshape(3, 3)
        pb = env.data.xpos[body]
        site_local = Rb.T @ (env.data.site_xpos[site] - pb)
        Rsite = Rb.T @ env.data.site_xmat[site].reshape(3, 3)
        tip = np.array([0.0, 0.0, -rig.tip_in_chain_m()])
        gap_mm = float(np.linalg.norm(site_local - tip)) * 1000.0
        return {"site_local_m": [round(float(v), 9) for v in site_local],
                "site_R_in_body": [[round(float(v), 9) for v in row] for row in Rsite],
                "tip_local_m": [round(float(v), 9) for v in tip],
                "site_tip_gap_mm": round(gap_mm, 6),
                "tip_in_chain_m": rig.tip_in_chain_m(),
                "mount_gap_mm": rig.mount_gap_mm(),
                "parked_tip_mm": rig.parked_tip_mm()}
    finally:
        env.close()


PROBES = {"mount": probe_mount, "projection": probe_projection,
          "chain": probe_chain_simple}


if __name__ == "__main__":
    what = sys.argv[1]
    payload = PROBES[what]()
    print(json.dumps(payload, sort_keys=True))
