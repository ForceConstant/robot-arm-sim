"""Two finger-mounted lasers: one red board spot per jaw; midpoint = aim point.

Test/calibration only (Brian, 2026-12-19).  The physical test fingers each carry
a laser pointing straight out along the finger, so the two spots sit on opposite
sides of the tool axis and their midpoint is the real aim point -- independent
of jaw opening.  The tactical/production fingers have no lasers; this scene
mode is therefore off by default and never required by a grasp path.

The spots are visual-only (contype/conaffinity 0, no mass).  Their positions are
derived from the model's own jaw pose and the tool axis: no oracle board state.
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import gripper, tool_frames

# Measured gripper origin -> tip centre (docs/TIP_FRAME_CONVENTION.md).
TIP_DEPTH_M = tool_frames.TIP_DEPTH_MM / 1000.0

LEFT = "finger_laser_left"
RIGHT = "finger_laser_right"
SPOT_NAMES = (LEFT, RIGHT)
SPOT_RADIUS_M = 0.004          # 8 mm spot on the board
SPOT_THICKNESS_M = 0.0005       # flat ellipsoid sitting on the print
SPOT_LIFT_M = SPOT_THICKNESS_M + 0.0002

GRIPPER_BODY = "so101:gripper"
JAW_LEFT_BODY = "so101:cad:parallel_jaw_left"
JAW_RIGHT_BODY = "so101:cad:parallel_jaw_right"
GRIPPER_JOINT = "so101:gripper"


def add_finger_lasers(spec: mujoco.MjSpec) -> None:
    """Add the two test-only laser spot bodies (no-op if already present)."""
    if any(g.name == LEFT for g in spec.worldbody.geoms):
        return
    spec.add_material(name="mat_finger_laser", rgba=[1.0, 0.0, 0.0, 1.0],
                      specular=0.0, shininess=0.0)
    for name in SPOT_NAMES:
        body = spec.worldbody.add_body(name=name + "_body", pos=[0, 0, 0],
                                       mocap=True)
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                      size=[SPOT_RADIUS_M, SPOT_RADIUS_M, SPOT_THICKNESS_M],
                      material="mat_finger_laser", contype=0, conaffinity=0,
                      density=0)


def _body_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def spot_targets(model: mujoco.MjModel, data: mujoco.MjData, *,
                 board_z: float, tip_depth_m: float = TIP_DEPTH_M):
    """Board-plane hits (metres, world) for the left and right finger lasers.

    Each beam is parallel to the tool approach axis and starts at the fingertip
    on its jaw: the tool-axis tip point offset by half the measured fingertip
    gap along the jaw-span direction.  Returns ``[left_hit, right_hit]`` or
    ``None`` when the custom parallel jaws are not in this model.
    """
    gid = _body_id(model, GRIPPER_BODY)
    jl = _body_id(model, JAW_LEFT_BODY)
    jr = _body_id(model, JAW_RIGHT_BODY)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT)
    if min(gid, jl, jr, jid) < 0:
        return None
    origin = np.asarray(data.xpos[gid], float)
    R = np.asarray(data.xmat[gid], float).reshape(3, 3)
    axis = -R[:, 2]
    tip = origin + tip_depth_m * axis
    angle = float(data.qpos[model.jnt_qposadr[jid]])
    gap = max(float(gripper.angle_to_gap(angle)), 0.0)
    lateral = np.asarray(data.xpos[jl], float) - np.asarray(data.xpos[jr], float)
    lateral = lateral - axis * float(lateral @ axis)
    norm = float(np.linalg.norm(lateral))
    if norm < 1e-9:
        return None
    lateral = lateral / norm
    hits = []
    for sign in (+1.0, -1.0):           # +lateral is the left jaw side
        start = tip + sign * 0.5 * gap * lateral
        if abs(float(axis[2])) < 1e-6:
            hits.append(start)
        else:
            distance = (board_z - float(start[2])) / float(axis[2])
            hits.append(start + distance * axis)
    return hits


def update(model: mujoco.MjModel, data: mujoco.MjData, *,
           board_z: float, tip_depth_m: float = TIP_DEPTH_M):
    """Move the two red spots to the current finger-laser hits (cheap)."""
    geom_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in SPOT_NAMES]
    if any(gid < 0 for gid in geom_ids):
        return None
    targets = spot_targets(model, data, board_z=board_z,
                           tip_depth_m=tip_depth_m)
    if targets is None:
        return None
    for gid, hit in zip(geom_ids, targets):
        body_id = int(model.geom_bodyid[gid])
        mocap_id = int(model.body_mocapid[body_id])
        data.mocap_pos[mocap_id] = np.asarray(hit, float) + np.array(
            [0.0, 0.0, SPOT_LIFT_M])
        data.mocap_quat[mocap_id] = [1.0, 0.0, 0.0, 0.0]
    # Position mocap bodies before the caller renders from this forward state.
    mujoco.mj_forward(model, data)
    return targets
