"""ChessSimEnv: the SO-101 playing chess in MuJoCo.

    env = ChessSimEnv(EnvConfig())
    env.reset(START_FEN)
    result = env.execute(MoveTask(from_square="g1", to_square="f3"))  # scripted expert
    obs = env.step(action)                                            # or drive the joints yourself
    frame = env.render(Camera.EXTERNAL)

`execute` and a policy rollout are scored by the same rule (`evaluate`), so an
expert demonstration and a learned attempt are directly comparable.
"""
from __future__ import annotations

from typing import Callable
from . import gripper
from . import aim_laser as laser_geom
from . import finger_lasers as finger_laser_geom

import chess
import math
import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from .assets import piece_asset_name, piece_tint
from .config import (ARM_PLAYS, JOINTS, START_FEN, AppearanceConfig, Camera, EnvConfig, FailureReason,
                     JointName, JointPose, Square, square_at, square_index)
from .controller import PickPlaceController, grasp_plan, SPAN_MARGIN_TOLERANCE
from .ik import So101Ik
from .reach import MAX_IK_ERROR, MAX_TILT, ReachMap
from .scene import (ARM_PREFIX, FILL_LIGHT_DIFFUSE, key_diffuse, lookat_xyaxes, mast_lens, overhead_camera, PieceSlot, arm_rest_pose, build_arm, build_scene,
                    export_xml, piece_slots)
from .tasks import AnyTask, CaptureTask, MoveTask, Task, TaskFamily
from .vision_geometry import Localization

# Candidate jaw-span directions: preserve the qualified cardinal order.
SPAN_DIRECTIONS = (np.array([0.0, 1.0]), np.array([0.0, -1.0]),
                   np.array([1.0, 0.0]), np.array([-1.0, 0.0]))
GRASP_HEIGHT = 0.016      # tool height above the board used to map out reachable squares
# The CAD jaw span prefilter uses axisymmetric piece radii and a lane envelope,
# not its full swept volume. A 12 mm margin admitted a jaw path that selected
# an adjacent piece in a crowded h8/g8 repro; 8 mm excludes that observed
# interference while retaining the measured 7.3 mm rescue for fresh repro.
# Actual MuJoCo contacts and per-step piece-drift aborts remain authoritative;
# this candidate is provisional pending focused and held-out qualification.
CAMERA_FIELDS = ("camera_height", "camera_offset", "camera_fovy", "camera_over_board", "camera_aim", "camera_roll")

OnStep = Callable[[np.ndarray], None]


class Record(BaseModel):
    """Frozen output value; holds numpy arrays as they are."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)


class CameraImages(Record):
    """What each camera saw, HxWx3 uint8. Indexed by camera: `images[Camera.TOP]`.

    The shape is checked on the way in, which is worth the microsecond once
    frames come from a real camera rather than the renderer.
    """

    frames: dict[Camera, np.ndarray] = {}

    @field_validator("frames")
    @classmethod
    def _check_frames(cls, frames: dict) -> dict:
        for camera, frame in frames.items():
            if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                raise ValueError(f"{camera} frame must be HxWx3 uint8, got "
                                 f"{frame.shape} {frame.dtype}")
        return frames

    def __getitem__(self, camera: Camera) -> np.ndarray:
        return self.frames[camera]

    def __contains__(self, camera: Camera) -> bool:
        return camera in self.frames

    def __iter__(self):
        return iter(self.frames)

    def __len__(self) -> int:
        return len(self.frames)

    def items(self):
        return self.frames.items()


class Observation(Record):
    time: float
    joint_pos: np.ndarray                      # the six joints, radians
    joint_vel: np.ndarray
    images: CameraImages = CameraImages()      # one frame per configured camera
    fen: str = ""


class Layout(Record):
    """Where the board and the arm were placed for this episode."""

    board_origin: tuple[float, float]
    arm_start: JointPose


class PieceSnapshot(Record):
    """Where every piece stood at a moment - the baseline `evaluate` scores against."""

    pieces: dict[Square, tuple[float, float]]

    def __getitem__(self, square: Square) -> tuple[float, float]:
        return self.pieces[square]

    def __contains__(self, square: Square) -> bool:
        return square in self.pieces

    def items(self):
        return self.pieces.items()


class TaskResult(Record):
    """The verdict on one attempt, scripted or learned."""

    task: AnyTask
    success: bool
    placement_error: float                     # meters from the target
    upright: bool
    disturbed: list[Square]                    # squares whose pieces moved
    picked: Square | None                      # square of the piece that actually moved
    right_piece: bool
    steps: int
    reason: FailureReason | None = None
    waypoints_precise: bool = True             # diagnostic: the expert's waypoints hit tolerance
    released: bool | None = None
    supported: bool | None = None
    settled: bool | None = None
    phase10_complete: bool | None = None

    @property
    def commit_eligible(self) -> bool:
        """Transaction gate; legacy synthetic results fall back to success."""
        return bool(self.success if self.phase10_complete is None
                    else self.phase10_complete)

    @property
    def instruction(self) -> str:
        return self.task.instruction


class TransactionResult(Record):
    """Compound physical transaction with an explicit whole-move commit gate.

    ``ChessSimEnv.position`` remains the physical-scene mirror and is updated
    after each attempted primitive. The caller's game state must only advance
    when ``commit_allowed`` is true for the entire transaction.
    """

    tasks: tuple[AnyTask, ...]
    results: tuple[TaskResult, ...]
    complete: bool
    commit_allowed: bool
    failed_step: int | None = None
    reason: str | None = None


class ChessSimEnv:
    def __init__(self, config: EnvConfig = EnvConfig()):
        self.config = config
        self.board = config.board                     # live geometry: reset() may shift its origin
        self.position = chess.Board(None)             # mirror of what stands on the board
        self.spec = build_scene(config.board, config.appearance, dual_arms=config.dual_arms)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self._board_mocap = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "board")]
        self.layout = Layout(board_origin=config.board.origin, arm_start=arm_rest_pose())
        self._tray_margin = config.board.origin[0] - config.board.half_extent - config.board.tray_x
        self.control_hz = config.control.hz
        self.substeps = max(1, int(round(1.0 / (self.control_hz * self.model.opt.timestep))))

        self.slots = piece_slots(config.board, config.appearance.piece_scale,
                                 config.appearance.piece_set)
        self._slot_body = {s.body: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, s.body)
                           for s in self.slots}
        self._slot_qpos = {s.body: self.model.jnt_qposadr[self.model.body_jntadr[self._slot_body[s.body]]]
                           for s in self.slots}
        self._slot_dof = {s.body: self.model.jnt_dofadr[self.model.body_jntadr[self._slot_body[s.body]]]
                          for s in self.slots}
        self._square_slot: dict[int, PieceSlot] = {}
        self._captured: list[PieceSlot] = []

        self.ik = So101Ik(self.model, build_arm(config.board).compile(), prefix=ARM_PREFIX)
        self._joint_qpos = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, ARM_PREFIX + n)] for n in JOINTS])
        self._joint_dof = np.array([self.model.jnt_dofadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, ARM_PREFIX + n)] for n in JOINTS])
        self._actuators = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, ARM_PREFIX + n)
                           for n in JOINTS]

        self.cameras = tuple(config.control.cameras)
        self._noise_rng = np.random.default_rng()
        self._noise_from = np.zeros(len(JOINTS))   # the perturbation ramps between draws:
        self._noise_to = np.zeros(len(JOINTS))     # a wander, not a jolt that shakes a piece loose
        self.noise_suppressed = False    # the expert sets this for its precise servo phases
        self._renderer: mujoco.Renderer | None = None
        # Diagnostics read by the incident recorder; they describe intent, not state.
        self.diagnostic_phase = 'idle'
        self.diagnostic_ik = None       # last IK verdict: residual, tilt, span, offset
        self.diagnostic_stall = None    # set when the controller had to abort a phase
        self.diagnostic_target = None
        self.diagnostic_gap = None
        self.diagnostic_offset = np.zeros(3)
        self.diagnostic_contained_contacts = 0   # bounded release grazes accepted
        self._laser_on = bool(config.appearance.aim_laser)
        self._finger_lasers_on = bool(config.appearance.finger_lasers)
        self._laser_tip_depth_m = laser_geom.TIP_DEPTH_M
        self._orbit = None               # (lookat, distance, azimuth, elevation)
        self.controller = PickPlaceController(self)
        self._step_count = 0
        self.reach = self._compute_reach()

    # -- lifecycle -----------------------------------------------------------

    @staticmethod
    def home_pose() -> np.ndarray:
        """Nominal parked joint pose; dual-arm scenes override this to park clear."""
        return arm_rest_pose().to_array()

    def reset(self, position: str | chess.Board = START_FEN, rng=None) -> Observation:
        """Lay out a position (FEN board field, full FEN or board) and park the arm.

        With `rng` (anything with `uniform`, e.g. random.Random) the board is
        shifted and the arm's start pose jittered within `RandomizationConfig`;
        without it both are nominal. The draw is kept in `layout`.
        """
        nominal = self.config.board.origin
        random_ = self.config.randomization
        shift = random_.board_shift
        origin = nominal if rng is None else (nominal[0] + rng.uniform(-shift, shift),
                                              nominal[1] + rng.uniform(-shift, shift))
        yaw = None
        if rng is not None and (random_.board_yaw or random_.board_side):
            # the board set down as a person sets it down: a little turned, off-centre
            origin = (origin[0] + rng.uniform(-random_.board_side, random_.board_side), origin[1])
            yaw = self.config.board.yaw + rng.uniform(-random_.board_yaw, random_.board_yaw)
        self._move_board(origin, yaw)
        if rng is not None and random_.camera:
            draw = np.random.default_rng(rng.getrandbits(32))
            self.place_camera(self.config.appearance.model_copy(update=AppearanceConfig.sample_camera(draw)))
        if rng is not None and self.config.action_noise.enabled:
            # only with noise on, so runs without it draw exactly what they always did
            self._noise_rng = np.random.default_rng(rng.getrandbits(32))
        if isinstance(position, chess.Board):
            position = position.board_fen()
        # A bare board field is a position, not a game state: the side to move is
        # whoever plays next, and the arm plays black.
        side = "w" if ARM_PLAYS == "white" else "b"
        self.position = chess.Board(position if " " in position else f"{position} {side} - - 0 1")
        self._square_slot = {}
        self._captured = []
        pool = {s.body: s for s in self.slots}
        for square, piece in self.position.piece_map().items():
            slot = next((s for s in pool.values() if s.piece == piece), None)
            if slot is None:
                raise ValueError(f"position needs more {piece} than the set contains")
            del pool[slot.body]
            self._square_slot[square] = slot
            x, y = self.board.square_center(square)
            self._place(slot, x, y, self.board.top)
        for i, slot in enumerate(pool.values()):
            x, y = self.board.graveyard_slot(i)
            self._place(slot, x, y, self.board.table_top)

        start = self.home_pose().copy()
        if rng is not None:
            jitter = self.config.randomization.arm_joint_jitter
            ranges = self.model.actuator_ctrlrange[self._actuators]
            start = np.array([float(np.clip(v + rng.uniform(-jitter, jitter), *limits))
                              for v, limits in zip(start, ranges)])
        self.layout = Layout(board_origin=self.board.origin, arm_start=JointPose.from_array(start))
        self.data.qpos[self._joint_qpos] = start
        gripper.seed_coupled(self.model, self.data, ARM_PREFIX)
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        if self._laser_on:
            laser_geom.update(self.model, self.data, board_z=float(self.board.top),
                              tip_depth_m=self._laser_tip_depth_m)
        if self._finger_lasers_on:
            finger_laser_geom.update(self.model, self.data,
                                    board_z=float(self.board.top))
        action = start
        for _ in range(int(self.config.control.settle_seconds * self.control_hz)):
            self.apply_action(action)
        self._step_count = 0
        return self.observe()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def recolor(self, appearance: AppearanceConfig) -> None:
        """Apply colors and lighting to the compiled scene without recompiling.
        Piece size, the piece set and the board texture stay as built."""
        m = self.model
        for slot in self.slots:
            mat = m.material(f"mat_{piece_asset_name(slot.piece)}")
            mat.rgba[:] = piece_tint(slot.piece, appearance.white_rgba, appearance.black_rgba,
                                     self.config.appearance.piece_set)
        m.geom("table").rgba[:] = [*appearance.table_rgb, 1.0]
        if self.config.appearance.table_surface != "plain":     # a textured table is tinted by its material
            m.material("table_mat").rgba[:] = [*appearance.table_rgb, 1.0]
        backdrop = m.material("backdrop_mat")
        backdrop.rgba[:] = [*appearance.backdrop_tint, 1.0]
        backdrop.emission = appearance.backdrop_brightness
        key = m.light("key")
        direction = np.asarray(appearance.light_dir, dtype=float)
        direction /= np.linalg.norm(direction)
        key.dir[:] = direction
        key.pos[:] = -2.4 * direction + [0, 0, 0.4]
        key.diffuse[:] = key_diffuse(appearance)
        key.ambient[:] = appearance.ambient
        m.light_bulbradius[key.id] = appearance.shadow_softness
        m.light("fill").diffuse[:] = FILL_LIGHT_DIFFUSE * appearance.fill_intensity
        self.config = self.config.model_copy(update={"appearance": self.config.appearance.model_copy(
            update={k: getattr(appearance, k) for k in
                    ("white_rgba", "black_rgba", "table_rgb", "light_intensity", "light_dir",
                     "light_color", "fill_intensity", "ambient", "shadow_softness",
                     "backdrop_tint", "backdrop_brightness")})})

    def _move_board(self, origin, yaw: float | None = None) -> None:
        """Put the board's centre at `origin` (world x/y), turned by `yaw` when given.
        Pieces are not moved; reset() lays them out afterwards."""
        origin = (float(origin[0]), float(origin[1]))
        self.data.mocap_pos[self._board_mocap][:2] = origin
        update: dict = {}
        if origin != self.board.origin:
            update["origin"] = origin
        if yaw is not None and yaw != self.board.yaw:
            self.data.mocap_quat[self._board_mocap] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            update["yaw"] = float(yaw)
        if update:
            board = self.board.model_copy(update=update)
            if yaw is not None:
                # the tray keeps its distance from the board's left edge as the board moves
                update["tray_x"] = board.origin[0] - board.half_extent - self._tray_margin
                board = board.model_copy(update={"tray_x": update["tray_x"]})
            self.board = board
            # which squares the scripted grasp can work on depends on where they are
            self.reach = self._compute_reach()

    def place_camera(self, appearance: AppearanceConfig) -> None:
        """Stand the workspace camera where `appearance` says, without recompiling:
        a camera's position, orientation and field of view are model fields."""
        m = self.model
        camera = m.camera(str(Camera.TOP))
        pos, target, fovy, up = overhead_camera(self.board, appearance, mast_lens(self.config.board))
        xyaxes = lookat_xyaxes(pos, target, up)
        frame = np.column_stack([xyaxes[:3], xyaxes[3:], np.cross(xyaxes[:3], xyaxes[3:])])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, frame.reshape(-1))
        camera.pos[:] = pos
        camera.quat[:] = quat
        camera.fovy[:] = fovy
        self.config = self.config.model_copy(update={"appearance": self.config.appearance.model_copy(
            update={k: getattr(appearance, k) for k in CAMERA_FIELDS})})

    def _compute_reach(self) -> ReachMap:
        return ReachMap.compute(self.board, self._tool_query, grasp_height=GRASP_HEIGHT,
                                executed={} if gripper.CUSTOM else None)

    def _tool_query(self, target: np.ndarray):
        res = self.ik.solve(self.data, target)
        _, mat = self.ik.forward(res.q, np.zeros(3))
        return res, mat

    # -- control -------------------------------------------------------------

    def apply_action(self, action: np.ndarray, on_step: OnStep | None = None) -> None:
        """Command joint targets (six joints, radians) for one control period."""
        action = np.asarray(action, dtype=float)
        if on_step is not None:
            on_step(action)                    # the command is what gets recorded
        executed = action + self._action_noise() if self.config.action_noise.enabled else action
        for aid, target in zip(self._actuators, executed):
            self.data.ctrl[aid] = target
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        if self._laser_on:
            laser_geom.update(self.model, self.data, board_z=float(self.board.top),
                              tip_depth_m=self._laser_tip_depth_m)
        if self._finger_lasers_on:
            finger_laser_geom.update(self.model, self.data,
                                    board_z=float(self.board.top))
        self._step_count += 1

    def _action_noise(self) -> np.ndarray:
        """The current perturbation: a new draw every `hold` control steps, reached
        by a linear ramp from the last one."""
        noise = self.config.action_noise
        if self.noise_suppressed:
            return np.zeros(len(JOINTS))
        phase = self._step_count % noise.hold
        if phase == 0:
            self._noise_from = self._noise_to
            self._noise_to = self._noise_rng.normal(0.0, noise.joint_std, len(JOINTS))
            if not noise.perturb_gripper:
                self._noise_to[JOINTS.index(JointName.GRIPPER)] = 0.0
        return self._noise_from + (self._noise_to - self._noise_from) * (phase / noise.hold)

    def step(self, action: np.ndarray, on_step: OnStep | None = None,
             images: bool = True) -> Observation:
        """One control period. Reward and termination are the caller's rule -
        see `chess_sim.rewards` and `env.evaluate`. Pass `images=False` when the
        caller will not look at them: rendering is most of the cost of a step."""
        self.apply_action(action, on_step)
        return self.observe(images=images)

    # -- scripted expert -----------------------------------------------------

    def execute(self, task: Task, on_step: OnStep | None = None,
                override=None, observed_source_xy: tuple[float, float] | None = None,
                reobserve_source: Callable[[], Localization | None] | None = None,
                span_hint: np.ndarray | None = None) -> TaskResult:
        """Carry out a task with the scripted expert and score it.

        This plans against the simulator state, so it is a demonstrator, not an
        inference-time policy: use it to collect data and to set the bar.
        """
        before = self.piece_snapshot()
        started = self._step_count
        slot = self._slot_for(task)
        if slot is None:
            return self._rejected(task, FailureReason.NO_PIECE)
        if task.family is TaskFamily.MOVE:
            if square_index(task.to_square) in self._square_slot:
                return self._rejected(task, FailureReason.OCCUPIED)
            target, target_z = self.board.square_center(task.to_square), None
        else:
            tray = self.free_tray_slot()
            if tray is None:
                return self._rejected(task, FailureReason.TRAY_FULL)
            target, target_z = tray, self.board.table_top

        precise = self.controller.pick_place(slot, target, on_step, target_z=target_z,
                                            override=override, source_xy=observed_source_xy,
                                            reobserve_source=reobserve_source,
                                            span_hint=span_hint)
        hold_action = self._current_action()
        if self.controller._abort_reason is not None:
            # A hard safety abort freezes the arm at its measured joint pose
            # and preserves the closed gripper command. Replaying the last
            # target for release_seconds would let a servo continue the very
            # motion that the contact guard stopped.
            hold_action[:5] = self.arm_joint_positions()[:5]
        for _ in range(int(self.config.control.release_seconds * self.control_hz)):
            self.apply_action(hold_action, on_step)
        result = self.evaluate(task, before, steps=self._step_count - started,
                               waypoints_precise=bool(precise))
        self._commit(task, result)
        return result

    def execute_localized(self, task: Task, localization: Localization,
                          on_step: OnStep | None = None,
                          max_sigma_m: float = 0.004,
                          min_confidence: float = 0.7,
                          reobserve_source: Callable[[], Localization | None] | None = None,
                          span_hint: np.ndarray | None = None) -> TaskResult:
        """Execute from a camera-derived source point, abstaining on uncertainty.

        The detector's pixel and calibration are upstream; simulator truth is
        not consulted to choose the grasp coordinate. The evaluator still uses
        physical simulated state after the attempt, as in all task scoring.
        """
        if not localization.acceptable(max_sigma_m=max_sigma_m,
                                       min_confidence=min_confidence):
            raise ValueError("localized target uncertainty/confidence exceeds grasp gate")
        if span_hint is None and localization.span_rad is not None:
            span_hint = np.array([math.cos(localization.span_rad),
                                  math.sin(localization.span_rad)])
        return self.execute(task, on_step=on_step,
                            observed_source_xy=localization.world_xy,
                            reobserve_source=reobserve_source,
                            span_hint=span_hint)

    def execute_transaction(
            self, tasks: list[Task] | tuple[Task, ...],
            localize_source: Callable[[Task, int], Localization | None], *,
            on_step: OnStep | None = None,
            max_sigma_m: float = 0.004,
            min_confidence: float = 0.7,
            reobserve_source: Callable[[Task, int], Localization | None] | None = None,
    ) -> TransactionResult:
        """Run a sequence of primitives and authorize commit only as a whole.

        The localizer is called immediately before each primitive, allowing
        later steps to observe the scene after earlier physical changes. A
        missing, uncertain, failed, or interrupted step stops the transaction;
        callers must not commit a chess move from a partial sequence.
        """
        sequence = tuple(tasks)
        results: list[TaskResult] = []
        for index, task in enumerate(sequence):
            localization = localize_source(task, index)
            if localization is None or not localization.acceptable(
                    max_sigma_m=max_sigma_m, min_confidence=min_confidence):
                return TransactionResult(
                    tasks=sequence, results=tuple(results), complete=False,
                    commit_allowed=False, failed_step=index,
                    reason="source localization missing or uncertain")
            reobserve = (None if reobserve_source is None else
                         lambda task=task, index=index: reobserve_source(task, index))
            result = self.execute_localized(
                task, localization, on_step=on_step,
                max_sigma_m=max_sigma_m, min_confidence=min_confidence,
                reobserve_source=reobserve)
            results.append(result)
            if not result.commit_eligible:
                return TransactionResult(
                    tasks=sequence, results=tuple(results), complete=False,
                    commit_allowed=False, failed_step=index,
                    reason=(f"primitive task failed: {result.reason}" if not result.success else
                            "primitive task incomplete: release/support/settling verification failed"))
        complete = bool(sequence) and len(results) == len(sequence)
        return TransactionResult(
            tasks=sequence, results=tuple(results), complete=complete,
            commit_allowed=complete,
            reason=None if complete else "empty transaction")

    def move(self, from_square, to_square, on_step: OnStep | None = None) -> TaskResult:
        return self.execute(MoveTask(from_square=square_at(from_square),
                                     to_square=square_at(to_square)), on_step)

    def capture(self, square, on_step: OnStep | None = None) -> TaskResult:
        return self.execute(CaptureTask(square=square_at(square)), on_step)

    # -- scoring -------------------------------------------------------------

    def piece_snapshot(self) -> PieceSnapshot:
        """Where every piece on the board stands right now; pass it to `evaluate`."""
        return PieceSnapshot(pieces={square_at(sq): tuple(self.piece_position(slot)[:2])
                                     for sq, slot in self._square_slot.items()})

    def evaluate(self, task: Task, before: PieceSnapshot, steps: int = 0,
                 waypoints_precise: bool = True) -> TaskResult:
        """Score an attempt against the snapshot it started from.

        A move succeeds when the piece stands within `tolerances.placement` of
        the target square, upright, and nothing else was displaced. A capture is
        looser about where it lands - what matters is that the piece left the
        board, stayed upright and disturbed nothing still in play.
        """
        tol = self.config.tolerances
        slot = self._slot_for(task)
        if slot is None:
            return self._rejected(task, FailureReason.NO_PIECE, steps)
        position = self.piece_position(slot)
        target = np.asarray(task.target_xy(self))
        error = float(np.linalg.norm(position[:2] - target))
        upright = self.piece_upright(slot) > tol.upright_min
        surface_z = (self.board.table_top if task.family is TaskFamily.CAPTURE
                     else self.board.top)
        expected_body_z = surface_z - slot.geometry.bottom_offset + 0.0015
        supported = abs(float(position[2]) - expected_body_z) <= 0.005
        dof = self._slot_dof[slot.body]
        velocity = self.data.qvel[dof:dof + 6]
        settled = (float(np.linalg.norm(velocity[:3])) <= 0.01
                   and float(np.linalg.norm(velocity[3:6])) <= 0.2)
        moving_body = self._slot_body[slot.body]
        released = True
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            if contact.dist >= 0:
                continue
            body1 = int(self.model.geom_bodyid[contact.geom1])
            body2 = int(self.model.geom_bodyid[contact.geom2])
            if ((body1 == moving_body and self._is_robot_body(body2))
                    or (body2 == moving_body and self._is_robot_body(body1))):
                released = False
                break
        moved = {square: float(np.linalg.norm(
            self.piece_position(self._square_slot[square_index(square)])[:2] - np.asarray(xy)))
            for square, xy in before.items()}
        disturbed = [square for square, distance in moved.items()
                     if square != task.source and distance > tol.disturbance]
        # Which piece actually moved. With several pieces in play, going to the
        # wrong square is a failure of grounding and needs telling apart from a
        # clumsy grasp of the right one.
        picked = max(moved, key=moved.get, default=None)
        if picked is None or moved[picked] <= tol.disturbance:
            picked = None

        if not waypoints_precise:
            # Oracle geometry is useful for measuring the physical outcome,
            # but it must never turn a controller-declared failed/aborted
            # execution into success or authorize a transaction commit.
            success = False
            reason = FailureReason.CONTROLLER_ABORT
        elif task.family is TaskFamily.CAPTURE:
            off_board = not self.board.on_field(position[:2])
            success = off_board and error < tol.tray and upright and not disturbed
            reason = None if success else (
                FailureReason.STILL_ON_BOARD if not off_board else
                FailureReason.MISSED_TRAY if error >= tol.tray else
                FailureReason.FELL if not upright else FailureReason.DISTURBED)
        else:
            success = error < tol.placement and upright and not disturbed
            reason = None if success else (
                FailureReason.PLACEMENT if error >= tol.placement else
                FailureReason.FELL if not upright else FailureReason.DISTURBED)
        phase10_complete = bool(success and waypoints_precise and released and supported and settled)
        return TaskResult(task=task, success=bool(success), placement_error=error, upright=upright,
                          disturbed=disturbed, picked=picked, right_piece=picked == task.source,
                          steps=steps, reason=reason, waypoints_precise=waypoints_precise,
                          released=released, supported=supported, settled=settled,
                          phase10_complete=phase10_complete)

    def _is_robot_body(self, body_id: int) -> bool:
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        return bool(name and name.startswith("so101:"))

    def _commit(self, task: Task, result: TaskResult) -> None:
        """Keep the mirror honest: a piece that physically reached its target has
        moved, even when the attempt is flagged for disturbing a neighbor."""
        tol = self.config.tolerances
        source = square_index(task.source)
        if not result.upright or source not in self._square_slot:
            return
        if task.family is TaskFamily.CAPTURE:
            if result.placement_error < tol.tray and not self.board.on_field(
                    self.piece_position(self._square_slot[source])[:2]):
                self._captured.append(self._square_slot.pop(source))
                self.position.remove_piece_at(source)
            return
        if result.placement_error >= tol.placement:
            return
        destination = square_index(task.to_square)
        self._square_slot[destination] = self._square_slot.pop(source)
        move = chess.Move(source, destination)
        if move in self.position.legal_moves:
            self.position.push(move)
        else:   # keep the mirror consistent even for moves no chess rule allows
            self.position.set_piece_at(destination, self.position.remove_piece_at(source))

    def _rejected(self, task: Task, reason: FailureReason, steps: int = 0) -> TaskResult:
        return TaskResult(task=task, success=False, placement_error=0.0, upright=True, disturbed=[],
                          picked=None, right_piece=False, steps=steps, reason=reason)

    def _slot_for(self, task: Task) -> PieceSlot | None:
        return self._square_slot.get(square_index(task.source))

    # -- what the arm can attempt here ---------------------------------------

    def executable_moves(self) -> list[chess.Move]:
        """Quiet legal moves the expert can execute here: reachable endpoints
        where some jaw span has clearance from the neighbors and a
        collision-free arm solution."""
        moves = []
        for move in self.reach.executable_moves(self.position):
            slot = self._square_slot[move.from_square]
            plan = grasp_plan(slot.geometry, self.board)
            source = np.array([*self.board.square_center(move.from_square), plan.z_grasp])
            target = np.array([*self.board.square_center(move.to_square), plan.z_grasp])
            if (self.grasp_span(source, plan.off_open, exclude=slot) is not None
                    and self.grasp_span(target, plan.off_hold, exclude=slot) is not None):
                moves.append(move)
        return moves

    def executable_captures(self) -> list[int]:
        """Squares whose piece the arm can lift and set down in the tray."""
        slot_xy = self.free_tray_slot()
        if slot_xy is None:
            return []
        tray = np.array(slot_xy)
        out = []
        for square, slot in self._square_slot.items():
            if square not in self.reach.squares:
                continue
            plan = grasp_plan(slot.geometry, self.board)
            source = np.array([*self.board.square_center(square), plan.z_grasp])
            target = np.array([*tray, plan.z_grasp])
            if (self.grasp_span(source, plan.off_open, exclude=slot) is not None
                    and self.grasp_span(target, plan.off_hold, exclude=slot) is not None):
                out.append(square)
        return out

    def free_tray_slot(self) -> tuple[float, float] | None:
        """The next unused discard position, or None once the tray is full."""
        if len(self._captured) >= self.board.tray_slots:
            return None
        return self.board.tray_slot(len(self._captured))

    def active_slots(self) -> list[PieceSlot]:
        """Every piece the arm has to work around: those on squares and those
        already in the discard tray."""
        return list(self._square_slot.values()) + self._captured

    # -- observation ---------------------------------------------------------

    def observe(self, images: bool = True) -> Observation:
        frames = {cam: self.render(cam) for cam in self.cameras} if images else {}
        return Observation(time=float(self.data.time),
                           joint_pos=self.arm_joint_positions().copy(),
                           joint_vel=self.data.qvel[self._joint_dof].copy(),
                           images=CameraImages(frames=frames), fen=self.position.fen())

    def render(self, camera: Camera | str = Camera.TOP,
               orbit: dict | None = None) -> np.ndarray:
        """Render one camera. `orbit` overrides `camera` with a free camera
        (azimuth/elevation in degrees, distance and lookat in metres)."""
        if self._laser_on:
            laser_geom.update(self.model, self.data, board_z=float(self.board.top),
                              tip_depth_m=self._laser_tip_depth_m)
        if self._finger_lasers_on:
            finger_laser_geom.update(self.model, self.data,
                                    board_z=float(self.board.top))
        if self._renderer is None:
            width, height = self.config.control.image_size
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        if orbit is None:
            self._renderer.update_scene(self.data, camera=str(camera))
        else:
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam)
            cam.lookat[:] = np.asarray(orbit['lookat'], dtype=float)
            cam.distance = float(orbit['distance'])
            cam.azimuth = float(orbit['azimuth'])
            cam.elevation = float(orbit['elevation'])
            self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def render_segmentation(self, camera: Camera | str = Camera.TOP) -> np.ndarray:
        """Render MuJoCo object IDs for geometric occlusion masking.

        The returned two-channel integer image is renderer metadata, not a
        controller observation of object poses. Callers may mask known robot
        geometry while retaining ordinary RGB frames for localization.
        """
        if self._renderer is None:
            width, height = self.config.control.image_size
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.enable_segmentation_rendering()
        try:
            self._renderer.update_scene(self.data, camera=str(camera))
            return self._renderer.render()
        finally:
            self._renderer.disable_segmentation_rendering()

    def orbit_default(self) -> dict:
        """Starting free-camera view, framed on the board from the external pose."""
        board = self.board
        lookat = np.array([0.0, 0.0, board.top])
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, str(Camera.EXTERNAL))
        if cid >= 0:
            pos = self.model.cam_pos[cid]
            delta = pos - lookat
            distance = float(np.linalg.norm(delta))
            azimuth = float(np.degrees(np.arctan2(-delta[1], delta[0]))) % 360.0
            elevation = float(np.degrees(np.arcsin(np.clip(-delta[2] / distance, -1, 1))))
        else:
            distance, azimuth, elevation = 0.9, 130.0, -35.0
        return {"lookat": lookat.tolist(), "distance": distance,
                "azimuth": azimuth, "elevation": elevation}

    def arm_joint_positions(self) -> np.ndarray:
        return self.data.qpos[self._joint_qpos]

    def _current_action(self) -> np.ndarray:
        return np.array([self.data.ctrl[a] for a in self._actuators])

    # -- pieces --------------------------------------------------------------

    def slot_at(self, square: int | str | Square) -> PieceSlot | None:
        return self._square_slot.get(square_index(square))

    def piece_position(self, slot: PieceSlot) -> np.ndarray:
        return self.data.xpos[self._slot_body[slot.body]].copy()

    def piece_upright(self, slot: PieceSlot) -> float:
        return float(self.data.xmat[self._slot_body[slot.body]].reshape(3, 3)[2, 2])

    def set_piece_pose(self, slot: PieceSlot, position, quat, zero_velocity=False) -> None:
        adr = self._slot_qpos[slot.body]
        self.data.qpos[adr:adr + 3] = position
        self.data.qpos[adr + 3:adr + 7] = quat
        if zero_velocity:
            dof = self._slot_dof[slot.body]
            self.data.qvel[dof:dof + 6] = 0

    def _place(self, slot: PieceSlot, x: float, y: float, surface_z: float) -> None:
        z = surface_z - slot.geometry.bottom_offset + 0.0015
        self.set_piece_pose(slot, [x - slot.geometry.center[0], y - slot.geometry.center[1], z],
                            [1, 0, 0, 0], zero_velocity=True)

    # -- grasp geometry ------------------------------------------------------

    def jaw_clearance(self, xy, direction=None, exclude: PieceSlot | None = None):
        """Clearance margin (meters) of a jaw-span `direction` at `xy`, or of the
        best direction as (direction, margin) when none is given.

        The moving jaw opens toward +direction and needs `moving_jaw_room` of
        free space past the piece; the fixed prong sits on -direction and needs
        `fixed_prong_room`. The margin is the smaller of the two surpluses.
        """
        clearance = self.config.clearance
        xy = np.asarray(xy, dtype=float)
        others = [(self.piece_position(sl)[:2] - xy, sl.geometry.collider_radius)
                  for sl in self.active_slots() if sl is not exclude]
        lane = clearance.lane_fraction * self.board.square
        if gripper.CUSTOM:
            lane = max(lane, gripper.PROFILE['finger_halfwidth_m'] + .002)

        def room(d):
            """Free distance along `d` to the nearest piece surface."""
            best = clearance.probe_distance
            for rel, radius in others:
                along, across = np.dot(rel, d), float(d[0] * rel[1] - d[1] * rel[0])
                if along > 0 and abs(across) < lane:
                    best = min(best, along - radius)
            return best

        def margin(d):
            if gripper.CUSTOM:
                # A symmetric tool has no stationary-prong shortcut. This is a
                # conservative heuristic; full compound contacts remain active.
                needed = max(clearance.moving_jaw_room, clearance.fixed_prong_room)
                return float(min(room(d), room(-d)) - needed)
            return float(min(room(d) - clearance.moving_jaw_room,
                             room(-d) - clearance.fixed_prong_room))

        if direction is not None:
            return margin(np.asarray(direction, dtype=float))
        return max(((d, margin(d)) for d in SPAN_DIRECTIONS), key=lambda o: o[1])

    def span_options(self, xy, exclude: PieceSlot | None = None):
        """All four jaw-span directions at `xy` with their clearance margins, best first."""
        return sorted(((d, self.jaw_clearance(xy, d, exclude)) for d in SPAN_DIRECTIONS),
                      key=lambda o: -o[1])

    # Deterministic fallback seeds for the local IK. A near-rank target can be
    # reachable from one posture and not another, and mink's QP is a local solver;
    # the first seed (zero delta) keeps the previous single-shot behaviour.
    SPAN_SEED_OFFSETS = (
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.35, -0.35, 0.0, 0.0),
        (0.0, -0.35, 0.35, 0.0, 0.0),
        (0.35, 0.25, -0.2, 0.0, 0.0),
        (-0.35, 0.25, -0.2, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 3.141592653589793),
    )
    # Fixed quasi-random retry seeds in [0, 1]^5, mapped onto the joint ranges
    # only after the cheap local seeds fail.  Deterministic, so a run is
    # reproducible; 16 draws reach the near-rank posture b1/c1 need.
    SPAN_RANDOM_SEEDS = np.random.default_rng(20261103).uniform(size=(16, 5))

    def grasp_span(self, point, offset, exclude: PieceSlot | None = None) -> np.ndarray | None:
        """Jaw-span direction to work at world `point` (tool point `offset`): the
        direction with the most clearance that the arm can realize with the tool
        near vertical and without folding into itself. None when no direction has
        both clearance and a solution.

        Each direction is retried from a few deterministic postures before it is
        rejected, because the local IK can miss a reachable target from one seed.
        The arm is left exactly as it was found.
        """
        limits = self.model.actuator_ctrlrange[self._actuators][:5]
        current = self.data.qpos[self._joint_qpos[:5]].copy()
        seeds = [current] + [
            np.clip(current + np.asarray(delta, dtype=float), limits[:, 0], limits[:, 1])
            for delta in self.SPAN_SEED_OFFSETS[1:]]
        seeds += [limits[:, 0] + u * (limits[:, 1] - limits[:, 0])
                  for u in self.SPAN_RANDOM_SEEDS]
        try:
            tolerance = SPAN_MARGIN_TOLERANCE if gripper.CUSTOM else 0.0
            ordered = [(d, m) for d, m in self.span_options(point[:2], exclude)
                       if m >= -tolerance]
            for direction, _ in ordered:
                # Warm start: the same target with no tool offset often lands in
                # the basin the offset solve needs, at the cost of one extra solve.
                warm = self.ik.solve(self.data, point, offset=np.zeros(3), span=direction)
                for seed in [current, warm.q] + seeds[1:]:
                    self.data.qpos[self._joint_qpos[:5]] = seed
                    mujoco.mj_forward(self.model, self.data)
                    res = self.ik.solve(self.data, point, offset=offset, span=direction)
                    if res.position_error <= MAX_IK_ERROR and res.tilt <= MAX_TILT:
                        return direction
            return None
        finally:
            self.data.qpos[self._joint_qpos[:5]] = current
            mujoco.mj_forward(self.model, self.data)

    # -- export --------------------------------------------------------------

    def export_xml(self, path: str) -> str:
        """Standalone MuJoCo XML of the scene in its current position: open it
        with `python -m mujoco.viewer --mjcf <path>`."""
        return export_xml(self.spec, path, self.model, self.data)
