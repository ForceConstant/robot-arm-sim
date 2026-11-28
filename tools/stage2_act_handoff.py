#!/usr/bin/env python3
"""Stage 2 bounded-skill ACT handoff — simulation-side, no physical arm commands.

Scripted Cartesian control reaches the approach pose and the square.  The ACT
skill owns ONLY the last-centimetre alignment: from the wrist image and the
explicit goal it proposes a bounded correction to the grasp point, executed as
a short absolute-joint chunk under the existing contact guards.  The qualified
guarded scripted primitives then perform close/lift/carry/placement and are the
safety fallback on any abstention or unsafe command.  Chunk cadence (replan
every 5 vs a full 30-step chunk) is measured on the same frozen held-out set.

This file never imports a hardware driver or issues HTTP.  All close/lift
happens inside MuJoCo.  Runner env:

  ROBOT_GRIPPER=cad_parallel ROBOT_GRIPPER_ASSETS=.private/gripper-assets-5y \
  ROBOT_PIECE_SET=printed ROBOT_PIECE_ASSETS=.private/piece-assets-v9-brian-parallel-knight \
  PYTHONPATH=. ~/.local/bin/robot-arm-sim python tools/stage2_act_handoff.py ...
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "training" / "probes"))

from chess_sim import (AppearanceConfig, Camera, CaptureTask, ChessSimEnv, ControlConfig,
                       EnvConfig, RandomizationConfig, TaskFamily)
from chess_sim import gripper
from chess_sim.config import PER_EPISODE_PLACEMENT
from chess_sim.controller import grasp_plan
from tools.collect_phase11b import BucketSampler
from tools.stage2_torch_bootstrap import activate
from tools.stage2_handoff_policy import (ACTION_HOLD, CADENCES, HANDOFF_RANGE_M, LIFT_MIN_M,
                                         MAX_ACTIONS, admit_chunk, bounded_alignment,
                                         cadence_schedule, file_hash, handoff_trigger,
                                         manifest_hash, unsafe_actions)

SCHEMA = "stage2-bounded-act-handoff/1"
FROZEN_SEED = 20261128
DEFAULT_CASES = 24
DEFAULT_SPARSE = 12


def select_frozen_cases(export_manifest: dict, *, seed: int, cases: int, sparse: int) -> dict:
    """Episode-level held-out capture cases from the Phase 11b test split."""
    rng = random.Random(seed)
    rows = [row for row in export_manifest["episodes_detail"]
            if row["split"] == "test" and "/capture/" in row["bucket"]]
    if len(rows) < cases:
        raise ValueError(f"only {len(rows)} held-out capture episodes, need {cases}")
    rows = sorted(rows, key=lambda row: (row["bucket"], row["episode"]))
    sparse_rows = [r for r in rows if r["bucket"].endswith("/sparse")]
    crowded_rows = [r for r in rows if r["bucket"].endswith("/crowded")]
    chosen = rng.sample(sparse_rows, sparse) + rng.sample(crowded_rows, cases - sparse)
    chosen = sorted(chosen, key=lambda row: (row["bucket"], row["episode"]))
    return dict(schema="stage2-frozen-capture/1", seed=seed,
                source_export_manifest_sha256=manifest_hash(export_manifest),
                heldout_rule="phase11b export test split: every 4th episode per bucket; whole episodes",
                families=["capture"], sparse=len([r for r in chosen if r["bucket"].endswith("/sparse")]),
                crowded=len([r for r in chosen if r["bucket"].endswith("/crowded")]),
                cases=[dict(bucket=row["bucket"], shard=row["shard"], episode=row["episode"],
                            frames=row["frames"], samples=row["samples"]) for row in chosen])


def make_env() -> ChessSimEnv:
    return ChessSimEnv(EnvConfig(
        appearance=AppearanceConfig.sample(np.random.default_rng(FROZEN_SEED), piece_sets=("printed",)),
        randomization=RandomizationConfig(**PER_EPISODE_PLACEMENT),
        control=ControlConfig(image_size=(224, 224), cameras=(Camera.WRIST,))))


def sample_case(env: ChessSimEnv, case: dict, rng: random.Random):
    piece, color, family, crowding = case["bucket"].split("/")
    if family != "capture":
        raise ValueError(f"frozen case is not capture: {case['bucket']}")
    return BucketSampler(piece, color, TaskFamily.CAPTURE, crowding).sample(env, rng)


def goal_for(env: ChessSimEnv, task: CaptureTask) -> np.ndarray:
    """The recorder's explicit-goal contract from live board geometry."""
    src = np.asarray(env.board.square_center(task.source), dtype=float)
    dst = np.asarray(task.target_xy(env), dtype=float)
    return np.asarray([*src[:2], 0.0, *dst[:2], 0.0], dtype=np.float32).reshape(6)


def approach_waypoint(env: ChessSimEnv, task: CaptureTask):
    """Scripted approach pose at the perceived (measured) grasp point."""
    slot = env.slot_at(task.source)
    if slot is None:
        return None
    plan = grasp_plan(slot.geometry, env.board)
    xy = np.asarray(env.piece_position(slot)[:2], dtype=float)
    grasp_pt = np.array([xy[0], xy[1], plan.z_grasp])
    span = env.grasp_span(grasp_pt, plan.off_open, exclude=slot)
    return dict(slot=slot, plan=plan, grasp_pt=grasp_pt, span=span)


def move_to_approach(env: ChessSimEnv, waypoint: dict) -> bool:
    """Scripted Cartesian servo: transit → approach → descend, jaws open."""
    if waypoint["span"] is None:
        return False
    plan, grasp_pt = waypoint["plan"], waypoint["grasp_pt"]
    env.controller._span = waypoint["span"]
    env.controller._abort_reason = None
    env.controller._phase("transit", grasp_pt, plan.gap_open, plan.off_open)
    transit_pt = np.array([grasp_pt[0], grasp_pt[1], env.board.top + env.controller._transit_height()])
    if not env.controller._go(transit_pt, plan.gap_open, plan.off_open, 22, None):
        return False
    axis = env.controller._approach_axis(grasp_pt, plan.off_open)
    env.controller._phase("approach", grasp_pt, plan.gap_open, plan.off_open)
    if not env.controller._go(grasp_pt - axis * 0.06, plan.gap_open, plan.off_open, 14, None, precise=True):
        return False
    return bool(env.controller._descend(grasp_pt, plan.gap_open, plan.off_open, axis, None))


class BoundedPolicy:
    """Wrist-only goal-conditioned ACT adapter with a bounded open-loop horizon."""

    def __init__(self, source: Path, checkpoint: Path, threads: int):
        self.runtime = activate()
        import torch
        from act_runtime import config, load_act
        torch.set_num_threads(threads)
        # Interop threads are process-global in torch; set once for the first
        # policy and leave subsequent seeds on the same setting.
        if not getattr(BoundedPolicy, "_interop_set", False):
            torch.set_num_interop_threads(1)
            BoundedPolicy._interop_set = True
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = load_act(source)(config())
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        proc = saved["processor"]
        self.stats = dict(
            image_mean=torch.tensor(proc["image_mean"])[None, :, None, None],
            image_std=torch.tensor(proc["image_std"])[None, :, None, None],
            state_mean=torch.tensor(proc["state_mean"]), state_std=torch.tensor(proc["state_std"]),
            action_mean=torch.tensor(proc["action_mean"]), action_std=torch.tensor(proc["action_std"]))
        self.torch = torch
        self.checkpoint_sha256 = file_hash(checkpoint)
        self.source_sha256 = file_hash(source)

    def infer(self, image: np.ndarray, joints: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, float]:
        torch, s = self.torch, self.stats
        frame = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
        frame = ((frame - s["image_mean"]) / s["image_std"])[None]
        state = (torch.from_numpy(np.asarray(joints, dtype=np.float32)) - s["state_mean"]) / s["state_std"]
        env_state = torch.from_numpy(np.asarray(goal, dtype=np.float32))
        started = time.monotonic()
        with torch.inference_mode():
            raw = self.model({"observation.images": frame,
                              "observation.state": state[None],
                              "observation.environment_state": env_state[None]})[0]
            chunk = (raw * s["action_std"] + s["action_mean"]).numpy()
        return chunk[0], time.monotonic() - started


def robot_piece_contacts(env: ChessSimEnv, exclude_body: int) -> int:
    count = 0
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        if contact.dist >= 0:
            continue
        bodies = (int(env.model.geom_bodyid[contact.geom1]), int(env.model.geom_bodyid[contact.geom2]))
        if exclude_body in bodies:
            continue
        if ((env._is_robot_body(bodies[0]) and bodies[1] in env._slot_body.values()) or
                (env._is_robot_body(bodies[1]) and bodies[0] in env._slot_body.values())):
            count += 1
    return count


def scripted_baseline(env: ChessSimEnv, task: CaptureTask, *, observed_source_xy=None) -> dict:
    before = env.piece_snapshot()
    started = time.monotonic()
    result = env.execute(task, observed_source_xy=observed_source_xy)
    after = env.piece_snapshot()
    return dict(route="scripted", success=bool(result.success),
                reason=str(result.reason) if result.reason else None,
                placement_error_mm=float(result.placement_error * 1000),
                right_piece=bool(result.right_piece), upright=bool(result.upright),
                disturbed=[str(sq) for sq in result.disturbed], steps=int(result.steps),
                seconds=round(time.monotonic() - started, 3),
                observed_source_xy=None if observed_source_xy is None else [float(v) for v in observed_source_xy],
                before={str(k): [float(v) for v in xy] for k, xy in before.items()},
                after={str(k): [float(v) for v in xy] for k, xy in after.items()})


def bounded_act_attempt(env: ChessSimEnv, task: CaptureTask, waypoint: dict, goal: np.ndarray,
                        policy: BoundedPolicy, cadence: int, repo: Path, request_id: int) -> dict:
    """ACT owns last-centimetre alignment; guarded scripted owns close/lift/carry.

    The bounded ACT chunk is executed as short absolute-joint corrections under
    contact guards.  The resulting tool-point displacement (measured by FK, not
    hand-written projection) is passed to the scripted expert as its corrected
    source point.  Any abstention or unsafe command falls back to the nominal
    source point — the same path as the scripted baseline.
    """
    before = env.piece_snapshot()
    plan, grasp_pt = waypoint["plan"], waypoint["grasp_pt"]
    ctrlrange = env.model.actuator_ctrlrange[env._actuators]
    source_body = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, waypoint["slot"].body))
    commands: list[list[float]] = []
    admissions, observations, latencies = [], [], []
    replans = 0
    fallback_reason = None
    contact_hits = 0
    started = time.monotonic()
    nominal_source = np.asarray(env.piece_position(waypoint["slot"])[:2], dtype=float)

    if not move_to_approach(env, waypoint):
        fallback_reason = "approach_failed"
    else:
        tool_xyz, _ = env.ik.tool_pose(env.data, plan.off_open)
        piece_xyz = env.piece_position(waypoint["slot"])
        triggered = handoff_trigger(tool_xyz, piece_xyz, jaw_open=True, aborted=False)
        observations.append(dict(kind="approach", tool_xyz=[float(v) for v in tool_xyz],
                                 distance_mm=round(float(np.linalg.norm(tool_xyz[:2] - piece_xyz[:2]) * 1000), 3),
                                 trigger=bool(triggered)))
        if not triggered:
            fallback_reason = "approach_outside_window"

    tool_before = np.asarray(env.ik.tool_pose(env.data, plan.off_open)[0][:2], dtype=float)
    if fallback_reason is None:
        for group in cadence_schedule(cadence):
            observation = env.observe(images=True)
            raw_chunk, latency = policy.infer(np.asarray(observation.images[Camera.WRIST]),
                                              observation.joint_pos, goal)
            latencies.append(latency)
            chunk = bounded_alignment(raw_chunk, observation.joint_pos)
            replans += 1
            admission = admit_chunk(
                chunk, observation.joint_pos, ctrlrange, repo=repo,
                request_id=request_id + replans, expected_id=request_id + replans,
                captured_at=time.monotonic() - latency, now=time.monotonic())
            admissions.append(admission)
            if not admission["admitted"]:
                fallback_reason = "policy_abstain"
                break
            for index in group:
                target = np.asarray(chunk[index], dtype=float)
                for _ in range(ACTION_HOLD):
                    env.apply_action(target)
                    commands.append(target.tolist())
                    if robot_piece_contacts(env, source_body):
                        contact_hits += 1
            check = env.piece_snapshot()
            unsafe = unsafe_actions(commands, ctrlrange, before=before, after=check,
                                    source=str(task.source),
                                    tolerance_m=env.config.tolerances.disturbance,
                                    guard_abort=bool(env.controller._abort_reason))
            if unsafe or contact_hits:
                fallback_reason = "unsafe_action"
                break

    tool_after = np.asarray(env.ik.tool_pose(env.data, plan.off_open)[0][:2], dtype=float)
    displacement = tool_after - tool_before
    in_window = bool(np.linalg.norm(displacement) <= HANDOFF_RANGE_M)
    if fallback_reason is None and not in_window:
        fallback_reason = "outside_alignment_window"

    # Corrected source point for the guarded scripted close/lift/carry.  The
    # displacement is clamped to the declared last-centimetre window.
    corrected = nominal_source + np.clip(displacement, -HANDOFF_RANGE_M, HANDOFF_RANGE_M) \
        if fallback_reason is None else nominal_source
    fallback_result = scripted_baseline(env, task, observed_source_xy=corrected)
    after = env.piece_snapshot()
    # The scripted execute() already scored the physical outcome under the
    # shared rule (env.evaluate internally).  Re-scoring after commit would
    # report NO_PIECE, so the execute verdict is authoritative here.
    unsafe = unsafe_actions(commands, ctrlrange, before=before, after=after,
                            source=str(task.source), tolerance_m=env.config.tolerances.disturbance)
    return dict(route="bounded_act", cadence=cadence, success=bool(fallback_result["success"]),
                reason=fallback_result["reason"],
                placement_error_mm=float(fallback_result["placement_error_mm"]),
                right_piece=bool(fallback_result["right_piece"]), upright=bool(fallback_result["upright"]),
                disturbed=fallback_result["disturbed"], steps=int(fallback_result["steps"]),
                seconds=round(time.monotonic() - started, 3),
                commands=int(len(commands)), replans=int(replans),
                inference_s=dict(total=round(float(sum(latencies)), 4),
                                 mean=round(float(np.mean(latencies)), 4) if latencies else None,
                                 max=round(float(np.max(latencies)), 4) if latencies else None),
                admissions=admissions, observations=observations,
                fallback_reason=fallback_reason, fallback_result=fallback_result,
                nominal_source_xy=[float(v) for v in nominal_source],
                corrected_source_xy=[float(v) for v in corrected],
                alignment_displacement_mm=[float(v * 1000) for v in displacement],
                alignment_in_window=in_window,
                lift_ok=bool(fallback_result["success"]), contact_hits=contact_hits,
                unsafe_actions=unsafe, bounded_alignment_applied=bool(commands),
                before={str(k): [float(v) for v in xy] for k, xy in before.items()},
                after={str(k): [float(v) for v in xy] for k, xy in after.items()})


def evaluate(repo: Path, checkpoint_template: str, source: Path,
             seeds: tuple[int, ...], frozen: dict, cases: int, threads: int,
             start: int = 0, checkpoint_path: Path | None = None) -> dict:
    runtime = activate()
    print(json.dumps(runtime), flush=True)
    policies = {}
    for seed in seeds:
        path = Path(checkpoint_template.replace("SEED", str(seed)))
        policies[seed] = BoundedPolicy(source, path, threads)
        print(f"loaded seed {seed}: {policies[seed].checkpoint_sha256[:16]}", flush=True)
    results = []
    for offset, case in enumerate(frozen["cases"][start:start + cases]):
        index = start + offset
        seed = seeds[index % len(seeds)]
        scene_seed = FROZEN_SEED + 7919 * index
        baseline_env = make_env()
        task = sample_case(baseline_env, case, random.Random(scene_seed))
        baseline = scripted_baseline(baseline_env, task)
        results.append(dict(case=case, policy_seed=seed, baseline=baseline))
        baseline_env.close()
        for cadence in CADENCES:
            env = make_env()
            sampled = sample_case(env, case, random.Random(scene_seed))
            waypoint = approach_waypoint(env, sampled)
            if waypoint is None or waypoint["span"] is None:
                result = dict(route="bounded_act", cadence=cadence, success=False,
                              reason="no_approach_waypoint", fallback_reason="no_approach_waypoint",
                              fallback_result=None, lift_ok=False, commands=0, replans=0,
                              unsafe_actions=[], contact_hits=0, admissions=[], observations=[],
                              inference_s=dict(total=0, mean=None, max=None), seconds=0.0)
            else:
                result = bounded_act_attempt(
                    env, sampled, waypoint, goal_for(env, sampled), policies[seed], cadence,
                    repo, request_id=1000 + 100 * index + cadence)
            results[-1][f"act_cadence_{cadence}"] = result
            env.close()
        print(f"case {index + 1}/{len(frozen['cases'])} {case['bucket']} "
              f"baseline={baseline['success']} c5={results[-1]['act_cadence_5']['success']} "
              f"c30={results[-1]['act_cadence_30']['success']}", flush=True)
        if checkpoint_path is not None:
            partial = dict(schema=SCHEMA, results=results, runtime=runtime,
                           frozen=frozen, seeds=list(seeds), start=start, cases=len(results),
                           partial=True)
            checkpoint_path.write_text(json.dumps(partial, indent=2) + "\n")
    return dict(schema=SCHEMA, results=results, runtime=runtime)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint-template", required=True,
                        help="path with literal SEED, e.g. .private/phase11b/run_seedSEED/checkpoint.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--cases", type=int, default=DEFAULT_CASES)
    parser.add_argument("--start", type=int, default=0, help="first frozen case index")
    parser.add_argument("--select-cases", type=int, default=None,
                        help="size of the frozen set (defaults to --cases)")
    parser.add_argument("--sparse", type=int, default=DEFAULT_SPARSE)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.export_manifest.read_text())
    frozen = select_frozen_cases(manifest, seed=FROZEN_SEED,
                                 cases=args.select_cases or args.cases, sparse=args.sparse)
    started = time.monotonic()
    report = evaluate(ROOT, args.checkpoint_template, args.source,
                      tuple(args.seeds), frozen, args.cases, args.threads,
                      start=args.start, checkpoint_path=args.out)
    report.update(frozen=frozen, seeds=list(args.seeds), seconds=round(time.monotonic() - started, 2),
                  source_sha256=file_hash(args.source), checkpoint_template=args.checkpoint_template,
                  scope="simulation only; no physical arm or gripper commands",
                  capture_age="synchronous sim render; NOT a Pi capture-timestamp claim",
                  gate="pre-declared before evaluation: shape/limit/delta/chunk boundary; no gate tuned after results")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("schema", "seeds", "seconds", "source_sha256")}))


if __name__ == "__main__":
    main()
