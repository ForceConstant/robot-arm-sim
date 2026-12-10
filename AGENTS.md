# Robot Arm Chess Lab

## Current scope

Current delivery authority: `docs/ROADMAP.md` (Brian, 2026-11-03). Completed
Phases 0–8 are bounded foundations; **Phase 9 is next**. Phase 11 is in
progress: a CPU ACT execution-runtime receipt exists, but local training paths
for both the control and vision models are still required. Develop and qualify core
software in simulation before real autonomous integration. Product target is
one follower with wrist-only vision, Pi 4 direct camera/servo I/O and watchdog,
and BC-250 central processing/model inference/training where qualified. Existing
two-arm simulation remains a debug/regression fixture, not proof of single-arm
reach or permission to buy another follower. Follow the phase requested by the
user; the roadmap is not authorization to implement all future phases at once.

## Invariants

- **Home before every task (Brian, 2026-11-25).** Any work that moves the arm
  begins by driving it to the stored home pose — tip above the middle of the
  board, `recovery_joints`, currently `(pan -12.37, lift -13.02, elbow 4.80,
  flex 98.34, roll 0.00)`. Reason: a task left the arm parked at a working pose
  from a previous experiment, off the board and low, and the next vision run
  then reported "no markers" and a soft image — which looked like a camera
  fault and cost an hour of diagnosis. Home is the only pose from which the
  wrist camera is known to see the board. Use `POST /recover` (or
  `tools/home_arm.py`), then confirm the tip is within 50 mm of board centre
  (Brian, 2026-11-28: exact centring is not required; the stored pose is a
  repeatable camera starting point). The actual distance is printed every run;
  if it exceeds 50 mm, investigate the board pose or re-derive `recovery_joints`
  rather than relaxing the gate again. Homing does not actuate the gripper.

- Current-mount Phase 8 rerun: `docs/PHASE8_UPDATED_OFFSETS.md` and
  `reports/phase8_updated_*.json`. The unchanged CAD jaw passes 64/64 source
  paths after retries; a span-only candidate passes 25/25 crowded cases. Keep
  geometry; qualify finer span selection before redesigning fingers. Candidate
  overrides are experiments, not live defaults. Four cardinal spans and a
  conservative 2-D clearance heuristic do not prove mechanical impossibility.
- Tray qualification must assert distinct actual target coordinates. A reset
  clears capture bookkeeping and otherwise sends every capture to slot zero.
- Phase 9 (complete 2026-11-03 for a stated envelope; 94.0% turn resolution
  accepted by Brian, self-model occlusion queued to Phase 10): wrist-only
  registration uses the printed 4-marker mat, with all board measurements
  relative to the table (surface = mat + slab = 3.7 mm, marker face = 0.5 mm,
  arm datum = 30 mm)
  (`chess_sim/fiducials.py`, mat thickness `BoardConfig.mat`), a saved
  hand-eye/lens calibration (`chess_sim/wrist_calibration.py`) and measured
  joints. Never feed simulator camera or board truth to inference; the checker
  fit stays only as a marker-free ablation. Empty references are epoch-bound and
  must be re-captured after any re-registration. Measured: registration 8/8
  within 2 mm/1°, 0 false confirmations in 200 turns, turn resolution 94.0%
  (95% target, gap named) — see `docs/PHASE9_WRIST_ONLY.md`.

- Phase 11 runtime evidence: `docs/PHASE11_RUNTIME_QUALIFICATION.md`. This is a
  sub-gate receipt: Phase 11 also requires local training of control **and**
  vision models (scope change 2026-11-03). Full ACT execution is qualified on
  BC-250 **CPU** only. Tinygrad/WebGPU ACT, the 450M SmolVLA
  action artifact and the 5.44B MolmoAct2 artifact are rejected; do not cite the
  old tiny-MLP or 35B-VLM receipts as ACT/VLA execution evidence. A fresh HTTP
  JPEG is not a verified capture timestamp, so probe latency is not a
  motion-safety claim.

- Phase 11b training evidence: `docs/PHASE11B_CONTROL_TRAINING.md` and
  `reports/phase11b_*.json`. Full ACT (51,565,446 parameters) trained locally on
  the BC-250 CPU on a 48-bucket product corpus (768 recorded / 756 verified
  successes; 18,144 samples, episode-level split). Held-out L1 beats
  hold-position in all three seeds (+7.6 / +17.2 / +2.1%, mean +9.0%), but the
  gain is **capture-only**: move buckets are -10.5 / +4.6 / -18.1%. Do not call
  this a qualified controller or use it for quiet moves; Phase 12 evaluates
  move and capture families separately and may retain scripted control. The
  private corpus and checkpoints stay under `.private/phase11b/`.

- **Board placement is a per-session input, never a calibration constant (Brian,
  2026-11-27).** In real life the mat is put down by hand, so its position and
  yaw differ every session and there will always be a constant offset relative to
  whatever was stored. `camera_in_tool` is a hardware constant; `live/board.json`
  is a per-session measurement. Never re-fit the camera mount to absorb a board
  offset — that corrupts the hardware constant with a session artifact. Register
  the board from images at the start of a session, then re-pin it with
  `tools/repin_rig_state.py --file board.json --why "<reason>"` as a recorded
  test step (`docs/TESTS.md` §0c; decision 2026-11-27: the board stays in the
  pinned set and is re-pinned every session) and leave the mount alone.
  Evidence: `reports/block5r_wide3_20261127.md` (a mount re-fit over one volume
  produced a consistent ~15 mm "correction" that is board placement, and a joint
  mount+board fit still left 17 px held-out because distance trades against focal
  length).

- Current interactive layout: `hardware/current_layout.json` / `docs/LAYOUT_OPTIMIZATION.md`
  (one follower via `ROBOT_ARM_COUNT=1`, 90 mm board-edge-to-base-frame gap,
  extended base with a 462.4 mm frame datum so its bottom is coplanar with the
  3.2 mm board underside at 430 mm, no separate riser, centred board, latest
  custom jaw, position-priority IK). The 2026-11-02
  stock-tool `product_twin.json` is a historical Phase 8 baseline, not current
  runtime layout. Keep nominal reach separate from crowded/perturbed reliability.

- Keep upstream provenance and history. `upstream` is
  `qalby-tech/embryo_lab_chess_so101`; `origin` is `ForceConstant/robot-arm-sim`.
- Physics/rendering are owned by one worker thread. HTTP must not touch MuJoCo.
- Default to simulation only. Do not import hardware drivers, open serial ports
  or add Docker/socket/host mounts to the application.
- The expert uses oracle simulator state. Wrist-only observation selection is
  NOT a claim that camera-only perception or control works.
- Preserve real contact grasps. Do not hide failures with welds, teleportation,
  loose success thresholds or unreported resets.
- Pause resumes the active controller stack. Stop cancels it; a subsequent Start
  resets an interrupted world. Reset is an explicit scene reset.
- Do not stop other GPU consumers or unrelated containers.

## Simulation harness — read before writing a measurement loop (2026-12-01)

Any tool that poses the scene, renders and scores over more than a handful of cases
must use `tools/sim_harness.py` and follow `docs/SIM_HARNESS.md`. Short version:

- **render once, measure many** — `FrameCache`; **never** re-chair the scene per cell
- detection is 14 ms and deterministic: cache it (`measure_grid(..., segs=...)`)
- the cost is `estimate_vps`, not the render (1456 ms vs 6.8 ms on a 95-segment frame)
- `parallel_map` sizes to the **8 physical cores**, never 16, and never shares a GL context
- `python -u`, one `.jsonl` line per unit, `timeout` longer than the work, resumable
- prove equivalence: a speed-up that moves a number is a bug

Reference result: a 576-cell sweep went from **1362 s to 22.7 s** with **576/576
identical** outputs. If a new harness cannot show that, it is not ready.

## Kanban board — keep it current (Brian, 2026-11-30)

A self-hosted Vikunja board is the shared view of this project's work. The one
canonical project is **Chess Robot Arm** (project id 4):

- External (Pangolin): **https://board.search.dontexist.com**
- LAN / API: `http://192.168.1.138:3456` (`/api/v1`; recipe: `vikunja-board` skill)
- Kanban view id 29: Backlog 21, In progress 22, Done 23.

The duplicate `Robot-arm` project was removed on 2026-11-30 to avoid confusion.
`docs/ROADMAP.md` and the reports under `reports/` remain the authority — the
board is a view, never the source of truth.

**Refer to tasks by number and link.** In chat, reports and commit messages,
name a task as `Chess Robot Arm #N` (its displayed task number) and give its
direct link: `https://board.search.dontexist.com/tasks/<task-id>`. The link uses
the task's numeric **id**, which may differ from `#N`; read both from
`GET /projects/4/tasks` (`identifier` and `id`) rather than guessing. Example:
`Chess Robot Arm #1 — Stage 4 lattice metrology`,
`https://board.search.dontexist.com/tasks/1`. Do not cite a task by title alone.

After any robot-arm work session that changes roadmap state, closes a task, or
produces measured evidence, reconcile the board in the same session: create
missing work, move finished work to **Done**, update descriptions with the
measured result and report links, and record blockers explicitly. Do not invent
progress — only mark done what the evidence supports. Verify the change by
reading tasks/buckets back before reporting it, and cite the task number and
link when reporting it. Tokens for the `agent` account are obtained through the
documented login endpoint; never print credentials in logs or chat. The
container stays bound to the LAN; external access is only through the Pangolin
URL above.

**Queued work goes in In progress, labelled `Queued`.** A task that is next up
and will start as soon as the current one finishes belongs in the **In progress**
bucket, not Backlog, and carries the **`Queued`** label (label id 10, `#ff9800`).
Backlog is only for work that is not yet scheduled; a queued task is committed
work, just not started. When it actually starts, drop the `Queued` label; when it
finishes, move it to Done.

**Closing a task carries its evidence (Brian, 2026-11-30).** When moving a task to
Done, put the result and its verification *into the task itself* — update the
description or add a comment — and **attach the artefacts** (GIF, plot, image,
report), not just a path. A closed task must be auditable from the board alone:
what was run, the measured numbers, the gate verdict, what it did NOT prove, the
commit hash, and the file that shows it. Text in the description/comment, media
via the attachment endpoint.

## Checks / release

- Runtime dependencies are pinned in `requirements.lock`; test-only dependencies
  are pinned separately in `requirements-test.lock`.
- At the start of a session that needs project Python, run
  `scripts/ensure_venv.sh`. It checks/rebuilds `.venv` against the container's
  system Python 3.11; never point it at an interpreter under `/tmp`. Then run
  `MUJOCO_GL=egl .venv/bin/python -m pytest -q tests`.
- Exercise real browser loading, camera images, start/pause/resume/stop/reset,
  wrist-only observation contract and mobile overflow. Prefer Playwright from
  the shared Dockhand checkout when available.
- `git diff --check`; stage only intended source, never `.venv` or `.private`.
- Commit/push and publish a versioned runtime bundle, compose and checksums.
- Deploy only the authorized `robot_arm` stack using `scripts/deploy.py`;
  collect the Dockhand job result and verify the running renderer/controls.
- Update the project notes at `/home/node/obsidian/Chess-Robot-Arm*.md` when
  architecture or measured environment readiness changes. Physical gates remain
  independent of simulator-environment readiness.

## Review films (2026-11-30)

Every review film — any GIF or still sequence offered as evidence — is produced
only by `tools/review_film.py`, whose camera (`Camera.WRIST`), source
(`reference`), lens (47.0 deg), rotation (none) and resolution (640x480) come
from the committed baseline `reports/review_baseline/manifest.json`; callers
pass square/tip steps and optional overlays and cannot set any of those.
A film varies exactly one variable, declared with
`--delta lens|mount|rotation|pose|scene` (two is refused), and that delta is
written into every frame's caption and into the film manifest. Before encoding,
the tool re-renders the baseline pose and compares it with
`reports/review_baseline/e4_home.png`: a no-delta film must be pixel-identical
(0 differing pixels) and any undeclared visual change is refused before a file
is written. A film without a caption delta line is not evidence — do not attach
one and do not cite one.

## BC-250 CachyOS simulation workstation — mandatory (2026-11-15)

**No robot-arm simulation, render, benchmark, sweep, calibration solve or test
run happens on the Unraid/Docker host. None. Not even one frame or one IK
solve.** On 2026-11-15 a 27-scenario marker-fusion sweep on that host triggered
an OOM condition that impacted Docker services; the rule is now absolute rather
than a preference.

- If the BC-250 is unreachable, check power and power it on only when asked
  (`start-cachyos`). Do not reboot to select an OS: the default CachyOS install
  (hostname `cachyos-gaming`) is the only OS in use, combining gaming and robot
  work. The old CachyOS root remains at `/mnt/old-root`; check it for anything
  missing from the migration before reinstalling or rebuilding.
- Local work is limited to editing, `git`, `py_compile`/lint, and reading files.
  Anything that imports `chess_sim`, `mujoco`, `cv2` or a training stack runs on
  the workstation.
- Sync the working tree before running, and never mirror over generated data.

Brian requested that future robot-arm simulation and test-case runs use the
BC-250 on CachyOS rather than Unraid. The workstation is `cachyos`
(`brian@192.168.1.171`, hostname `cachyos-gaming`), with the project at
`/home/brian/robot-arm-sim` and
the user launcher at `~/.local/bin/robot-arm-sim`.

- Before running project simulations or tests, synchronize the current working
  tree to the BC-250 and check its Git revision/status; do not test an old clean
  clone when the active source has uncommitted changes. Exclude `.private`,
  generated datasets/runs, `dist`, virtualenv/toolchain directories and private
  CAD assets. If a case needs the custom gripper, sync only the licensed
  `.private/gripper-assets` pack separately into the matching ignored path; never
  include it in Git or copy unrelated receipts/logs. Preserve the BC-250's own
  generated data; do not use destructive mirroring.
- Use `robot-arm-sim test` for the suite, `robot-arm-sim python <script>` for
  project tools, or `robot-arm-sim serve` for a localhost-only simulator. The
  launcher selects the user-local Python 3.11 environment and sets
  `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.
- EGL rendering has been verified on `AMD BC-250 (radeonsi, gfx1013)`. MuJoCo
  physics remains CPU-executed; this workstation setup does **not** mean the
  simulation/test physics or PyTorch training uses GPU compute. Do not add ROCm,
  alter kernel/GPU settings, start a persistent service, or change containers as
  part of routine test execution.
- Keep workload duration and scope explicit. A renderer smoke check is not a
  full test-suite or long-run qualification; preserve that distinction in
  reports. If a GPU fault appears, stop further GPU work and report it rather
  than trusting subsequent results without recovery.
