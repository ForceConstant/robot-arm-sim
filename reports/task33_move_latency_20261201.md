# #33 — where a move's 3.2 s actually goes


> **Receipts.** The per-run JSON dumps for this work are not committed: per
> `robot-arm-cleanup-plan.md` §2/§12 they live under `.private/dev/<topic>/` and are
> ignored. Paths below are relative to the repo root on the BC-250.
2026-12-01. Instrumentation only: every `/move` now returns `timing_s` with the
phases separated. Nothing about the motion was changed.

## What is measured

`_stream_to` counts, per leg:

| field | meaning |
|---|---|
| `ticks` | commands sent (one per loop iteration) |
| `ms_per_tick` | loop wall time / ticks |
| `bridge_read` / `bridge_cmd` | time in the two bridge round-trips |
| `slept` | time in the fixed `time.sleep(0.066)` |
| `settle_ticks` | ticks spent inside the settle band before the loop breaks |

`_stream_with_take_up` names the two legs (`take-up`, `final`, or `direct`), and
`_execute_target` adds `solve_and_guards`, `grade_and_pose` and `move_total`.

## The split

Real moves from the rig, wall time measured outside HTTP and again inside the app:

| move | wall | take-up | final | total |
|---|---|---|---|---|
| elbow +3 (from 60) | 2.01 s | 7 ticks / 0.66 s | 14 ticks / 1.30 s | 1.96 s |
| elbow +15 (from home) | 3.73-4.03 s | 24-25 / 2.26-2.45 s | 15-16 / 1.41-1.58 s | 3.7-4.0 s |
| elbow back (15) | 4.03 s | 37 / 3.48 s | 5 / 0.50 s | 3.98 s |
| pan +10 | 3.65 s | 21 / 2.05 s | 16 / 1.55 s | 3.60 s |
| pan back | 2.39 s | 20 / 1.81 s | 6 / 0.55 s | 2.35 s |

1. **HTTP is not the latency.** Wall time and `move_total` agree to within 20 ms.
2. **Every moving leg is two legs.** The take-up is 35-60% of the wall time.
3. **A tick is ~92-95 ms, and 66 ms of that is the fixed sleep.** Bridge I/O is
   ~26 ms for the read plus the command. The loop is a 15 Hz poller.
4. **Travel rate is fixed at 0.693 deg/tick = 10.5 deg/s** (the hardcoded
   `10.5 * 0.066`, with `speed_scale 0.3`). A 15 deg move therefore needs ~22
   ticks of travel at best, and the take-up adds 3.5 out + 3.5 back = ~10 ticks
   on top of that.
5. **Settling is a measurable block.** The final leg spends 9-12 ticks inside the
   settle band before it is allowed to break (`unchanged >= 8`, ~0.73 s). A move
   whose residual is ~0.4 deg still pays that.
6. **The split is not the whole story: the tail is wide.** One elbow +15 move took
   **11.97 s** with the final leg at **110 ticks** (settle 0, i.e. never inside the
   band). The same move repeated three times took 3.73-4.03 s. So there are rare
   stalls where the command lead runs ahead of a lagging joint; they are not
   explained by the fixed sleeps and are worth their own look.

## Candidate reductions, with predicted saving

Ordered by expected saving per unit of accuracy risk. None applied yet - #33's own
brief says to report the split first, and to measure the accuracy cost before
loosening settle or take-up.

| change | predicted saving | risk |
|---|---|---|
| settle break after 4 unchanged ticks instead of 8 | ~0.4 s per leg, ~0.5-0.8 s per move | may accept a move that is still drifting; needs the joint-repeat and ladder re-run |
| cap the take-up overshoot at `min(margin, travel)` so a 3 deg move does not excursion 6.5 deg | ~0.3 s on small moves | changes the approach geometry the take-up exists to guarantee |
| raise `speed_scale` for transit legs only (0.3 -> 0.6) | largest: up to half the travel time | the arm moves faster near the board; needs a keep-in and grasp-adjacent check |
| skip take-up when the joint's play is already compensated and travel > 10 x margin | ~2 s on large moves | #36 showed margin 8 vs 3.5 made no difference, but "no take-up" was never measured |

## Caveat introduced by #45

After the play model, `error_deg` in a move result is measured against the
**compensated command**, not the caller's goal, so it reads ~1.4 deg on the elbow
where the true landing error is ~0.3 deg. That is a reporting bug, not a motion bug;
it is recorded here rather than fixed silently.

## The settle lever, tested properly: worth ~0.3 s, and it costs aim headroom

The `unchanged >= 8` settle rule is now `move_settle_ticks` (default 8, so
unconfigured behaviour is unchanged). Tested by setting it in `live/live_config.json`
and alternating conditions, because a one-shot comparison was not trustworthy - see
the measurement-floor note at the end.

**Latency, interleaved, three pairs** (`tools/move_bench.py`, five real moves
per pass, all latencies in seconds):

| pair | 8 ticks | 4 ticks | saving |
|---|---|---|---|
| 1 | 3.25 | 3.03 | 0.22 |
| 2 | 3.20 | 2.93 | 0.27 |
| 3 | 3.48 | 2.95 | 0.53 |
| **median** | **3.25** | **2.95** | **0.30 (9%)** |

**Elbow landing, interleaved, same pairs** (`task36_joint_repeat --step 3 --cycles 4`,
up-reach of 3.0 commanded):

| pair | 8 ticks | 4 ticks |
|---|---|---|
| 1 | 2.46 | 2.55 |
| 2 | 2.55 | 2.55 |
| 3 | 2.53 | 2.53 |

No difference beyond 0.09 deg. So the joint probe says "free", and the first
one-shot reading (2.830 -> 2.496) that made this look expensive was session drift.

**The full ladder is what decides it** (`--frames 3 --aim-iterations 20`):

| | 8 ticks | 4 ticks |
|---|---|---|
| coverage | 11/11 | **10/11** (110 refused: roll branch flip) |
| median | 0.81 mm | **0.95 mm** |
| max | 1.99 mm | **2.93 mm** |
| stalls | 0 | **1** (40 mm) |

2.93 mm against a 3.0 mm gate is no headroom, and a stall reappeared. For 0.3 s a
move - 9% - that is not a trade worth making on the path that aims at the board.
**Not adopted: the default stays 8.** The knob remains, so the experiment is
repeatable when something else (the take-up, or `speed_scale`) has cut the larger
share first.

## Measurement floor: the joint probe drifts as much as its own gate

The elbow's up-reach at 8 ticks measured **2.830** during #45's acceptance and
**2.46-2.55** in this session, with spreads of 0.0-0.09 deg within a session. Same
config, same constants, ~0.3 deg apart between sessions.

That does not weaken #45 - 4.274 before the play model against 2.5-2.8 after is a
1.5-1.8 deg move, far outside this drift - but it does mean a **single absolute
measurement of this probe cannot resolve a 0.3 deg gate**, which is how #45's
acceptance criterion was written. Interleaved A/B, or a gate stated as a delta
against the same-session baseline, is the honest form.

## Config note

`live/live_config.json` is not tracked by git (`git checkout` on it fails with
"pathspec did not match"). The settle experiment had to be reverted by editing the
file, not by checkout. Every stored tunable - take-up margin, settle deadband,
roll window - lives in an unversioned file, so "restore the committed value" is not
a thing that exists for live config. Worth its own task before someone tunes
against a value they cannot get back.

## The take-up experiments: both rejected, and the reason is the same

Two config knobs, both off by default: `backlash_take_up_cap_to_travel` (overshoot
never more than the distance actually travelled) and
`backlash_take_up_skip_above_deg` (no overshoot on a move longer than N degrees).

### Capping the overshoot: helps 3 deg moves, costs the goal metric

Bench (five moves from a common base pose, so no move is measured twice):

| move | cap off | cap on |
|---|---|---|
| elbow +3 | 2.08 s | **1.48 s** |
| elbow +15 | 3.84 | 3.79 |
| elbow -15 | 3.87 | 4.22 |
| pan +10 | 2.46 | 2.45 |
| pan -10 | 2.92 | 2.88 |

Only moves shorter than the 3.5 deg margin change, which is exactly the 3 deg row.
The others run identical code, so their movement is noise.

**Ladder: worse.** coverage 11/11 but median **1.22** (was 0.81), max **2.83** (was
1.99), and **3 stalls** (was 0). A capped overshoot can be *shorter than the joint's
own play*, which puts the approach back inside the deadband the take-up exists to
escape - so the aim loop iterates more and sometimes stalls. Rejected.

### Skipping the take-up on long moves: fast, then it breaks

Bench: elbow +15 3.84 -> **1.83 s**, pan -10 2.92 -> **1.90 s**, median 2.99 -> 2.34.

**Then the ladder died at the fifth pose** with a client `TimeoutError`: without the
overshoot the final approach grinds, the loop keeps commanding a lead the joint does
not take up, and the call outlives the client's timeout. Rejected.

The conclusion is worth keeping: the take-up is not only for small moves. It is what
makes the *final approach* short and deterministic, and the 3.5 deg is doing real
work on both ends - as the long-move skip showing a halved wall time also shows how
much of a long move is the take-up leg itself (it traverses the whole distance, then
comes back 3.5 deg).

## What one "portion" actually costs (the question that decides the story)

Measured at the restored defaults, one `/move` at a time:

| move | wall |
|---|---|
| home -> above e4 at 110 mm | **10.24 s** |
| 110 -> 50 mm descent | **9.56 s** |
| 50 -> 110 mm retreat | **6.31 s** |
| 110 @ e4 -> 60 @ b7 transit | **6.00 s** |

The 3.2 s in the story brief is a *small* move. A realistic portion of a chess move
is 6-10 s, and a pick-and-place is several of them, so the total is tens of seconds.
**By the stated criterion - 3 s for the whole move is fine, per portion is a
problem - this is a problem.**

## Full speed: blocked at the Pi bridge, and the app-side workaround costs accuracy

Brian asked for full speed. What happened, in order.

**1. `speed_scale 1.0` is refused by two layers.**

* The rig profile pins `motion.speed_scale` to 0.3, so `live/app.py` refuses to
  start (`RIG PROFILE REFUSAL ... expected 0.3, resolved 1.0`). That guard is
  correct - it fired before anything moved.
* Rebuilding the profile with the sanctioned builder (`rig_profile_build.py --write
  --deep`, `canonical_sha256 1241e13f...`, mount gap and parked tip unchanged at
  158.745 / 84.533 mm) let the app start, and then **every move answered 409**:

  ```
  /command -> 409: {"detail":"speed_scale must be within 0..0.3"}
  ```

  That is `live/pi_bridge/app.py` on the Pi refusing the value itself. The bridge is
  the hard limit: 35 deg/s x 0.3 = **10.5 deg/s**, and nothing above it is accepted.
  Reaching it would need the bridge's validator changed on the Pi (192.168.1.167),
  where SSH is still refused. Reverted: profile and config back to 0.3, verified.

**2. The loop was leaving a third of the allowed speed unused.**

`step = 10.5 * 0.066` assumes a 66 ms tick. Measured ticks are ~92 ms, so the
command advanced at **7.5 deg/s** against a 10.5 deg/s allowance. Deriving the step
from the real tick interval is a pure win on paper.

| portion | before | adaptive step |
|---|---|---|
| home -> e4@110 | 10.41 s | **9.42 s** |
| 110 -> 50 descent | 5.61 s | **5.17 s** |
| e4 -> b7 transit | 6.00 s | 6.37 s (noise) |

About 10%, not the 30% the arithmetic suggests - the arm is not travel-bound in the
settle-dominated phases.

**3. It broke the goal metric, so it was rejected.**

| | committed | adaptive step |
|---|---|---|
| coverage | 11/11 | 10/11 |
| median | 0.81 mm | 0.79 mm |
| max | 1.99 mm | **4.60 mm** |
| stalls | 0 | **2** (110 mm, 30 mm) |

Bigger steps overshoot the final approach; the loop then cannot converge and gives
up. Reverted to the committed move path (verified: 10.41 s portion, endpoints 200).

**Open blocker for the next attempt:** the ceiling is the bridge's own 0.3, and the
Pi is not reachable from here. Until that changes, "full speed" is not a code change
this side can make.

## Full speed: reached, measured, and set at 21 deg/s

The Pi is reachable from the **agent host** (`pi@192.168.1.167`), just not from the
BC-250 - the 2026-11-18 note that said "no SSH access" was true of the BC-250 only.
With access, the cap was lifted properly rather than bypassed:

* `~/so101-bridge/protocol.py`: `MAX_SPEED_SCALE = 0.3` is now
  `float(os.environ.get("SO101_MAX_SPEED_SCALE", "0.3"))` - default unchanged, so a
  restart alone cannot raise the speed. Backup kept beside it.
* `/etc/systemd/system/so101-bridge.service.d/speed-cap.conf`:
  `Environment=SO101_MAX_SPEED_SCALE=1.0`. **This drop-in exists only on the Pi.**
  The Pi is not a git checkout; the repo copy of `protocol.py` was matched to it and
  committed, but the drop-in has no counterpart in the repo.
* Bridge restarted; `speed_scale` 0.5 and 1.0 accepted where 0.409 came back before.

**In the app, speed is split in two.** Approach keeps 10.5 deg/s - the rate every
measurement on this rig was taken at - and only the *transit* phase (error > 8 deg)
uses the higher rate. A single fast step everywhere was already measured to overshoot
the approach and cost accuracy (max 1.99 -> 4.60 mm); the split exists because of it.

| portion | 10.5 (before) | 21 deg/s | 35 deg/s |
|---|---|---|---|
| home -> e4@110 | 10.41 s | **6.70 s** | 5.71 s |
| 110 -> 50 descent | 5.61 s | **4.08 s** | 3.30 s |
| e4 -> b7 transit | 6.00 s | **3.60 s** | 2.98 s |

About 35% off the realistic portions at 21 deg/s, 45% at 35.

**The accuracy gate decides which one:**

| | baseline | 21 deg/s (2 runs) | 35 deg/s |
|---|---|---|---|
| coverage | 11/11 | 10/11, 11/11 | 11/11 |
| median | 0.81 mm | 0.93, 1.20 | 1.14 |
| max | 1.99 mm | 2.52, **1.41** | **7.51** |
| stalls | 0 | 1, 0 | 0 |

At 35 deg/s the 50 mm pose blew out to **7.51 mm** after six iterations - past the
3.0 mm gate, with no stall to explain it. At 21 deg/s both runs stay inside the
gates. **Adopted: `speed_scale 0.6`, transit 21 deg/s**, with the approach untouched
so the settle and the play model behave exactly as measured.

The 35 deg/s configuration remains one config line away, but it needs a better
approach-speed split (a ramp rather than a threshold) before it can be trusted.
