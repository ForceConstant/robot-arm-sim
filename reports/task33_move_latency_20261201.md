# #33 — where a move's 3.2 s actually goes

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
