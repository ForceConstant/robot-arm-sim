# Simulation harness — how to run measurements without wasting the machine

Applies to **every** simulation measurement run on this project: sweeps, descents,
metrology checks, IL training-set generation, anything that poses the scene, renders
and scores. Read this before writing a new `tools/*.py` that loops over poses.

Written 2026-12-01, after a 576-cell sweep took **22m44s at 102% of one core**, with
buffered output, an end-only JSON, and a `timeout` shorter than the work — it would
have lost the entire run.

## The machine

BC-250: **8 physical cores, 16 threads** (SMT). Everything below is about using the
8 cores. SMT adds little for this FP-heavy work and doubles GL-context pressure.

```python
from sim_harness import physical_cores, worker_count
physical_cores()   # 8
worker_count()     # 8       - sized to physical cores, not logical threads
worker_count(64)   # 8       - capped
```

## Where the time actually goes

Measured on one e4@60 mm frame through the capture path. **This is the table that
decides what to optimise** — read it before touching anything:

| stage | 95 segs | 182 segs | 417 segs |
|---|---|---|---|
| scene build (cached) | 0.3 ms | 0.3 ms | 0.3 ms |
| pose + IK | 2.9 ms | 2.9 ms | 2.9 ms |
| MuJoCo render | 6.8 ms | 6.8 ms | 6.8 ms |
| `detect_segments` (LSD) | 14 ms | 14 ms | 14 ms |
| **`estimate_vps` (RANSAC)** | **1456 ms** | **2873 ms** | **6932 ms** |
| whole `measure_grid` | 1476 ms | 2909 ms | 6935 ms |

**98.6% of the cost is the vanishing-point search**, and it grows with segment count.
Render is 6.8 ms. Optimising render would have been pointless; the 2026-12-01 run
guessed wrong until it profiled.

## Rules

### 1. Two stages: render once, measure many

Rendering needs MuJoCo and a GL context. Measuring needs neither. Split them and a
parameter sweep renders 12 frames instead of 576.

### 2. Cache frames by content

`FrameCache` keys a frame on scene, pose, camera, lens, resolution **and a hash of
the measurement code**. A cache built by different code is refused, not reused —
a stale frame is the most expensive kind of wrong.

```python
cache = FrameCache(ROOT / "reports/_cache/run.npz")
key = FrameCache.key("reference", {"square": "e4", "tip_mm": 60.0},
                     "wrist_landscape", lens, (640, 480))
cache.put(key, gray); cache.save()
```

Store **grayscale** for metrology (`COLOR_RGB2GRAY`). LSD asserts `CV_8UC1`.

### 3. Cache detection inside a frame

`detect_segments` is 14 ms and deterministic given the frame; the length filter is
what `lmin` does. Detect once at the lowest `lmin` and pass it:

```python
segs = G.detect_segments(gray, lmin=6.0)
G.measure_grid(gray, K, lmin=lmin, segs=segs)   # identical, 14 ms saved per cell
```

Verified identical at `lmin` 35/25/18/12 (segment counts 95/136/182/313 match).

### 4. Parallelise the measure stage

```python
from sim_harness import parallel_map
results = parallel_map(worker_fn, jobs, workers=worker_count(),
                       state={"cache_path": str(path), "K": K})
```

- Worker functions must be **module-level** (picklable).
- Per-process setup goes in `state` — `_init_worker` receives it once per process.
- **MuJoCo/EGL is not thread-safe.** One GL context per *process*, never shared.
  If a worker renders, it must build its own scene; do not inherit the parent's.
- Order is preserved, so results zip back onto the job list.

### 5. Never lose a run

```python
sink = JsonlSink(path, key=lambda d: f"{d['a']}|{d['b']}", restart=False)
if unit not in sink:      # already done in a previous, interrupted run
    sink.append(record)
```

Non-negotiables for any run over ~2 minutes:

- run with `python -u` (**unbuffered**), or the log stays empty until the end;
- write one JSONL line per unit as it completes;
- set `timeout` **longer than the work**, and make the work resumable rather than
  relying on finishing.

### 6. Prove equivalence before believing a speed-up

Parallelism, vectorisation and caching must produce **identical** numbers. Assert
it against the previous run rather than eyeballing a few rows:

```python
if new["ok"] != old["ok"] or new["err"] != old["err"]:
    mismatch += 1
```

The 2026-12-01 changes were accepted only after `576/576 identical` (ok flag and
error to 0.01 mm). Vectorising `_ang_res` changed floats by **7.6e-08** and no result
by more than 0.01 mm; that is the standard.

### 7. Profile before optimising

```python
with staged_profile("one measurement") as prof:
    with prof.stage("render"): ...
    with prof.stage("measure"): ...
prof.report()   # prints each stage's share
```

Guessing is how render (6.8 ms) gets optimised while the VP search (1456 ms) burns.

## Result achieved

Same 576-cell sweep, same output:

| | wall clock | equivalence |
|---|---|---|
| serial, 2026-12-01 morning | 1362.4 s (22m44s) | reference |
| harness, 8 workers + cache | **22.66 s** | **576/576 identical** |

60× faster. Stage 1 (12 frames) is 0.34 s; stage 2 (576 cells) is 17.77 s.

## Anti-patterns this document exists to prevent

1. **Threshold tuning as diagnosis.** A sweep that widened gates until frames
   returned produced `ok: True` estimates **183 mm** wrong. Always score against
   ground truth (in sim, the simulator *is* the truth), never against "did it
   return anything".
2. **Counting returned frames as coverage.** `min_points` 6/5/4 made **zero**
   difference — those frames never reached the homography. Coverage without
   accuracy is noise.
3. **A bounded loop that exits silently.** A closed-loop descent that hit its
   `for` bound without stopping recorded *nothing*, and a gate was briefly computed
   on half its denominators. Always record the exhaustion case.
4. **One camera constant changed at a time.** Camera, `K`, board and pose are
   coupled; half-porting a harness yields authoritative-looking numbers that are not.
5. **Trusting a report's number without its grid.** Stage 5's PASS was flattered by
   a lens that saw the whole board when the real one could not.

## Acceptance record

| run | before | after | equivalence |
|---|---|---|---|
| #39 knob sweep, 576 cells | 1362.4 s | **22.66 s** (60.1x) | 576/576 identical |
| #24 `stage5_recheck`, 317 rows + 6 closed-loop squares | 473 s | **102 s** (4.6x) | 317/317 identical, phase B 6/6 |

The second needed no new code: vectorising `estimate_vps` was 98.6% of both jobs, so
the descent recheck fell under its 2-minute acceptance on its own. Measure before
assuming a job needs a parallel rewrite - it may just need the inner loop fixed.
