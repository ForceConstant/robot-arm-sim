#!/usr/bin/env python3
"""Reusable harness for simulation measurement runs.

Everything here exists because a 576-cell sweep took 22m44s at 102% of one core
with buffered output and an end-only JSON, and would have been lost entirely if
its own timeout had fired.  The rules it encodes:

1. **Two stages.** Rendering and measuring are separate.  Rendering needs MuJoCo
   and a GL context; measuring needs neither.  Splitting them means a parameter
   sweep renders once and measures many times, and a measurement job can be re-run
   without touching the simulator.
2. **Cache by content, not by wish.** ``FrameCache`` keys a frame on everything
   that can change it (scene, pose, camera, lens, resolution) and refuses to serve
   a cache built with different code.
3. **Never lose a run.** ``JsonlSink`` appends one record per unit and skips units
   already present, so a 20-minute job survives interruption and resumes.
4. **Size the pool to physical cores.** The BC-250 reports 16 threads over 8 cores;
   FP-heavy work gains little from SMT and GL contexts get doubled for nothing.
5. **Profile before optimising.** ``staged_profile`` reports where the time goes,
   so the next person does not optimise render (6.8 ms) while the VP search burns
   1.5-7 s.

Measured on the BC-250 before this module existed: reach for it and the numbers
below should still hold, and if they do not, the profile will say why.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "reports" / "_cache"


# --------------------------------------------------------------- worker sizing
def physical_cores() -> int:
    """Physical cores, not logical threads (SMT helps little for FP work here)."""
    try:
        # /sys reports one entry per physical core package context
        cores = set()
        for cpu in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_id"):
            pkg = cpu.parent / "physical_package_id"
            cores.add((pkg.read_text().strip() if pkg.exists() else "0",
                       cpu.read_text().strip()))
        return max(1, len(cores))
    except OSError:
        return max(1, (os.cpu_count() or 2) // 2)


def worker_count(requested: int | None = None) -> int:
    n = physical_cores()
    if requested is None:
        return n
    return max(1, min(int(requested), n))


# ------------------------------------------------------------------ profiling
@dataclass
class Stage:
    name: str
    seconds: float

    def __str__(self) -> str:
        return f"{self.name:24s} {self.seconds*1000:9.1f} ms"


class staged_profile:
    """Context manager that times named stages and prints a share breakdown.

        with staged_profile() as prof:
            with prof.stage("render"):
                ...
        prof.report()
    """

    def __init__(self, title: str = ""):
        self.title = title
        self.stages: list[Stage] = []
        self._t0 = time.perf_counter()

    def stage(self, name: str):
        prof = self

        class _S:
            def __enter__(self_inner):
                self_inner.t = time.perf_counter()

            def __exit__(self_inner, *exc):
                prof.stages.append(Stage(name, time.perf_counter() - self_inner.t))
                return False

        return _S()

    def report(self) -> list[Stage]:
        total = time.perf_counter() - self._t0
        print(f"\n--- profile: {self.title}  total {total*1000:.1f} ms")
        for st in self.stages:
            share = 100.0 * st.seconds / total if total > 0 else 0.0
            print(f"  {st}  {share:5.1f}%")
        return self.stages


# ---------------------------------------------------------------- frame cache
def _fmt_pose(v) -> str:
    """Pose values are usually numbers (mm) but a square name is a string."""
    try:
        return f"{round(float(v), 6)}"
    except (TypeError, ValueError):
        return str(v)


class FrameCache:
    """Grayscale frames keyed on everything that can change them.

    Stage 1 renders into it; stage 2 (any number of processes) reads it.  A cache
    built from a different ``code_tag`` is refused rather than silently reused,
    because a stale frame is the most expensive kind of wrong.
    """

    def __init__(self, path: Path | str = DEFAULT_CACHE / "frames.npz",
                 code_tag: str | None = None):
        self.path = Path(path)
        self.code_tag = code_tag or _code_tag()
        self._blob: dict[str, np.ndarray] | None = None

    @staticmethod
    def key(scene: str, pose: dict, camera: str, lens: float, size: Sequence[int]) -> str:
        pose_s = ",".join(f"{k}={_fmt_pose(v)}" for k, v in sorted(pose.items()))
        return f"{scene}|{pose_s}|{camera}|{lens:.6f}|{size[0]}x{size[1]}|{_code_tag()}"

    def put(self, key: str, gray: np.ndarray) -> None:
        blob = self._load()
        blob[key] = np.ascontiguousarray(gray, dtype=np.uint8)

    def get(self, key: str) -> np.ndarray | None:
        return self._load().get(key)

    def save(self) -> Path:
        blob = self._load()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, **blob)
        meta = self.path.with_suffix(".json")
        meta.write_text(json.dumps({"code_tag": self.code_tag, "frames": len(blob)}, indent=1) + "\n")
        return self.path

    def _load(self) -> dict[str, np.ndarray]:
        if self._blob is None:
            if self.path.exists():
                meta = self.path.with_suffix(".json")
                if meta.exists():
                    found = json.loads(meta.read_text()).get("code_tag")
                    if found and found != self.code_tag:
                        raise RuntimeError(
                            f"frame cache {self.path} was built from code {found}, "
                            f"this is {self.code_tag}: re-render rather than reuse.")
                with np.load(self.path) as z:
                    self._blob = {k: z[k] for k in z.files}
            else:
                self._blob = {}
        return self._blob


def _code_tag() -> str:
    """Short tag of the measurement code, so a stale cache cannot be served."""
    import hashlib
    h = hashlib.sha256()
    for rel in ("tools/stage4_grid_metrology_common.py", "tools/stage5_metrology.py"):
        p = ROOT / rel
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


# ----------------------------------------------------------------- jsonl sink
class JsonlSink:
    """Append-only results, resumable by key.

    A run that is interrupted keeps every finished unit, and re-running skips what
    is already on disk unless ``restart`` is set.
    """

    def __init__(self, path: Path | str, key: Callable[[dict], str],
                 restart: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if restart and self.path.exists():
            self.path.unlink()
        self._key = key
        self.done: set[str] = set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    self.done.add(key(json.loads(line)))
                except Exception:
                    continue

    def __contains__(self, unit: dict) -> bool:
        return self._key(unit) in self.done

    def append(self, record: dict) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        self.done.add(self._key(record))

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]


# --------------------------------------------------------------------- pool
_WORKER_STATE: dict = {}


def _init_worker(state: dict) -> None:
    """Per-process setup.  MuJoCo/EGL is not thread-safe: contexts are per process."""
    _WORKER_STATE.update(state)
    os.environ.setdefault("MUJOCO_GL", "egl")


def parallel_map(fn: Callable, items: Iterable, *, workers: int | None = None,
                 state: dict | None = None, chunk: int = 1) -> list:
    """Run ``fn`` over ``items`` in worker processes, preserving order.

    Falls back to a serial loop when one worker is asked for, so a caller can
    always force the reference path for an equivalence check.
    """
    items = list(items)
    n = worker_count(workers)
    if n <= 1 or len(items) <= 1:
        if state:
            _init_worker(state)
        return [fn(x) for x in items]
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n, initializer=_init_worker,
                  initargs=(state or {},)) as pool:
        return pool.map(fn, items, chunksize=chunk)
