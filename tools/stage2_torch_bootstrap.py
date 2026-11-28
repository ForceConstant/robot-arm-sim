"""Stage 2: activate the BC-250's cached cp311 CPU torch stack in-process.

The simulator venv (`.venv`, Python 3.11) has MuJoCo/cv2 but no torch; the
Phase 11b training env has torch but is Python 3.12 and has no MuJoCo.  Both
this task's simulation and the pinned ACT graph must run in one process on the
BC-250, so this module adds the already-present uv cache distributions that
match the simulator interpreter (cp311) and import order.  Nothing is installed,
downloaded, or changed on the host; the pinned graph source hash is still
verified by ``act_runtime.load_act``.

Cache identities (recorded in the receipt):
  torch 2.15.0+cpu  (cp311)   BWM-HQ4KB2yyzQ3G
  torchvision 0.29.2+cpu     UqmpNdpincOhrtqA
  sympy 1.14.0               40raeOO5A44OnOV-
  mpmath                     XTfpZZC0yzUSZ77v
  einops                     lMSVJ9CvqzCBjrAz
"""
from __future__ import annotations

import site
from pathlib import Path

CACHE = Path("/home/brian/.cache/uv/archive-v0")
DISTS = ("BWM-HQ4KB2yyzQ3G", "UqmpNdpincOhrtqA", "40raeOO5A44OnOV-",
         "XTfpZZC0yzUSZ77v", "lMSVJ9CvqzCBjrAz")


def activate() -> dict:
    """Add cached cp311 torch stack to sys.path. Returns versions for the receipt."""
    for name in DISTS:
        path = CACHE / name
        if not any((path / name).exists() for name in ("torch", "torchvision", "sympy", "mpmath", "einops")):
            raise RuntimeError(f"missing cached distribution {path}")
        site.addsitedir(str(path))
    import torch
    import torchvision
    return dict(torch=torch.__version__, torchvision=torchvision.__version__,
                cache_root=str(CACHE), distributions=list(DISTS))
