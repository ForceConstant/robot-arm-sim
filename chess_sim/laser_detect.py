"""Find the two finger-laser spots in one RGB frame and their midpoint.

The physical test fingers (Brian, 2026-12-19) each carry a laser pointing
straight out; on the board the two spots straddle the real aim point, which is
their midpoint.  This module is pure image processing -- no simulator state, no
board pose, no oracle -- so the same detector can run on sim renders and live
wrist-camera frames.

Threshold follows the measured live laser detector in
``laser-aim-point-calibration``: saturated red, tolerant of a dim/streaky spot.
Lobes of one spot are merged when their component centroids are within
``MERGE_PX``; the cluster centroid is the plain mean of its mask pixels.
Warm brown board/piece pixels can also pass the colour threshold (especially
in sim renders), so when more than two clusters appear the two largest are
accepted only if they dominate the next cluster by ``DOMINANCE_MIN``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

MIN_AREA_PX = 6
MERGE_PX = 55.0
DOMINANCE_MIN = 4.0


@dataclass(frozen=True)
class LaserSpot:
    """One merged red spot (px centroids are in the detector's frame)."""

    centroid_px: tuple[float, float]
    area_px: int
    bbox_px: tuple[int, int, int, int]
    lobes: int


@dataclass(frozen=True)
class DualLaserDetection:
    """Result of a two-spot detection; ``midpoint_px`` only when two exist."""

    ok: bool
    reason: str
    spots: tuple[LaserSpot, ...]
    midpoint_px: tuple[float, float] | None
    clusters: int
    mask_px: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "spots": [
                {"centroid_px": list(s.centroid_px), "area_px": s.area_px,
                 "bbox_px": list(s.bbox_px), "lobes": s.lobes}
                for s in self.spots
            ],
            "midpoint_px": (list(self.midpoint_px)
                            if self.midpoint_px is not None else None),
            "clusters": self.clusters,
            "mask_px": self.mask_px,
        }


RED_HUE_DEG = 25.0


def laser_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of saturated red laser pixels in an RGB frame.

    The colour test is the measured live detector (``laser-aim-point-calibration``).
    A hue-band check (+/-25 deg around red) rejects warm brown/orange board and
    piece pixels that otherwise pass it: every mask pixel in the 2026-12-16 live
    sweep frames is inside 18 deg of red, while sim wood sits near 32 deg.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    base = (((r - g) > 45.0) & (g < 150.0)
            & ((b > g * 0.9) | ((r - g) > 60.0)))
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn
    safe = np.where(delta > 0.0, delta, 1.0)
    rc = (mx - r) / safe
    gc = (mx - g) / safe
    bc = (mx - b) / safe
    hue = np.where(mx == r, np.mod(bc - gc, 6.0),
                   np.where(mx == g, 2.0 + rc - bc, 4.0 + gc - rc)) * 60.0
    red_hue = (delta > 0.0) & ((hue <= RED_HUE_DEG)
                               | (hue >= 360.0 - RED_HUE_DEG))
    return base & red_hue


def _merge_groups(centroids: np.ndarray, merge_px: float) -> list[list[int]]:
    """Group component indices whose centroids are within ``merge_px``."""
    n = len(centroids)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.hypot(*(centroids[i] - centroids[j]))) <= merge_px:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _pick_two(spots: list[LaserSpot]) -> tuple[list[LaserSpot], str]:
    """Return the two spot clusters to use, or a rejection reason."""
    if len(spots) < 2:
        return [], f"expected 2 laser spots, found {len(spots)}"
    by_area = sorted(spots, key=lambda s: -s.area_px)
    top_two = by_area[:2]
    third = by_area[2] if len(by_area) > 2 else None
    if third is not None and third.area_px * DOMINANCE_MIN > by_area[1].area_px:
        return [], (f"expected 2 laser spots, found {len(spots)} "
                    f"(third cluster not dominated: {third.area_px} vs "
                    f"{by_area[1].area_px} px)")
    return sorted(top_two, key=lambda s: (s.centroid_px[0], s.centroid_px[1])), ""


def detect_dual_lasers(rgb: np.ndarray,
                       *,
                       min_area_px: int = MIN_AREA_PX,
                       merge_px: float = MERGE_PX) -> DualLaserDetection:
    """Detect the two red laser spots and return their midpoint.

    A frame with fewer than two clusters, or with more than two where the
    largest two do not clearly dominate the rest, is rejected with
    ``ok=False`` and no midpoint; it never invents a midpoint from an
    ambiguous frame.
    """
    mask = laser_mask(rgb)
    mask_px = int(mask.sum())
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    components = [i for i in range(1, n)
                  if int(stats[i, cv2.CC_STAT_AREA]) >= min_area_px]
    if not components:
        return DualLaserDetection(False, "no red laser pixels", (), None, 0,
                                  mask_px)

    groups = _merge_groups(centroids[components], merge_px)
    spots: list[LaserSpot] = []
    for group in groups:
        label_ids = [components[i] for i in group]
        selected = np.isin(labels, label_ids)
        ys, xs = np.nonzero(selected)
        if xs.size == 0:
            continue
        spots.append(LaserSpot(
            centroid_px=(float(xs.mean()), float(ys.mean())),
            area_px=int(xs.size),
            bbox_px=(int(xs.min()), int(ys.min()),
                     int(xs.max() - xs.min() + 1),
                     int(ys.max() - ys.min() + 1)),
            lobes=len(label_ids),
        ))
    spots.sort(key=lambda s: (s.centroid_px[0], s.centroid_px[1]))
    chosen, reason = _pick_two(spots)
    if not chosen:
        return DualLaserDetection(False, reason, tuple(spots), None,
                                  len(spots), mask_px)
    a, b = chosen[0].centroid_px, chosen[1].centroid_px
    midpoint = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    return DualLaserDetection(True, "ok", tuple(chosen), midpoint,
                              len(spots), mask_px)
