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
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

MIN_AREA_PX = 6
MERGE_PX = 55.0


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


def laser_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of saturated red laser pixels in an RGB frame."""
    rgb = np.asarray(rgb, dtype=np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (((r - g) > 45.0) & (g < 150.0)
            & ((b > g * 0.9) | ((r - g) > 60.0)))


def _cluster_components(centroids: np.ndarray) -> list[list[int]]:
    """Union-find components whose centroid distance is <= MERGE_PX."""
    n = len(centroids)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.hypot(*(centroids[i] - centroids[j]))) <= MERGE_PX:
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def detect_dual_lasers(rgb: np.ndarray,
                       *,
                       min_area_px: int = MIN_AREA_PX,
                       merge_px: float = MERGE_PX) -> DualLaserDetection:
    """Detect exactly two red laser spots and return their midpoint.

    A frame with fewer or more than two clusters is rejected with ``ok=False``
    and a reason; it never invents a midpoint from an ambiguous frame.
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

    # Re-cluster with the caller's merge radius when it differs from the
    # pairwise union-find threshold used for the fast common case.
    if merge_px == MERGE_PX:
        groups = _cluster_components(centroids[components])
    else:
        comp_cent = centroids[components]
        n_c = len(components)
        parent = list(range(n_c))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(n_c):
            for j in range(i + 1, n_c):
                if float(np.hypot(*(comp_cent[i] - comp_cent[j]))) <= merge_px:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri
        grouped: dict[int, list[int]] = {}
        for i in range(n_c):
            grouped.setdefault(find(i), []).append(i)
        groups = [[components[i] for i in g] for g in grouped.values()]

    spots: list[LaserSpot] = []
    for group in groups:
        label_group = [components[i] for i in group] if merge_px == MERGE_PX else group
        selected = np.isin(labels, label_group)
        ys, xs = np.nonzero(selected)
        if xs.size == 0:
            continue
        xs_min, xs_max = int(xs.min()), int(xs.max())
        ys_min, ys_max = int(ys.min()), int(ys.max())
        spots.append(LaserSpot(
            centroid_px=(float(xs.mean()), float(ys.mean())),
            area_px=int(xs.size),
            bbox_px=(xs_min, ys_min, xs_max - xs_min + 1, ys_max - ys_min + 1),
            lobes=len(label_group),
        ))
    spots.sort(key=lambda s: (s.centroid_px[0], s.centroid_px[1]))
    n_spots = len(spots)
    if n_spots != 2:
        return DualLaserDetection(
            False, f"expected 2 laser spots, found {n_spots}",
            tuple(spots), None, n_spots, mask_px)
    a, b = spots[0].centroid_px, spots[1].centroid_px
    midpoint = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    return DualLaserDetection(True, "ok", tuple(spots), midpoint, 2, mask_px)
