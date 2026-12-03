"""Close-range square localisation from the printed board's grid.

Why this exists
---------------
At grasp height the fiducial markers disappear: the piece stands on its own
square and covers the marker printed in it, and the neighbouring squares are
solid dark cells with no marker at all.  Measured on this rig the wrist camera
decoded 6-7 markers at 207 mm, 6 at 188 mm, 3 at 168 mm, 1 at 40 mm of tool
height and 0 at the 23 mm grasp waist, so the dashboard's aim readout there is
computed against a *carried* plane and cannot confirm a correction.

What survives at 23 mm is the grid.  Every light square carries a 20 mm ArUco
inside a 28 mm cell, so each light cell is ringed by a 4 mm bright margin:
thin, straight, high-contrast strips that repeat every 28 mm across the whole
board.  This module finds those strips and turns them into a square.

Method (local, not a whole-board fit)
------------------------------------
1. Hough segments propose strip edges.
2. Each segment is turned into a 1-D perpendicular profile sampled at ~36
   stations.  A line filter - bright of width w, flanked by dark of width w -
   is evaluated over the profile for w in 10..31 px; the peak is the strip
   centre (subpixel by a parabola on the response), the median over stations
   is the segment's answer.  The filter is polarity selective on purpose: the
   ArUco marker's black border sits 13-24 px from the margin and a step-pair
   estimator answered both, producing two "strips" per boundary.
3. Segments are grouped by *collinearity in point space*, not by (theta, rho):
   the grid's lines converge under perspective, so one family's angle drifts
   by several degrees across a 640 px frame and a global angle splits a single
   strip into clusters that disagree by more than a strip width.
4. Detections of the same strip are merged (6 deg, 40 px), because one strip
   answered two ways lands 13-24 px apart while no two strips are closer than
   24 mm.
5. The square under the aim is the one bracketed by the innermost strip pair
   on each side whose gap is 4.5-9 margin widths; its four corners are the
   line intersections and its centre is the intersection of the diagonals.

Geometry note (why the centre is unbiased)
------------------------------------------
A light cell (28 mm) has margins centred 12 mm either side of its centre; a
dark cell is bracketed by its neighbours' margins, 16 mm either side.  Both
pairs are concentric with the cell, so the midpoint of the bracketing pair is
the cell centre whichever colour the cell is, even though the quad spanned by
the margins is 24 mm or 32 mm across rather than 28 mm.  The *scale* therefore
cannot come from the bracket gap (24 or 32 mm depending on parity); it comes
from the 4 mm margin width measured in the same profiles.

All lengths are image pixels; callers convert with ``mm_per_px``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

#: Printed margin width, mm: (28 mm cell - 20 mm marker) / 2.
MARGIN_MM = 4.0
#: Printed cell pitch, mm.
CELL_MM = 28.0


@dataclass(frozen=True)
class BandLine:
    """One thin bright strip (a light cell's margin), as a line in the image."""

    theta: float
    rho: float
    width_px: float
    contrast: float
    support_px: float
    samples: int
    spread_px: float

    @property
    def normal(self) -> np.ndarray:
        return np.array([np.cos(self.theta), np.sin(self.theta)])

    def signed_distance(self, uv) -> float:
        return float(np.dot(np.asarray(uv, float), self.normal) - self.rho)


@dataclass
class SquareFix:
    """A square located from its own grid lines."""

    centre_px: np.ndarray
    corners_px: np.ndarray            # (4, 2), in the order the lines cross
    mm_per_px: float
    width_px: float                   # mean margin width used for the scale
    contrast: float
    bracket_px: np.ndarray            # (2,) gaps to the chosen lines, per family
    lines: tuple = field(default=())
    confidence: float = 0.0

    def offset_mm(self, uv) -> np.ndarray:
        """Vector from this square's centre to ``uv``, in board millimetres."""
        return (np.asarray(uv, float) - self.centre_px) * self.mm_per_px

    def distance_mm(self, uv) -> float:
        return float(np.linalg.norm(self.offset_mm(uv)))


# --------------------------------------------------------------- 1-D profile
def _band_from_profile(profile: np.ndarray, ts: np.ndarray, step: float):
    """Line filter: a bright strip of width w flanked by dark of width w.

    Measured morphology at grasp height: the light cell's 4 mm margin is a
    23 px bright strip, and the ArUco marker's black border next to it is a
    12-16 px dark strip.  A step-pair midpoint answers both, 17 px apart, so
    every boundary produced two "strips" (measured 13-24 px apart) and the
    bracket then spanned the wrong pair.  This response is polarity- and
    width-selective: it peaks only on bright-in-dark, and the marker border
    scores negative.
    """
    n = len(profile)
    cumulative = np.concatenate([[0.0], np.cumsum(profile, dtype=float)])

    def mean(a: int, b: int):
        a, b = max(0, a), min(n - 1, b)
        if b < a:
            return None
        return (cumulative[b + 1] - cumulative[a]) / (b - a + 1)

    best = None
    for width_px in (10.0, 13.0, 16.0, 19.0, 22.0, 25.0, 28.0, 31.0):
        k = max(2, int(round(0.5 * width_px / step)))
        for i in range(3 * k, n - 3 * k):
            inner = mean(i - k, i + k)
            left = mean(i - 3 * k, i - k - 1)
            right = mean(i + k + 1, i + 3 * k)
            if inner is None or left is None or right is None:
                continue
            response = inner - 0.5 * (left + right)
            if best is None or response > best[0]:
                best = (response, i, k, width_px)
    if best is None:
        return None
    response, i, k, width_px = best
    if response < 40.0 or abs(ts[i]) > 22.0:
        return None
    # parabolic subpixel on the response around the chosen index
    deltas = []
    for j in (i - 1, i + 1):
        inner = mean(j - k, j + k)
        left = mean(j - 3 * k, j - k - 1)
        right = mean(j + k + 1, j + 3 * k)
        deltas.append(inner - 0.5 * (left + right))
    y0, y2 = deltas
    denom = (y0 - 2 * response + y2)
    offset = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
    offset = float(np.clip(offset, -0.5, 0.5))
    # Equivalent width: the strip's integrated brightness above the local
    # dark baseline, divided by its peak height.  Area is conserved under
    # blur, so this is stable where a threshold crossing or a gradient-peak
    # distance drifts with focus and contrast; those read 5-10 % short.
    centre_ts = ts[i] + offset * step
    lo_i, hi_i = max(0, i - 4 * k), min(n - 1, i + 4 * k)
    baseline = float(np.percentile(profile[lo_i:hi_i + 1], 10))
    peak = float(np.max(profile[max(0, i - k):i + k + 1]))
    if peak - baseline < 20.0:
        return None
    area = float(np.sum(np.clip(profile[lo_i:hi_i + 1] - baseline, 0.0, None))) * step
    width = area / (peak - baseline)
    if not 4.0 <= width <= 44.0:
        return None
    return centre_ts, width, float(response)


def _segment_profile(image: np.ndarray, p0, p1, *, half: float = 26.0,
                     step: float = 0.5, stations: int = 36):
    """Strip centre, width, contrast and spread for one Hough segment.

    Returns (offset_along_normal_px, width_px, contrast, spread_px, n) or None.
    """
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    span = p1 - p0
    length = float(np.linalg.norm(span))
    if length < 30.0:
        return None
    direction = span / length
    normal = np.array([-direction[1], direction[0]])
    ts = np.arange(-half, half + 1e-9, step)
    ss = np.linspace(0.12 * length, 0.88 * length, stations)
    grid = (p0[None, None, :] + ss[None, :, None] * direction[None, None, :]
            + ts[:, None, None] * normal[None, None, :]).astype(np.float32)
    h, w = image.shape[:2]
    xs, ys = grid[..., 0], grid[..., 1]
    ok = (xs > 1) & (xs < w - 2) & (ys > 1) & (ys < h - 2)
    profile = cv2.remap(image, xs.reshape(-1, 1).astype(np.float32),
                        ys.reshape(-1, 1).astype(np.float32),
                        cv2.INTER_LINEAR).reshape(len(ts), stations)
    valid = ok.reshape(len(ts), stations)
    found = []
    for j in range(stations):
        if valid[:, j].mean() < 0.9:
            continue
        hit = _band_from_profile(profile[:, j], ts, step)
        if hit is not None:
            found.append(hit)
    if len(found) < max(5, stations // 4):
        return None
    arr = np.asarray(found, float)
    centre = float(np.median(arr[:, 0]))
    spread = float(np.median(np.abs(arr[:, 0] - centre)))
    # keep only stations that agree with the median: a strip crossed by a
    # shadow or the jaws leaves a minority of stations on a different edge.
    keep = np.abs(arr[:, 0] - centre) < 6.0
    if keep.sum() < max(5, stations // 6):
        return None
    arr = arr[keep]
    centre = float(np.median(arr[:, 0]))
    spread = float(np.median(np.abs(arr[:, 0] - centre)))
    return centre, float(np.median(arr[:, 1])), float(np.median(arr[:, 2])), \
        spread, len(found)


# ------------------------------------------------------------------- grouping
def _perp(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]])


def _tls_line(points: np.ndarray):
    centre = points.mean(axis=0)
    _, s, vt = np.linalg.svd(points - centre, full_matrices=False)
    if s[0] <= 0:
        return None
    direction = vt[0]
    theta = float(np.arctan2(-direction[0], direction[1])) % np.pi
    rho = float(np.cos(theta) * centre[0] + np.sin(theta) * centre[1])
    return theta, rho, centre


def _group_collinear(points, directions, lengths, widths, contrasts,
                     tol: float = 6.0, ang_tol: float = np.radians(9.0)):
    """Greedy collinearity grouping in point space (angles drift under persp).

    Two segments belong to one strip when the perpendicular distance of one's
    band-centre from the other's line is under ``tol``; comparing (theta, rho)
    instead fails because a 2 deg angle difference at 300 px of lever is 10 px
    of rho, which split one strip into several clusters on real frames.
    """
    order = np.argsort(-np.asarray(lengths))
    used = np.zeros(len(points), bool)
    groups = []
    for i in order:
        if used[i]:
            continue
        ni = _perp(directions[i])
        members = [i]
        used[i] = True
        for j in order:
            if used[j]:
                continue
            if abs(float(np.dot(directions[i], directions[j]))) < np.cos(ang_tol):
                continue
            if abs(float(ni @ (points[j] - points[i]))) <= tol:
                members.append(j)
                used[j] = True
        if len(members) < 1:
            continue
        pts = np.asarray([points[k] for k in members])
        fit = _tls_line(pts) if len(members) >= 3 else None
        if fit is None:
            direction = np.mean([directions[k] for k in members], axis=0)
            direction = direction / max(np.linalg.norm(direction), 1e-9)
            theta = float(np.arctan2(-direction[0], direction[1])) % np.pi
            centre = pts.mean(axis=0)
            rho = float(np.cos(theta) * centre[0] + np.sin(theta) * centre[1])
        else:
            theta, rho, centre = fit
        normal = np.array([np.cos(theta), np.sin(theta)])
        resid = np.abs(pts @ normal - rho)
        groups.append(BandLine(
            theta=theta, rho=rho,
            width_px=float(np.median([widths[k] for k in members])),
            contrast=float(np.median([contrasts[k] for k in members])),
            support_px=float(sum(lengths[k] for k in members)),
            samples=len(members),
            spread_px=float(np.median(resid))))
    return groups


def _angdiff(a: float, b: float) -> float:
    d = abs(a - b) % np.pi
    return float(min(d, np.pi - d))


def _dedup(lines: list[BandLine]) -> list[BandLine]:
    """Merge detections of the same strip.

    The tolerance is deliberately wide (40 px, 6 deg): one strip answered two
    ways - the margin's own edges and the marker border beside it - lands
    13-24 px apart on real frames, and strips are never closer than 24 mm
    (~105 px at 57 mm), so nothing genuine is at risk.  Leaving the duplicates
    in is what made the bracket span a strip and its twin.
    """
    groups: list[list[BandLine]] = []
    for line in sorted(lines, key=lambda ln: -ln.support_px):
        for group in groups:
            ref = group[0]
            if (_angdiff(line.theta, ref.theta) < np.radians(6.0)
                    and abs(line.rho - ref.rho) < 40.0):
                group.append(line)
                break
        else:
            groups.append([line])
    merged: list[BandLine] = []
    for group in groups:
        weight = sum(ln.support_px for ln in group)
        if weight <= 0:
            continue
        merged.append(BandLine(
            theta=float(sum(ln.theta * ln.support_px for ln in group) / weight),
            rho=float(sum(ln.rho * ln.support_px for ln in group) / weight),
            width_px=float(np.median([ln.width_px for ln in group])),
            contrast=float(np.median([ln.contrast for ln in group])),
            support_px=float(weight),
            samples=sum(ln.samples for ln in group),
            spread_px=float(np.median([ln.spread_px for ln in group]))))
    return merged


def detect_bands(gray: np.ndarray, *, min_len: int = 45,
                 max_lines: int = 40) -> list[BandLine]:
    """Detect the light cells' bright margins as lines."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 40, 120, apertureSize=3)
    raw = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=28,
                          minLineLength=min_len, maxLineGap=5)
    if raw is None:
        return []
    segments = np.asarray(raw, float).reshape(-1, 4)
    image = gray.astype(np.float32)
    points, directions, lengths, widths, contrasts = [], [], [], [], []
    for seg in segments:
        p0, p1 = seg[:2], seg[2:4]
        hit = _segment_profile(image, p0, p1)
        if hit is None:
            continue
        offset, width, contrast, spread, _n = hit
        span = p1 - p0
        length = float(np.linalg.norm(span))
        direction = span / length
        normal = np.array([-direction[1], direction[0]])
        if spread > 3.0 or width < 5.0 or contrast < 40.0:
            continue
        points.append(0.5 * (p0 + p1) + offset * normal)
        directions.append(direction)
        lengths.append(length)
        widths.append(width)
        contrasts.append(contrast)
    if len(points) < 2:
        return []
    lines = _group_collinear(points, directions, lengths, widths, contrasts)
    lines = _dedup(lines)
    lines.sort(key=lambda ln: -ln.support_px)
    return lines[:max_lines]


# ------------------------------------------------------------------- lattice
def _two_families(lines: list[BandLine], min_sep: float = np.radians(25.0)):
    """Split strip lines into two angle families (not necessarily orthogonal)."""
    if len(lines) < 2:
        return [], []
    order = list(np.argsort([-ln.support_px for ln in lines]))
    a0 = lines[order[0]].theta
    idx_a = [i for i in order
             if _angdiff(lines[i].theta, a0) < np.radians(25.0)]
    idx_b = [i for i in order if i not in idx_a]
    if not idx_b:
        return [lines[i] for i in idx_a], []
    a1 = lines[idx_b[0]].theta
    if _angdiff(a0, a1) < min_sep:
        return [lines[i] for i in idx_a], []
    idx_b = [i for i in idx_b if _angdiff(lines[i].theta, a1) < np.radians(25.0)]
    return [lines[i] for i in idx_a], [lines[i] for i in idx_b]


def _intersect(ln_a: BandLine, ln_b: BandLine) -> np.ndarray:
    na, nb = ln_a.normal, ln_b.normal
    matrix = np.array([[na[0], na[1]], [nb[0], nb[1]]])
    return np.linalg.solve(matrix, np.array([ln_a.rho, ln_b.rho]))


def _bracket(lines: list[BandLine], uv, width_px: float, tries: int = 3):
    """Pick the pair of lines in one family that brackets ``uv`` as a cell.

    Nearest-on-each-side is the obvious rule and it fails when a strip is
    split by a duplicate: the pair then spans 1.7 cells and the centre lands
    on a cell boundary (measured: exactly half a cell out).  Candidates are
    ranked by distance and accepted only when the gap is a plausible cell
    bracket for the local margin width - 24 or 32 mm, i.e. 4.5-9 margin widths.
    """
    if len(lines) < 2 or width_px <= 0:
        return None
    d = np.array([ln.signed_distance(uv) for ln in lines])
    order = np.argsort(d)
    neg = [i for i in order if d[i] < 0][:tries]
    pos = [i for i in order if d[i] > 0][:tries]
    if not neg or not pos:
        return None
    best = None
    for i in neg:
        for j in pos:
            gap = d[j] - d[i]
            ratio = gap / width_px
            if not 4.5 <= ratio <= 9.0:
                continue
            # A cell is bracketed by margins 24 mm or 32 mm apart (6 or 8
            # margin widths) depending on the cell's colour, never 28 mm:
            # scoring distance to 28 biased the choice toward pairs that
            # spanned a strip and a duplicate.
            # Innermost bracket wins: a pair spanning two cells or a strip
            # and its duplicate is wider, and both are already excluded by
            # the 4.5-9 width gate.  Scoring "closest to 28 mm" instead
            # flipped to a different, wider pair whenever the width estimate
            # moved a pixel, which is how one height went from 1.4 mm to 9 mm.
            if best is None or gap < best[0]:
                best = (gap, i, j, gap)
    if best is None:
        return None
    _, i, j, gap = best
    return lines[i], lines[j], float(gap)


def locate_square(gray: np.ndarray, target_uv,
                  lines: list[BandLine] | None = None) -> SquareFix | None:
    """Locate the square whose bracketing grid lines surround ``target_uv``.

    ``target_uv`` is any pixel inside the square (the aim point is the natural
    choice).  Returns None when the lattice is not closed around it.
    """
    uv = np.asarray(target_uv, float)
    if lines is None:
        lines = detect_bands(gray)
    fam_a, fam_b = _two_families(lines)
    if not fam_a or not fam_b:
        return None
    width = float(np.median([ln.width_px for ln in fam_a + fam_b]))
    bracket_a = _bracket(fam_a, uv, width)
    bracket_b = _bracket(fam_b, uv, width)
    if bracket_a is None or bracket_b is None:
        return None
    a0, a1, gap_a = bracket_a
    b0, b1, gap_b = bracket_b
    # Both brackets describe cells; 24 mm and 32 mm may mix across families
    # but not by more than that ratio.
    if max(gap_a, gap_b) > 1.45 * min(gap_a, gap_b):
        return None

    corners = np.array([_intersect(a0, b0), _intersect(a0, b1),
                        _intersect(a1, b1), _intersect(a1, b0)])
    if not np.all(np.isfinite(corners)):
        return None
    if not _is_convex(corners):
        return None
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if sides.min() < 20.0 or sides.max() > 400.0:
        return None
    centre = _diagonal_centre(corners)

    width4 = float(np.mean([a0.width_px, a1.width_px, b0.width_px, b1.width_px]))
    # Scale: the width estimate only breaks the 24-or-32 mm parity tie, and the
    # bracket gap supplies the number.  At close range the 4 mm margin blurs
    # into its neighbours and the equivalent width reads ~25 % wide (24.5 px
    # for 18.4 px on the waist frames), which would put the scale 25 % out;
    # the gap between two straight lines does not inherit that bias.
    mm_per_px = MARGIN_MM / max(width4, 1e-6)
    contrast = float(np.mean([a0.contrast, a1.contrast,
                              b0.contrast, b1.contrast]))
    spread = float(np.mean([a0.spread_px, a1.spread_px,
                            b0.spread_px, b1.spread_px]))
    confidence = float(
        np.clip(1.0 - spread / 3.0, 0.0, 1.0) * 0.5
        + np.clip(min(a0.support_px, a1.support_px,
                      b0.support_px, b1.support_px) / 150.0, 0, 1) * 0.3
        + np.clip((contrast - 40.0) / 100.0, 0, 1) * 0.2)
    return SquareFix(centre_px=centre, corners_px=corners,
                     mm_per_px=mm_per_px, width_px=width4, contrast=contrast,
                     bracket_px=np.array([gap_a, gap_b]),
                     lines=(a0, a1, b0, b1), confidence=confidence)


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _is_convex(points: np.ndarray) -> bool:
    sign = 0
    n = len(points)
    for i in range(n):
        cross = _cross2(points[(i + 1) % n] - points[i],
                        points[(i + 2) % n] - points[(i + 1) % n])
        if abs(cross) < 1e-6:
            continue
        s = 1 if cross > 0 else -1
        if sign == 0:
            sign = s
        elif s != sign:
            return False
    return True


def _diagonal_centre(corners: np.ndarray) -> np.ndarray:
    """Intersection of a quadrilateral's diagonals (the projective centre)."""
    p = corners
    l1 = np.cross(np.append(p[0], 1.0), np.append(p[2], 1.0))
    l2 = np.cross(np.append(p[1], 1.0), np.append(p[3], 1.0))
    x = np.cross(l1, l2)
    if abs(x[2]) < 1e-9:
        return p.mean(axis=0)
    return (x[:2] / x[2]).astype(float)


def aim_offset_mm(gray: np.ndarray, aim_uv, tip_uv=None,
                  lines: list[BandLine] | None = None) -> dict:
    """Square centre vs aim point, in millimetres, at any marker-free height."""
    fix = locate_square(gray, aim_uv, lines)
    if fix is None:
        return {"ok": False, "reason": "no closed lattice around the aim point"}
    out = {
        "ok": True,
        "centre_px": [round(float(v), 2) for v in fix.centre_px],
        "aim_px": [round(float(v), 2) for v in np.asarray(aim_uv, float)],
        "offset_mm": [round(float(v), 2) for v in fix.offset_mm(aim_uv)],
        "distance_mm": round(fix.distance_mm(aim_uv), 2),
        "mm_per_px": round(fix.mm_per_px, 5),
        "margin_width_px": round(fix.width_px, 2),
        "bracket_px": [round(float(v), 1) for v in fix.bracket_px],
        "confidence": round(fix.confidence, 3),
        "contrast": round(fix.contrast, 1),
    }
    if tip_uv is not None:
        out["tip_px"] = [round(float(v), 2) for v in np.asarray(tip_uv, float)]
        out["tip_from_centre_mm"] = [
            round(float(v), 2) for v in fix.offset_mm(tip_uv)]
    return out
