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


# ===================================================================== round 2
# Four-edge target-square measurement, for a piece standing on the square.
#
# Round 1 bracketed the aim with whatever strip pair survived; with a pawn on
# the square two sides are cut in the middle and the bracket flipped between
# frames (~100 px jumps, 1/10 locks).  Round 2 inverts the problem: the target
# square's cell is known (the aim is over it), so each of the four edges is
# predicted, searched for in its own perpendicular profile, fitted from
# whatever stations survive the piece and the jaws, and extrapolated as a full
# line.  The four lines are then intersected.  Because each edge is an
# independent measurement anchored to the predicted cell, an edge that loses
# its middle still answers, and a wrong strip 15-20 px away cannot take the
# whole bracket with it.
#
# The square's scale is read from its own 28 mm printed pitch: on the real
# board the refiner locks the bright margin's cell-side edge, so the measured
# quad is the cell quad and ``28 / mean(side)`` is the local mm/px.  That was
# checked against the marker scale on the 30.3 mm fixture (0.173 vs 0.174) and
# it does not depend on the blurry 4 mm width the way round 1's scale did.

#: Printed cell pitch, mm - the scale reference for the four-edge path.
PITCH_MM = CELL_MM


@dataclass(frozen=True)
class EdgeSegment:
    """One measured edge of the target square, as a full extrapolated line."""

    theta: float
    rho: float
    samples: int                 # stations that found the margin
    support_px: float            # summed station spacing that found it
    residual_px: float           # median perpendicular scatter of those stations
    width_px: float              # median bright-band width at the stations
    contrast: float              # median line-filter response
    span_px: tuple               # ((x0, y0), (x1, y1)) surviving extent

    @property
    def normal(self) -> np.ndarray:
        return np.array([np.cos(self.theta), np.sin(self.theta)])

    def signed_distance(self, uv) -> float:
        return float(np.dot(np.asarray(uv, float), self.normal) - self.rho)


@dataclass
class EdgeFix:
    """The target square measured from its four marked edges."""

    centre_px: np.ndarray
    corners_px: np.ndarray            # (4, 2), ring order
    edges: tuple                      # 4 x EdgeSegment
    side_px: np.ndarray               # (4,) measured side lengths
    gap_px: np.ndarray                # (2,) opposite-edge gaps at the centre
    mm_per_px: float                  # 28 mm pitch / measured side
    mm_per_px_prior: float            # geometry prediction, cross-check only
    support: np.ndarray               # (4,) stations per edge
    residual_px: np.ndarray           # (4,) median scatter per edge
    confidence: float

    def offset_mm(self, uv) -> np.ndarray:
        return (np.asarray(uv, float) - self.centre_px) * self.mm_per_px

    def distance_mm(self, uv) -> float:
        return float(np.linalg.norm(self.offset_mm(uv)))

    def as_dict(self, aim_uv=None) -> dict:
        out = {
            "ok": True,
            "centre_px": [round(float(v), 2) for v in self.centre_px],
            "corners_px": [[round(float(v), 2) for v in c] for c in self.corners_px],
            "edges": [{"theta_deg": round(float(np.degrees(e.theta)), 1),
                       "rho": round(float(e.rho), 2),
                       "samples": int(e.samples),
                       "residual_px": round(float(e.residual_px), 2),
                       "width_px": round(float(e.width_px), 1),
                       "contrast": round(float(e.contrast), 1),
                       "span_px": [[round(float(x), 1), round(float(y), 1)]
                                   for x, y in e.span_px]}
                      for e in self.edges],
            "side_px": [round(float(v), 1) for v in self.side_px],
            "gap_px": [round(float(v), 1) for v in self.gap_px],
            "mm_per_px": round(float(self.mm_per_px), 5),
            "mm_per_px_prior": round(float(self.mm_per_px_prior), 5),
            "support": [int(v) for v in self.support],
            "residual_px": [round(float(v), 2) for v in self.residual_px],
            "confidence": round(float(self.confidence), 3),
        }
        if aim_uv is not None:
            out["aim_px"] = [round(float(v), 2) for v in np.asarray(aim_uv, float)]
            out["offset_mm"] = [round(float(v), 2) for v in self.offset_mm(aim_uv)]
            out["distance_mm"] = round(self.distance_mm(aim_uv), 2)
        return out


def _band_any(profile: np.ndarray, ts: np.ndarray, step: float):
    """Bright band anywhere in the profile, not only near its centre.

    ``_band_from_profile`` deliberately refuses anything more than 22 px from
    the profile centre because round 1 wanted a tight check on a Hough segment.
    A predicted edge can be 20-40 px from the true margin, so the search has to
    cover the whole window and let the caller work in (station, offset) space.
    """
    n = len(profile)
    cumulative = np.concatenate([[0.0], np.cumsum(profile, dtype=float)])

    def mean(a: int, b: int):
        a, b = max(0, a), min(n - 1, b)
        if b < a:
            return None
        return (cumulative[b + 1] - cumulative[a]) / (b - a + 1)

    # Score every station index by its best response over widths, then take
    # the surviving band CLOSEST to the profile centre rather than the
    # strongest.  The predicted edge is inside half a pitch of the true margin
    # by construction, so nearest is seed-stable; strongest is not - a twin
    # strip 15-20 px away can outscore by one grey level, and that is what made
    # a previous corners seed and a board-frame seed disagree by 8 px.
    per_index: dict[int, tuple] = {}
    for width_px in (8.0, 11.0, 14.0, 17.0, 20.0, 23.0, 26.0, 29.0, 32.0, 36.0):
        k = max(2, int(round(0.5 * width_px / step)))
        for i in range(3 * k, n - 3 * k):
            inner = mean(i - k, i + k)
            left = mean(i - 3 * k, i - k - 1)
            right = mean(i + k + 1, i + 3 * k)
            if inner is None or left is None or right is None:
                continue
            response = inner - 0.5 * (left + right)
            held = per_index.get(i)
            if held is None or response > held[0]:
                per_index[i] = (response, k)
    if not per_index:
        return None
    eligible = [(i, v[0], v[1]) for i, v in per_index.items() if v[0] >= 35.0]
    if not eligible:
        return None
    # Balance strength against distance: a twin strip is strong but 15-20 px
    # out, noise is close but weak.  The 2.5 grey-level-per-pixel penalty makes
    # the true margin win at ~20 px (170 - 50) while rejecting a weak band at
    # 3 px (50 - 7) and the twin (170 - 45... equal) - measured stable across
    # the burst, whereas min-distance alone drifted onto noise.
    i, response, k = max(eligible, key=lambda t: t[1] - 2.5 * abs(float(ts[t[0]])))

    def resp(j):
        inner = mean(j - k, j + k)
        left = mean(j - 3 * k, j - k - 1)
        right = mean(j + k + 1, j + 3 * k)
        if inner is None or left is None or right is None:
            return None
        return inner - 0.5 * (left + right)

    y0, y2 = resp(i - 1), resp(i + 1)
    if y0 is None or y2 is None:
        return None
    denom = y0 - 2.0 * response + y2
    offset = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
    offset = float(np.clip(offset, -0.5, 0.5))
    centre_ts = float(ts[i] + offset * step)
    lo, hi = max(0, i - 4 * k), min(n - 1, i + 4 * k)
    baseline = float(np.percentile(profile[lo:hi + 1], 10))
    peak = float(np.max(profile[max(0, i - k):i + k + 1]))
    if peak - baseline < 25.0:
        return None
    area = float(np.sum(np.clip(profile[lo:hi + 1] - baseline, 0.0, None))) * step
    width = area / max(peak - baseline, 1e-6)
    if not 4.0 <= width <= 50.0:
        return None
    return centre_ts, width, float(response)


def _edge_stations(gray: np.ndarray, p0, p1, *, normal=None, half: float = 34.0,
                   step: float = 1.0, stations: int = 41):
    """Band observations along one predicted edge.

    Returns ``(station_s, offset, width, response)`` rows, where ``offset`` is
    measured along ``normal`` (default: the edge's left normal).  Empty list
    when fewer than five stations see a band.
    """
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    span = p1 - p0
    length = float(np.linalg.norm(span))
    if length < 20.0:
        return []
    direction = span / length
    if normal is None:
        normal = np.array([-direction[1], direction[0]])
    normal = np.asarray(normal, float)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
    ss = np.linspace(-0.10 * length, 1.10 * length, stations)
    ts = np.arange(-half, half + 1e-9, step)
    h, w = gray.shape[:2]
    grid = (p0[None, None, :] + ss[None, :, None] * direction[None, None, :]
            + ts[:, None, None] * normal[None, None, :]).astype(np.float32)
    xs, ys = grid[..., 0], grid[..., 1]
    ok = (xs > 1) & (xs < w - 2) & (ys > 1) & (ys < h - 2)
    profile = cv2.remap(gray.astype(np.float32),
                        xs.reshape(-1, 1).astype(np.float32),
                        ys.reshape(-1, 1).astype(np.float32),
                        cv2.INTER_LINEAR).reshape(len(ts), stations)
    valid = ok.reshape(len(ts), stations)
    found = []
    for j in range(stations):
        if valid[:, j].mean() < 0.95:
            continue
        hit = _band_any(profile[:, j], ts, step)
        if hit is None:
            continue
        offset, width, contrast = hit
        if abs(offset) > 0.95 * half:
            continue
        found.append((float(ss[j]), float(offset), float(width), float(contrast)))
    return found


def _robust_line_offset(points) -> tuple:
    """Robust ``offset = a + b*s`` fit; returns (a, b, scatter) at s=0."""
    pts = np.asarray(points, float)
    design = np.c_[np.ones(len(pts)), pts[:, 0]]
    response = pts[:, 1]
    inliers = np.ones(len(pts), bool)
    for _ in range(5):
        if inliers.sum() < 5:
            break
        coef, *_ = np.linalg.lstsq(design[inliers], response[inliers], rcond=None)
        resid = response - design @ coef
        sigma = 1.4826 * float(np.median(np.abs(resid[inliers] - np.median(resid[inliers]))))
        new = np.abs(resid) < max(2.0 * sigma, 1.2)
        if new.sum() < 5:
            break
        inliers = new
    coef, *_ = np.linalg.lstsq(design[inliers], response[inliers], rcond=None)
    resid = response[inliers] - design[inliers] @ coef
    scatter = float(np.median(np.abs(resid - np.median(resid))))
    return float(coef[0]), float(coef[1]), scatter


def _edge_offsets(gray, quad):
    """Per-edge median offset, outward normal and surviving stats for a quad.

    The normal is always chosen pointing AWAY from the quad centre, so a
    positive offset means the bright margin sits outside the predicted edge on
    every side and "the prediction is too small" is the same sign all round.
    """
    centre = np.asarray(quad, float).mean(axis=0)
    out = []
    for i in range(4):
        p0 = np.asarray(quad[i], float)
        p1 = np.asarray(quad[(i + 1) % 4], float)
        span = p1 - p0
        length = float(np.linalg.norm(span))
        if length < 20.0:
            return None
        direction = span / length
        normal = np.array([-direction[1], direction[0]])
        if float(normal @ (0.5 * (p0 + p1) - centre)) < 0.0:
            normal = -normal
        pts = _edge_stations(gray, p0, p1, normal=normal)
        if len(pts) < 5:
            return None
        a, b, scatter = _robust_line_offset(pts)
        # offset at the edge midpoint (s = length/2), where the cell centre is
        midpoint_s = 0.5 * length
        med = a + b * midpoint_s
        arr = np.asarray(pts, float)
        out.append({"p0": p0, "p1": p1, "normal": normal, "offset": med,
                    "slope": b, "scatter": scatter, "samples": len(pts),
                    "width": float(np.median(arr[:, 2])),
                    "response": float(np.median(arr[:, 3])),
                    "span": (float(arr[:, 0].min()), float(arr[:, 0].max()))})
    return out


def _segments_from_offsets(offsets):
    """Turn per-edge offsets into full EdgeSegment lines (for drawing/records)."""
    edges = []
    for item in offsets:
        p0, p1 = item["p0"], item["p1"]
        span = p1 - p0
        length = float(np.linalg.norm(span))
        direction = span / length
        # The measured line is the predicted one shifted by ``offset`` along
        # the outward normal; the fitted slope tilts it about the midpoint.
        applied = item.get("applied_offset", item["offset"])
        mid = 0.5 * (p0 + p1) + applied * item["normal"]
        point = mid - 0.5 * length * direction + 0.0 * item["normal"]
        # Build two points along the measured line; the slope is in
        # offset-per-station, i.e. perpendicular drift per unit along the edge.
        a = point
        b = mid + 0.5 * length * direction + item["slope"] * length * item["normal"]
        fit = _tls_line(np.array([a, b]))
        theta, rho, _c = fit
        edges.append(EdgeSegment(
            theta=float(theta), rho=float(rho),
            samples=int(item["samples"]),
            support_px=float(item["span"][1] - item["span"][0]),
            residual_px=float(item["scatter"]),
            width_px=float(item["width"]),
            contrast=float(item["response"]),
            span_px=(tuple(float(v) for v in a), tuple(float(v) for v in b))))
    return edges


def _edges_from_quad(quad, offsets):
    """EdgeSegments on the final quad, carrying each side's measurement stats."""
    edges = []
    for i in range(4):
        p0 = np.asarray(quad[i], float)
        p1 = np.asarray(quad[(i + 1) % 4], float)
        fit = _tls_line(np.array([p0, p1]))
        theta, rho, _c = fit
        item = offsets[i]
        edges.append(EdgeSegment(
            theta=float(theta), rho=float(rho),
            samples=int(item["samples"]),
            support_px=float(item["span"][1] - item["span"][0]),
            residual_px=float(item["scatter"]),
            width_px=float(item["width"]),
            contrast=float(item["response"]),
            span_px=(tuple(float(v) for v in p0), tuple(float(v) for v in p1))))
    return edges


def _quad_from_edges(edges) -> np.ndarray:
    """Ring-ordered corners from four edge lines (E0..E3 around the square)."""
    return np.array([
        _intersect(edges[0], edges[1]),
        _intersect(edges[0], edges[3]),
        _intersect(edges[2], edges[3]),
        _intersect(edges[2], edges[1]),
    ])


def refine_quad(gray: np.ndarray, corners, *, half: float = 40.0,
                second_half: float = 18.0):
    """Snap a predicted cell to the four bright margins around it.

    Each of the four edges is measured independently, so a side the piece cuts
    in the middle still extrapolates from its surviving ends.  The four
    measurements are then combined through a *similarity* of the predicted
    cell - one scale and one translation (3 parameters) - which is what keeps
    the answer stable: four free lines are bistable and warp the quad, three
    parameters cannot.

    The model, at each edge's midpoint (where the radius is along the normal so
    a small rotation contributes no perpendicular term)::

        offset_i = (s - 1) * d_i + n_i . t

    with ``d_i`` the midpoint's distance from the cell centre and ``o_i`` the
    measured perpendicular offset of the bright margin from the predicted
    edge.  Returns ``(corners, edges, offsets)`` or ``(None, None, None)``.
    """
    quad = np.asarray(corners, float)
    if quad.shape != (4, 2):
        return None, None, None
    # The model preserves the seed's shape, so a warped seed (round 1's bracket
    # could be) would stay warped.  Force point symmetry first: a real cell is
    # a projective quad and its diagonals bisect each other, so p0+p2 = p1+p3
    # = 2c is a property of the print, not an assumption about the camera.
    seed_centre = quad.mean(axis=0)
    quad = seed_centre + 0.5 * np.array([quad[0] - quad[2], quad[1] - quad[3],
                                         quad[2] - quad[0], quad[3] - quad[1]])
    offsets = edges = None
    model = quad
    for window in (half, second_half):
        data = _edge_offsets(gray, model)
        if data is None:
            return None, None, None
        centre = model.mean(axis=0)
        design = []
        target = []
        weights = []
        for item in data:
            mid = 0.5 * (item["p0"] + item["p1"])
            d_i = float(item["normal"] @ (mid - centre))
            design.append([d_i, item["normal"][0], item["normal"][1]])
            target.append(item["offset"])
            weights.append(1.0 / max(item["scatter"], 0.4))
        design = np.asarray(design, float)
        target = np.asarray(target, float)
        weights = np.asarray(weights, float)
        keep = np.ones(4, bool)
        for _ in range(3):
            if keep.sum() < 3:
                break
            w = weights[keep]
            coef, *_ = np.linalg.lstsq(design[keep] * w[:, None],
                                       target[keep] * w, rcond=None)
            resid = target - design @ coef
            scale = 1.4826 * float(np.median(np.abs(resid[keep] - np.median(resid[keep]))))
            keep = np.abs(resid) < max(3.0, 2.5 * scale)
        if keep.sum() < 3:
            return None, None, None
        w = weights[keep]
        coef, *_ = np.linalg.lstsq(design[keep] * w[:, None], target[keep] * w, rcond=None)
        u, tx, ty = (float(v) for v in coef)
        u = float(np.clip(u, -0.35, 0.35))          # the pitch never changes 35 %
        scale = 1.0 + u
        shift = np.array([tx, ty], float)
        model = centre + scale * (model - centre) + shift
        if not np.all(np.isfinite(model)) or not _is_convex(model):
            return None, None, None
        offsets = data
        edges = _edges_from_quad(model, data)
    return model, edges, offsets


def _quad_side_ratio(corners) -> float:
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    return float(sides.max() / max(sides.min(), 1e-9))


def locate_square_edges(gray: np.ndarray, prior_corners=None, *,
                        aim_uv=None, max_side_ratio: float = 1.25):
    """Measure the target square from its four edges.

    ``prior_corners`` is the predicted cell quad (typically the previous
    accepted quad shifted by the aim's motion, or the projected board cell).
    Without it the round-1 bracket is used as a seed, so the API stays usable
    on an empty square.  Returns ``EdgeFix | None``.
    """
    seed = None if prior_corners is None else np.asarray(prior_corners, float)
    if seed is None and aim_uv is not None:
        fix = locate_square(gray, aim_uv)
        if fix is not None:
            seed = fix.corners_px
    if seed is None:
        return None
    seed_sides = np.linalg.norm(np.roll(seed, -1, axis=0) - seed, axis=1)
    prior_mm_per_px = PITCH_MM / max(float(np.mean(seed_sides)), 1e-6)
    corners, edges, _offsets = refine_quad(gray, seed)
    if corners is None:
        return None
    if _quad_side_ratio(corners) > max_side_ratio:
        return None
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    centre = _diagonal_centre(corners)
    gap_a = abs(float(edges[0].signed_distance(centre))) + \
        abs(float(edges[2].signed_distance(centre)))
    gap_b = abs(float(edges[1].signed_distance(centre))) + \
        abs(float(edges[3].signed_distance(centre)))
    # Scale from the measured pitch: the four margins bound the cell, so the
    # mean opposite-edge gap is the 28 mm cell in pixels.  Using the gap, not
    # the corner chord, keeps a slightly warped quad from inflating the scale.
    measured_side_px = float(np.mean([gap_a, gap_b]))
    mm_per_px = PITCH_MM / max(measured_side_px, 1e-6)
    support = np.array([e.samples for e in edges], float)
    residual = np.array([e.residual_px for e in edges], float)
    # Confidence leans on surviving support and line quality, not on a
    # bracket distance; a confidently wrong answer must be impossible, so the
    # gate below also has to pass.
    conf = (np.clip(support / 25.0, 0.0, 1.0).mean() * 0.5
            + np.clip(1.0 - residual.mean() / 2.0, 0.0, 1.0) * 0.3
            + np.clip(1.0 - (float(sides.max() / sides.min()) - 1.0) / 0.25,
                      0.0, 1.0) * 0.2)
    return EdgeFix(
        centre_px=centre, corners_px=corners, edges=tuple(edges),
        side_px=sides, gap_px=np.array([gap_a, gap_b]),
        mm_per_px=float(mm_per_px), mm_per_px_prior=float(prior_mm_per_px),
        support=support, residual_px=residual, confidence=float(np.clip(conf, 0.0, 1.0)))


class SquareGate:
    """Temporal consistency gate around ``locate_square_edges``.

    A consumer may only act on a *verified* centre: the first fix is accepted
    and every later update must agree with the held one within
    ``max_jump_px``.  When it does not, the held centre is returned and the
    frame is reported as ``held``, never as a new measurement — this is the
    failure round 1 could not express (9.4 mm with confidence 0.81).
    """

    def __init__(self, max_jump_px: float = 6.0, smooth: float = 0.6,
                 max_misses: int = 3) -> None:
        self.max_jump_px = float(max_jump_px)
        self.smooth = float(smooth)
        self.max_misses = int(max_misses)
        self.centre = None
        self.corners = None
        self.misses = 0

    def reset(self) -> None:
        self.centre = None
        self.corners = None
        self.misses = 0

    def update(self, fix) -> dict:
        """Feed one ``EdgeFix`` (or None); return the gate's decision."""
        if fix is None:
            self.misses += 1
            if self.centre is None:
                return {"state": "no-lock", "accepted": False,
                        "centre_px": None, "jump_px": None,
                        "held_frames": self.misses}
            state = "lost" if self.misses >= self.max_misses else "held"
            return {"state": state, "accepted": False,
                    "centre_px": self.centre.copy(), "jump_px": None,
                    "held_frames": self.misses, "fix": None}
        centre = np.asarray(fix.centre_px, float)
        if self.centre is None:
            self.centre = centre.copy()
            self.corners = np.asarray(fix.corners_px, float).copy()
            self.misses = 0
            return {"state": "locked", "accepted": True,
                    "centre_px": self.centre.copy(), "jump_px": 0.0,
                    "held_frames": 0, "fix": fix}
        jump = float(np.linalg.norm(centre - self.centre))
        if jump > self.max_jump_px:
            self.misses += 1
            state = "lost" if self.misses >= self.max_misses else "held"
            return {"state": state, "accepted": False,
                    "centre_px": self.centre.copy(), "jump_px": jump,
                    "held_frames": self.misses, "fix": fix}
        blended = self.smooth * centre + (1.0 - self.smooth) * self.centre
        self.centre = blended
        self.corners = np.asarray(fix.corners_px, float).copy()
        self.misses = 0
        return {"state": "tracked", "accepted": True,
                "centre_px": self.centre.copy(), "jump_px": jump,
                "held_frames": 0, "fix": fix}

    def prior_corners(self, shift=(0.0, 0.0)):
        """The held quad, optionally shifted (use the aim's motion)."""
        if self.corners is None:
            return None
        return self.corners + np.asarray(shift, float)
