"""Stage 4 - square-lattice metrology from edges only (pure numpy/cv2 geometry).

No marker decoding and no ChArUco corners are used.  The printed board is a
planar square lattice of 28 mm cells; the wrist camera sees the board's two
families of parallel lines.  Because the board is planar those two families meet
at two vanishing points (VPs) that are orthogonal in 3-D, and every board line
passes through one of those VPs.  Piece facets, jaw edges and the mast do not.
That makes VP consistency the discriminator: a segment either belongs to family
A, family B, or is rejected.

The extra difficulty this module handles explicitly: the printed face carries a
ChArUco marker inside every light square.  Each marker's black border is a pair
of lines **parallel to the board axes**, offset (28-20)/2 = 4 mm inside the cell
edge, so those borders are concurrent with the same VPs and survive the VP gate.
They appear as support-weak sidelobes at +/- P/7 around every board grid line.
The lattice fit therefore selects board grid lines by support-weighted 1-D
lattice estimation rather than by VP consistency alone.

Pipeline (``measure_grid``):
    segments -> 2 VPs (RANSAC concurrency + orthogonality check)
             -> family assignment (VP-rejected otherwise)
             -> merge collinear segments -> line clusters with support
             -> rectify with the two VPs (rotation of the camera)
             -> per-family 1-D pitch+phase lattice (support weighted, gap aware)
             -> homography from (28*i, 28*j) mm to original pixels
             -> decompose K^-1 H = [r1 r2 t] -> plane normal + distance

The camera height above the board is the perpendicular distance ``d``; the tip
height is then obtained by the same mount/FK correction Stage 3 used
(``_tip_height_from_camera_height``).  Height is invariant to the lattice origin,
which is why the choice of integer offset does not matter.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

SQUARE_MM = 28.0

#: The render is a perfect pinhole; K is the simulator's own camera (adapted from
#: stage3_1dof_height_common.RENDER_INTRINSICS so this module has no sim import).
FOCAL_PX = 240.0 / np.tan(np.radians(47.0) / 2.0)
CX, CY = 320.0, 240.0
RENDER_ZERO_DIST = np.zeros(5)


def camera_matrix(intrinsics=None) -> np.ndarray:
    if intrinsics is None:
        f = FOCAL_PX
        return np.array([[f, 0.0, CX], [0.0, f, CY], [0.0, 0.0, 1.0]], float)
    m = np.asarray(intrinsics, float)
    if m.shape == (3, 3):
        return m
    fx, fy, cx, cy = (float(v) for v in m.reshape(-1)[:4])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], float)


# ------------------------------------------------------------------ segments
def detect_segments(gray: np.ndarray, lmin: float = 35.0):
    """LSD segments as (N,4) [x1,y1,x2,y2] plus lengths, kept above ``lmin``."""
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    found = lsd.detect(gray)[0]
    segs = found.reshape(-1, 4) if found is not None else np.zeros((0, 4))
    if len(segs) == 0:
        return segs, np.zeros(0)
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = lengths >= lmin
    return segs[keep], lengths[keep]


def _line_of(seg) -> np.ndarray:
    """Normalised homogeneous line (a,b,c), a^2+b^2=1, for one segment."""
    l = np.cross([seg[0], seg[1], 1.0], [seg[2], seg[3], 1.0])
    n = np.hypot(l[0], l[1])
    return l / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def _mid_dir(seg):
    mid = np.array([(seg[0] + seg[2]) * 0.5, (seg[1] + seg[3]) * 0.5])
    d = np.array([seg[2] - seg[0], seg[3] - seg[1]])
    n = np.linalg.norm(d)
    return mid, (d / n if n > 1e-12 else np.array([1.0, 0.0]))


def _ang_res_batch(mids, dirs, vp) -> np.ndarray:
    """Vectorised :func:`_ang_res` over every segment for one candidate VP.

    Same formula, same branches; the scalar version is kept because the reports
    quote it, and `tests/test_ransac_vp_vectorised.py` asserts the two agree on
    every frame used in the stage-3/4/5 sweeps.
    """
    mids = np.asarray(mids, float)
    dirs = np.asarray(dirs, float)
    if abs(vp[2]) > 1e-12:
        p = vp[:2] / vp[2]
        v = p[None, :] - mids
    else:
        d = vp[:2] / max(float(np.linalg.norm(vp[:2])), 1e-12)
        v = np.broadcast_to(d * 1e7, mids.shape).copy()
    nv = np.linalg.norm(v, axis=1)
    num = np.abs(dirs[:, 0] * v[:, 1] - dirs[:, 1] * v[:, 0])
    den = np.linalg.norm(dirs, axis=1) * nv
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(den > 1e-12, num / den, 1.0)
    res[nv < 1e-9] = 1.0
    return res


def _ang_res(mid, dirv, vp) -> float:
    """|sin| of the angle between the segment direction and the line to the VP."""
    if abs(vp[2]) > 1e-12:
        p = vp[:2] / vp[2]
    else:
        d = vp[:2] / max(np.linalg.norm(vp[:2]), 1e-12)
        p = mid + d * 1e7
    v = p - mid
    nv = np.linalg.norm(v)
    if nv < 1e-9:
        return 1.0
    return abs(dirv[0] * v[1] - dirv[1] * v[0]) / (np.linalg.norm(dirv) * nv)


# ------------------------------------------------------------------ vanishing points
def _vp_from_lines(lines) -> np.ndarray:
    _, _, vt = np.linalg.svd(np.asarray(lines, float))
    return vt[-1]


def ransac_vp(segs, tol_deg: float = 1.5, iters: int = 1200, seed: int = 0):
    """Dominant vanishing point of a segment set by concurrent-line RANSAC."""
    rng = np.random.default_rng(seed)
    n = len(segs)
    lines = [_line_of(s) for s in segs]
    mids_dirs = [_mid_dir(s) for s in segs]
    mids = np.array([md[0] for md in mids_dirs])
    dirs = np.array([md[1] for md in mids_dirs])
    tol = np.sin(np.radians(tol_deg))
    best, best_score = None, -1
    for _ in range(iters):
        i, j = rng.integers(0, n, 2)
        if i == j:
            continue
        vp = np.cross(lines[i], lines[j])
        nv = np.linalg.norm(vp)
        if nv < 1e-9:
            continue
        vp = vp / nv
        if vp[2] < 0:
            vp = -vp
        score = int(np.count_nonzero(_ang_res_batch(mids, dirs, vp) < tol))
        if score > best_score:
            best_score, best = score, vp
    if best is None:
        return None, []
    inl = np.flatnonzero(_ang_res_batch(mids, dirs, best) < tol).tolist()
    vp = _vp_from_lines([lines[k] for k in inl])
    if vp[2] < 0:
        vp = -vp
    inl = np.flatnonzero(_ang_res_batch(mids, dirs, vp) < tol).tolist()
    return vp, inl


def ortho_cos(v1, v2, K) -> float:
    """|cos| between the two 3-D directions the VPs represent; ~0 when orthogonal."""
    w = np.linalg.inv(K).T @ np.linalg.inv(K)
    a = v1 @ w @ v1
    b = v2 @ w @ v2
    c = v1 @ w @ v2
    den = np.sqrt(abs(a) * abs(b))
    return float(abs(c) / den) if den > 1e-12 else 1.0


def estimate_vps(segs, K, tol_deg: float = 1.5, ortho_tol: float = 0.05, seed: int = 0):
    """Up to two orthogonal VPs.  Returns (vpA, vpB, info)."""
    info = {"n_segments": len(segs), "ortho_cos": None, "status": "ok"}
    if len(segs) < 6:
        info["status"] = "too_few_segments"
        return None, None, info
    vp1, inl1 = ransac_vp(segs, tol_deg=tol_deg, seed=seed)
    if vp1 is None:
        info["status"] = "no_vp1"
        return None, None, info
    rest = [k for k in range(len(segs)) if k not in set(inl1)]
    if len(rest) < 4:
        info["status"] = "too_few_residual"
        return None, None, info
    vp2, inl2r = ransac_vp(segs[rest], tol_deg=tol_deg, seed=seed + 1)
    if vp2 is None:
        info["status"] = "no_vp2"
        return None, None, info
    oc = ortho_cos(vp1, vp2, K)
    info["ortho_cos"] = round(oc, 5)
    if oc > ortho_tol:
        # The pair is not two orthogonal board directions - reject the frame.
        info["status"] = f"non_orthogonal_pair (|cos|={oc:.3f})"
        return None, None, info
    return vp1, vp2, info


# ------------------------------------------------------------------ rectification
def rectification(vp1, vp2, K):
    """Camera rotation that makes the board fronto-parallel; returns R and H_rect."""
    Kinv = np.linalg.inv(K)
    d1 = Kinv @ vp1
    d1 = d1 / np.linalg.norm(d1)
    d2 = Kinv @ vp2
    d2 = d2 / np.linalg.norm(d2)
    n = np.cross(d1, d2)
    n = n / np.linalg.norm(n)
    R = np.array([d1, d2, n])
    H = K @ R @ Kinv
    return R, H


def rect_points(H_rect, pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    ph = np.hstack([pts, np.ones((len(pts), 1))]).T
    q = H_rect @ ph
    return (q[:2] / q[2]).T


# ------------------------------------------------------------------ line merging
@dataclass
class LineCluster:
    rect_pos: float
    support: float
    members: list
    line: np.ndarray          # normalised (a,b,c) in ORIGINAL pixel coords
    endpoints: np.ndarray     # (M,2) all endpoints, for line fitting

    def to_json(self):
        return {"rect_pos": round(float(self.rect_pos), 2),
                "support_px": round(float(self.support), 1),
                "n_segments": len(self.members)}


def _fit_line(points) -> np.ndarray:
    pts = np.asarray(points, float)
    c = pts.mean(axis=0)
    u, s, vt = np.linalg.svd(pts - c)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]])
    cval = -normal @ c
    n = np.hypot(normal[0], normal[1])
    return np.array([normal[0] / n, normal[1] / n, cval / n])


def merge_family(segs, lengths, family_idx, H_rect, axis, tol: float = 4.0):
    """Cluster segments of one family into (near-)collinear lines.

    ``axis`` is the rectified coordinate that is ~constant across the line
    (1 = y' for family A/horizontal, 0 = x' for family B/vertical).
    """
    if not family_idx:
        return []
    rows = []
    for k in family_idx:
        s = segs[k]
        rp = rect_points(H_rect, [[s[0], s[1]], [s[2], s[3]]])
        c = float(rp[:, axis].mean())
        rows.append((c, float(lengths[k]), k, rp))
    rows.sort(key=lambda r: r[0])
    groups = []
    cur = [rows[0]]
    for r in rows[1:]:
        centre = np.mean([g[0] for g in cur])
        if abs(r[0] - centre) <= tol:
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)
    clusters = []
    for g in groups:
        member_ids = [int(r[2]) for r in g]
        support = float(sum(r[1] for r in g))
        pts = np.vstack([segs[k].reshape(2, 2) for k in member_ids])
        clusters.append(LineCluster(
            rect_pos=float(np.mean([r[0] for r in g])),
            support=support,
            members=member_ids,
            line=_fit_line(pts),
            endpoints=pts,
        ))
    return clusters


# ------------------------------------------------------------------ 1-D lattice
def _weighted_diff_hist(positions, weights, span=(55.0, 420.0), kern=2.5, step=0.5):
    """Support-weighted histogram of positive pairwise position differences."""
    positions = np.asarray(positions, float)
    weights = np.asarray(weights, float)
    grid = np.arange(span[0], span[1] + step, step)
    hist = np.zeros_like(grid)
    n = len(positions)
    for i in range(n):
        for j in range(i + 1, n):
            d = abs(positions[j] - positions[i])
            if span[0] - kern <= d <= span[1] + kern:
                hist += weights[i] * weights[j] * np.exp(-0.5 * ((grid - d) / kern) ** 2)
    return grid, hist


def _diff_hist_pooled(position_lists, weight_lists, span=(12.0, 420.0), kern=2.0, step=0.5):
    grid = np.arange(span[0], span[1] + step, step)
    hist = np.zeros_like(grid)
    for positions, weights in zip(position_lists, weight_lists):
        positions = np.asarray(positions, float)
        weights = np.asarray(weights, float)
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                d = abs(positions[j] - positions[i])
                if span[0] - kern <= d <= span[1] + kern:
                    hist += weights[i] * weights[j] * np.exp(-0.5 * ((grid - d) / kern) ** 2)
    return grid, hist


def _peak_in(grid, hist, lo, hi):
    mask = (grid >= lo) & (grid <= hi)
    if not mask.any() or hist[mask].max() <= 0:
        return None, 0.0
    idx = np.argmax(hist[mask])
    return float(grid[mask][idx]), float(hist[mask][idx])


def _comb_score(positions, weights, pitch, res_tol):
    """(count, support) of the best phase comb of ``pitch`` on one family."""
    if len(positions) == 0:
        return 0, 0.0, 0.0
    positions = np.asarray(positions, float)
    weights = np.asarray(weights, float)
    best = (-1, -1.0, 0.0)
    for ph in np.arange(0.0, pitch, 1.0):
        resid = np.abs(((positions - ph + pitch / 2) % pitch) - pitch / 2)
        on = resid <= res_tol
        cnt = int(on.sum())
        sup = float(weights[on].sum())
        if cnt > best[0] or (cnt == best[0] and sup > best[1]):
            best = (cnt, sup, float(ph))
    return best


def estimate_pitch_pooled(clA, clB, res_tol=5.0):
    """Common square pitch from BOTH families, robust to piece-edge outliers.

    Candidates: the dominant coarse diff peak; the print's fine marker-margin
    comb scaled by 7 (markers are 20 mm in a 28 mm cell -> 4 mm = P/7 margins);
    and coarse/2, coarse/3 for a genuine missed line.  The candidate whose comb
    captures the most clusters across both families wins.
    """
    posA = [c.rect_pos for c in clA]
    posB = [c.rect_pos for c in clB]
    supA = [c.support for c in clA]
    supB = [c.support for c in clB]
    grid, hist = _diff_hist_pooled([posA, posB], [supA, supB], span=(10.0, 420.0))
    coarse, wcoarse = _peak_in(grid, hist, 45.0, 420.0)
    # Narrow fine window: only the 4 mm marker-margin comb (P/7) lives here for
    # plausible camera heights (~40..300 mm -> fine ~5..55 but this rig 15..24 px).
    # Going to 44 px let a 44 px piece-edge spacing masquerade as the margin comb
    # and 7x it to a wrong pitch.
    fine, wfine = _peak_in(grid, hist, 10.0, 34.0)
    # Candidates contain NO submultiples of one another apart from coarse vs its
    # own 2x, so selecting by total on-comb line count is safe (it cannot favour
    # a denser P/3 comb).  fine_x7 first, coarse and coarse_x2 as alternates.
    order = []
    if fine is not None and 60.0 <= 7 * fine <= 420.0:
        order.append(("fine_x7", 7 * fine))
    if coarse:
        order.append(("coarse", coarse))
    if fine is not None and coarse and abs(7 * fine - coarse) > 2.0 and 60.0 <= 2 * coarse <= 420.0:
        order.append(("coarse_x2", 2 * coarse))
    detail = []
    for name, pitch in order:
        cA = _comb_score(posA, supA, pitch, res_tol)
        cB = _comb_score(posB, supB, pitch, res_tol)
        detail.append({"name": name, "pitch": round(float(pitch), 2),
                       "countA": cA[0], "countB": cB[0],
                       "support": round(cA[1] + cB[1], 0)})
    chosen = None
    qualified = [d for d in detail if d["countA"] >= 2 and d["countB"] >= 2]
    if qualified:
        best_total = max(d["countA"] + d["countB"] for d in qualified)
        fine_q = next((d for d in qualified if d["name"] == "fine_x7"), None)
        # The fine marker-margin comb is geometric (a 20 mm marker in a 28 mm cell
        # fixes P = 7q exactly) and robust; trust it whenever it yields >= 2 lines
        # per family.  A piece-edge fine peak is far weaker in the pooled histogram
        # than the many marker borders, so this is the right anchor for this print.
        if fine_q is not None:
            pick = fine_q
        else:
            pick = max(qualified, key=lambda d: (d["countA"] + d["countB"], d["support"]))
        chosen = (pick["name"], pick["pitch"], None, None)
    elif detail:
        pick = max(detail, key=lambda d: (min(d["countA"], d["countB"]),
                                          d["countA"] + d["countB"]))
        chosen = (pick["name"], pick["pitch"], None, None)
    if chosen is None:
        return {"pitch": None, "coarse_peak": coarse, "fine_peak": fine,
                "candidates": detail}
    return {
        "pitch": float(chosen[1]),
        "method": chosen[0],
        "coarse_peak": coarse,
        "fine_peak": fine,
        "candidates": detail,
        "chosen_count_A": None if chosen[2] is None else chosen[2][0],
        "chosen_count_B": None if chosen[3] is None else chosen[3][0],
    }


def _submultiple_peak(grid, hist, p, tol=3.0):
    """Weight of histogram mass near p/m for m in 2..4 (sub-multiple evidence)."""
    out = {}
    for m in (2, 3, 4):
        target = p / m
        if target < grid[0]:
            continue
        mask = np.abs(grid - target) <= tol
        out[m] = float(hist[mask].max()) if mask.any() else 0.0
    return out


def estimate_pitch(positions, weights, span=(55.0, 420.0)):
    """Fundamental lattice pitch from support-weighted pairwise differences.

    Returns dict with ``pitch`` (px in rectified frame), the diff histogram peak,
    sub-multiple evidence (for gap/ambiguity detection) and a confidence ratio.
    """
    grid, hist = _weighted_diff_hist(positions, weights, span=span)
    if not len(grid) or hist.max() <= 0:
        return {"pitch": None, "status": "no_pitch"}
    # local maxima of the weighted diff histogram
    peaks = []
    for i in range(1, len(hist) - 1):
        if hist[i] >= hist[i - 1] and hist[i] > hist[i + 1] and hist[i] > 0:
            peaks.append((grid[i], hist[i]))
    if not peaks:
        return {"pitch": None, "status": "no_peaks"}
    peaks.sort(key=lambda t: -t[1])
    best_p, best_w = peaks[0]
    sub = _submultiple_peak(grid, hist, best_p)
    # The dominant diff peak IS the pitch; sub-multiple weight is reported as a
    # gap/ambiguity diagnostic but is not used to step down on its own - a piece
    # edge that happens to sit P/2 from a board line produces a strong spurious
    # sub-peak.  Genuine missed lines are handled by cross-family reconciliation
    # (square cells share one pitch) and by the integer index gap check.
    return {
        "pitch": float(best_p),
        "dominant_peak": float(best_p),
        "dominant_weight": float(best_w),
        "submultiple": {k: float(v) for k, v in sub.items()},
        "gap_ambiguous": bool(sub.get(2, 0.0) > 0.45 * best_w),
        "status": "ok",
    }


def reconcile_pitch(pa, pb, sq_tol=0.06, ratio_tol=0.08):
    """Square cells share one pitch: pick a common pitch from both families."""
    a, b = pa.get("pitch"), pb.get("pitch")
    if a is None and b is None:
        return None, "none"
    if a is None:
        return b, "only_B"
    if b is None:
        return a, "only_A"
    lo, hi = sorted([a, b])
    if abs(hi - lo) <= sq_tol * hi:
        return 0.5 * (a + b), "agree"
    ratio = hi / lo
    if abs(ratio - round(ratio)) <= ratio_tol and round(ratio) in (2, 3):
        # One family locked onto a multiple; the smaller is a mis-lock, the larger
        # is the real cell pitch (a legitimately missed line is reported as a gap).
        return hi, f"ratio_{round(ratio)}x"
    # Disagree and no clean ratio: trust the higher-support estimate, flag it.
    wa = pa.get("dominant_weight", 0.0)
    wb = pb.get("dominant_weight", 0.0)
    return (a if wa >= wb else b), "disagree_support"


def lattice_phase(positions, weights, pitch, res_tol):
    """Phase of the pitch comb capturing the most clusters (support breaks ties).

    Count-first because a single piecal line with huge support must not out-vote a
    four-line board comb; support only decides between combs with equal counts.
    """
    cnt, sup, phase = _comb_score(positions, weights, pitch, res_tol)
    positions = np.asarray(positions, float)
    resid = np.abs(((positions - phase + pitch / 2) % pitch) - pitch / 2)
    on_comb = resid <= res_tol
    return float(phase), on_comb, resid


def build_lattice(clusters, pitch, phase, res_tol):
    """Select on-comb clusters, assign integer indices, detect gaps.

    Returns (lines, info): ``lines`` = list of dicts with index, LineCluster,
    rect_pos; ``info`` reports span, gaps, spacing regularity.
    """
    idxs = []
    for cl in clusters:
        r = (((cl.rect_pos - phase + pitch / 2) % pitch) - pitch / 2)
        if abs(r) <= res_tol:
            idxs.append((int(round((cl.rect_pos - phase) / pitch)), cl, float(r)))
    idxs.sort(key=lambda t: t[0])
    # de-duplicate indices (keep highest support)
    by_index = {}
    for i, cl, r in idxs:
        if i not in by_index or cl.support > by_index[i][1].support:
            by_index[i] = (i, cl, r)
    ordered = [by_index[i] for i in sorted(by_index)]
    indices = [o[0] for o in ordered]
    gaps = []
    if indices:
        for a, b in zip(indices, indices[1:]):
            if b - a > 1:
                gaps.append({"from_index": a, "to_index": b, "missing": list(range(a + 1, b))})
    residuals = [abs(o[2]) for o in ordered]
    info = {
        "n_lines": len(ordered),
        "index_span": [min(indices), max(indices)] if indices else None,
        "gaps": gaps,
        "n_gaps": len(gaps),
        "spacing_regularity_px": round(float(np.std(residuals)), 3) if residuals else None,
        "spacing_max_resid_px": round(float(np.max(residuals)), 3) if residuals else None,
        "pitch_px": round(float(pitch), 3),
        "phase_px": round(float(phase), 3),
    }
    return ordered, info


# ------------------------------------------------------------------ homography
def _intersect(l1, l2):
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return np.array([p[0] / p[2], p[1] / p[2]])


def homography_and_distance(linesA, linesB, K, square_mm=SQUARE_MM, min_points=6):
    """Fit plane->image homography from labelled lattice intersections; decompose.

    linesA index -> y coordinate (28*j), linesB index -> x coordinate (28*i).
    Returns dict or None.
    """
    obj, img = [], []
    for ia, cla, _ in linesA:
        for ib, clb, _ in linesB:
            p = _intersect(cla.line, clb.line)
            if p is None:
                continue
            # Keep far-but-finite intersections: a 2x2 lattice can have its outer
            # corner well outside the image, and dropping it starves the DLT.
            if not (-4000 <= p[0] <= 5000 and -4000 <= p[1] <= 4000):
                continue
            obj.append([ib * square_mm, ia * square_mm])
            img.append(p)
    obj = np.asarray(obj, float)
    img = np.asarray(img, float)
    if len(obj) < min_points:
        # 4 points fit any quad homography exactly (RMS 0) and are untrustworthy;
        # require a genuine lattice (>= 6 intersections, i.e. 3x2 or more).
        return {"ok": False, "reason": f"lattice too small: {len(obj)} intersections (<{min_points})"}
    H, mask = cv2.findHomography(obj, img, cv2.RANSAC, 3.0)
    if H is None:
        return {"ok": False, "reason": "findHomography failed"}
    inliers = int(mask.sum()) if mask is not None else len(obj)
    if inliers < 5:
        return {"ok": False, "reason": f"homography only {inliers} inliers", "n_points": len(obj)}
    # reprojection RMS on inliers
    proj = cv2.perspectiveTransform(obj.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - img, axis=1)
    rms = float(np.sqrt(np.mean(err[mask.ravel() == 1] ** 2))) if inliers else float("nan")
    # decompose K^-1 H
    Hn = np.linalg.inv(K) @ H
    h1, h2, h3 = Hn[:, 0], Hn[:, 1], Hn[:, 2]
    scale = float(np.sqrt(abs(np.linalg.norm(h1) * np.linalg.norm(h2))))
    r1 = h1 / scale
    r2 = h2 / scale
    # orthonormalise the two columns (SVD on 3x2)
    M = np.column_stack([r1, r2])
    U, _, Vt = np.linalg.svd(M)
    R12 = U[:, :2] @ Vt
    r1, r2 = R12[:, 0], R12[:, 1]
    r3 = np.cross(r1, r2)
    t = h3 / scale
    d = abs(float(r3 @ t))
    return {
        "ok": True,
        "H": H.tolist(),
        "plane_distance_mm": round(d, 3),
        "rms_px": round(rms, 3),
        "n_points": int(len(obj)),
        "n_inliers": inliers,
        "normal": [round(float(v), 4) for v in r3],
        "t_mm": [round(float(v), 3) for v in t],
    }


def camera_height_from_homography(H, K):
    """Decompose a plane->image homography to the perpendicular camera distance."""
    Hn = np.linalg.inv(K) @ H
    h1, h2, h3 = Hn[:, 0], Hn[:, 1], Hn[:, 2]
    scale = float(np.sqrt(abs(np.linalg.norm(h1) * np.linalg.norm(h2))))
    r1, r2 = h1 / scale, h2 / scale
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2]))
    R12 = U[:, :2] @ Vt
    r1, r2 = R12[:, 0], R12[:, 1]
    r3 = np.cross(r1, r2)
    t = h3 / scale
    return abs(float(r3 @ t))


# ------------------------------------------------------------------ full measure
def measure_grid(gray: np.ndarray, K=None, square_mm=SQUARE_MM,
                 lmin: float = 35.0, merge_tol: float = 6.0,
                 res_tol: float = 6.0, vp_tol_deg: float = 1.5,
                 min_support: float = 0.0, min_points: int = 6,
                 ortho_tol: float = 0.05, segs=None, vp_prior=None,
                 assign_tol_deg: float = 2.0):
    """Full lattice measurement on one undistorted grayscale frame.

    Returns a dict with ``ok``, ``plane_distance_mm``, per-family lattice info,
    VP diagnostics, and everything the report's integrity table needs.

    ``segs`` optionally supplies a precomputed ``(segments, lengths)`` pair from
    :func:`detect_segments`, so a parameter sweep over one frame pays for LSD once
    instead of once per combination.  Detection is LSD at full resolution followed
    by a length filter, so filtering a low-``lmin`` detection here reproduces
    ``detect_segments(gray, lmin=...)`` exactly.

    ``vp_prior`` optionally supplies the two board vanishing points, predicted from
    the known board pose and the camera's orientation (``predicted_vps``), instead
    of estimating them from this frame.  Orientation is what the VP pair encodes;
    the *scale* - and therefore the height - is still measured from the lattice
    pitch, so a prior does not hand the answer back.  Use it where the frame cannot
    support its own VP estimate: very long standoff (too few lines) and very low,
    oblique standoff (the two families nearly parallel).  ``assign_tol_deg`` widens
    the family-assignment gate, which a predicted pair needs because FK orientation
    is not exact.
    """
    K = camera_matrix(K)
    out = {"ok": False}
    if segs is None:
        segs, lengths = detect_segments(gray, lmin=lmin)
    else:
        segs, lengths = segs
        keep = np.asarray(lengths) >= lmin
        segs, lengths = segs[keep], np.asarray(lengths)[keep]
    out["n_segments"] = int(len(segs))
    if len(segs) < 8:
        out["reason"] = f"too few long segments ({len(segs)})"
        return out
    if vp_prior is not None:
        vp1, vp2 = (np.asarray(v, float) for v in vp_prior)
        oc = ortho_cos(vp1, vp2, K)
        vpinfo = {"status": "prior", "ortho_cos": round(oc, 5),
                  "n_segments": len(segs)}
        out["vp"] = vpinfo
        if oc > 0.5:
            out["reason"] = (f"vp prior is not an orthogonal pair "
                             f"(|cos|={oc:.3f}); the board pose or the camera "
                             f"orientation is wrong")
            return out
    else:
        vp1, vp2, vpinfo = estimate_vps(segs, K, tol_deg=vp_tol_deg,
                                        ortho_tol=ortho_tol)
        out["vp"] = vpinfo
    if vp1 is None:
        out["reason"] = vpinfo["status"]
        return out
    # assign every segment by angular residual
    tol = np.sin(np.radians(assign_tol_deg))
    famA, famB, rejected = [], [], []
    for k in range(len(segs)):
        mid, d = _mid_dir(segs[k])
        ra = _ang_res(mid, d, vp1)
        rb = _ang_res(mid, d, vp2)
        if ra < tol and ra <= rb:
            famA.append(k)
        elif rb < tol:
            famB.append(k)
        else:
            rejected.append(k)
    out["n_family_A"] = len(famA)
    out["n_family_B"] = len(famB)
    out["n_vp_rejected"] = len(rejected)
    out["vp_rejected_support_px"] = round(float(sum(lengths[k] for k in rejected)), 1)
    R, H_rect = rectification(vp1, vp2, K)
    clA = merge_family(segs, lengths, famA, H_rect, axis=1, tol=merge_tol)
    clB = merge_family(segs, lengths, famB, H_rect, axis=0, tol=merge_tol)
    if min_support > 0:
        clA = [c for c in clA if c.support >= min_support]
        clB = [c for c in clB if c.support >= min_support]
    out["n_line_clusters_A"] = len(clA)
    out["n_line_clusters_B"] = len(clB)
    out["cluster_positions_A"] = [round(c.rect_pos, 1) for c in clA]
    out["cluster_support_A"] = [round(c.support, 0) for c in clA]
    out["cluster_positions_B"] = [round(c.rect_pos, 1) for c in clB]
    out["cluster_support_B"] = [round(c.support, 0) for c in clB]
    if len(clA) < 2 or len(clB) < 2:
        out["reason"] = f"too few line clusters A={len(clA)} B={len(clB)}"
        return out
    # Pitch is shared (square cells).  Estimate per family, keep the concordant,
    # higher-support one but require agreement for confidence.
    pooled = estimate_pitch_pooled(clA, clB, res_tol=res_tol)
    out["pitch_pooled"] = pooled
    pitch = pooled.get("pitch")
    if pitch is None:
        # fall back to per-family reconciliation
        pA = estimate_pitch([c.rect_pos for c in clA], [c.support for c in clA])
        pB = estimate_pitch([c.rect_pos for c in clB], [c.support for c in clB])
        out["pitch_A"] = pA
        out["pitch_B"] = pB
        pitch, agree = reconcile_pitch(pA, pB)
        out["pitch_agreement"] = agree
    else:
        out["pitch_agreement"] = "pooled"
    if pitch is None:
        out["reason"] = "pitch estimation failed"
        return out
    out["pitch_px"] = round(float(pitch), 3)
    phaseA, _, _ = lattice_phase([c.rect_pos for c in clA], [c.support for c in clA], pitch, res_tol)
    phaseB, _, _ = lattice_phase([c.rect_pos for c in clB], [c.support for c in clB], pitch, res_tol)
    linesA, infoA = build_lattice(clA, pitch, phaseA, res_tol)
    linesB, infoB = build_lattice(clB, pitch, phaseB, res_tol)
    out["lattice_A"] = infoA
    out["lattice_B"] = infoB
    if len(linesA) < 2 or len(linesB) < 2:
        out["reason"] = f"too few lattice lines A={len(linesA)} B={len(linesB)}"
        return out
    hom = homography_and_distance(linesA, linesB, K, square_mm=square_mm, min_points=min_points)
    out["homography"] = hom
    if not hom.get("ok"):
        out["reason"] = hom.get("reason", "homography failed")
        return out
    # A plausible camera height above the board.  A planar target has a far,
    # tilted mirror solution; an implausible distance is a mis-identified lattice,
    # reported with the value it would have produced rather than silently kept.
    d_val = float(hom["plane_distance_mm"])
    if not (10.0 <= d_val <= 400.0):
        out["ok"] = False
        out["reason"] = f"implausible plane distance {d_val:.0f} mm (outside 10-400)"
        out["rejected_plane_distance_mm"] = round(d_val, 3)
        out["_debug"] = {
            "segments": segs, "lengths": lengths,
            "family_A": famA, "family_B": famB, "rejected": rejected,
            "clusters_A": clA, "clusters_B": clB,
            "vp1": vp1, "vp2": vp2, "H_rect": H_rect,
            "lines_A": linesA, "lines_B": linesB,
        }
        return out
    out["ok"] = True
    out["plane_distance_mm"] = hom["plane_distance_mm"]
    out["_debug"] = {
        "segments": segs, "lengths": lengths,
        "family_A": famA, "family_B": famB, "rejected": rejected,
        "clusters_A": clA, "clusters_B": clB,
        "vp1": vp1, "vp2": vp2, "H_rect": H_rect,
        "lines_A": linesA, "lines_B": linesB,
    }
    return out


# ------------------------------------------------------------------ distortion
def distort_image(image_undistorted, K, dist, dist_K=None):
    """Render a barrel-distorted copy of an ideal pinhole image.

    dst(distorted pixel) = src(undistorted pixel that maps there).  Real C270
    footage is distorted; this synthesises the same geometry so the undistort
    step can be exercised.
    """
    h, w = image_undistorted.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5,
                         np.arange(h, dtype=np.float64) + 0.5)
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).reshape(-1, 1, 2)
    # undistortPoints(distorted_px) -> normalised undistorted rays
    rays = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    obj = np.column_stack([rays, np.ones(len(rays))]).astype(np.float64).reshape(-1, 1, 3)
    proj = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K, None)[0].reshape(h, w, 2)
    map_x = proj[..., 0].astype(np.float32)
    map_y = proj[..., 1].astype(np.float32)
    return cv2.remap(image_undistorted, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def undistort_image(image_distorted, K, dist):
    return cv2.undistort(image_distorted, K, dist)


# ------------------------------------------------------------------ naive baseline
def naive_median_spacing(gray, K=None, square_mm=SQUARE_MM, lmin=35.0):
    """No VP, no indexing: median spacing of long segments -> Z = f*pitch/spacing.

    This is the baseline the brief asks to report so the full method's value is
    visible rather than asserted.
    """
    K = camera_matrix(K)
    f = float(K[0, 0])
    segs, lengths = detect_segments(gray, lmin=lmin)
    if len(segs) < 4:
        return {"ok": False, "reason": f"only {len(segs)} segments"}
    lines = [_line_of(s) for s in segs]
    # pairwise perpendicular distances between parallel-ish lines
    diffs = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            l1, l2 = lines[i], lines[j]
            if abs(l1[0] * l2[0] + l1[1] * l2[1]) > np.cos(np.radians(3)):
                # distance from a point of line2 to line1
                p = np.array([-l2[1] * l2[2], l2[0] * l2[2], 1.0])
                # endpoint of segment j on line2
                s = segs[j]
                pt = np.array([s[0], s[1], 1.0])
                dist = abs(float(l1 @ pt))
                if dist > 5:
                    diffs.append(dist)
    if len(diffs) < 3:
        return {"ok": False, "reason": "no parallel line pairs"}
    spacing = float(np.median(diffs))
    z = f * square_mm / spacing if spacing > 0 else None
    return {"ok": True, "median_spacing_px": round(spacing, 3),
            "plane_distance_mm": round(z, 3) if z else None}


# ---------------------------------------------------------- VP prior from pose
def predicted_vps(K, board_yaw_rad: float, cam_rot: np.ndarray) -> tuple:
    """The two board vanishing points implied by a known board and camera pose.

    ``cam_rot`` is the camera-to-world rotation (MuJoCo ``cam_xmat``).  The board's
    square directions are rotated into the world by its yaw, then into the camera
    frame; each direction is then projected *with the camera's own convention*.

    MuJoCo cameras look down ``-z``, so a point ``(a, b, c)`` in camera axes lands at
    ``(cx - f*a/c, cy + f*b/c)``.  Projecting with ``K @ d`` instead is correct only
    up to a reflection about the principal point and puts the VP tens of degrees
    out - it produced 0/13 coverage until this was fixed.

    Only *orientation* enters.  The camera's standoff is deliberately absent: that
    is the quantity the lattice is meant to measure.
    """
    K = np.asarray(K, float)
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    c_, s_ = np.cos(board_yaw_rad), np.sin(board_yaw_rad)
    R_cam_to_world = np.asarray(cam_rot, float).reshape(3, 3)
    vps = []
    for d_world in (np.array([c_, s_, 0.0]), np.array([-s_, c_, 0.0])):
        a, b, c = R_cam_to_world.T @ d_world
        if abs(c) < 1e-9:
            vp = np.array([a, -b, 0.0])          # the direction itself, at infinity
            vp = vp / max(float(np.linalg.norm(vp)), 1e-12)
        else:
            vp = np.array([cx - f * a / c, cy + f * b / c, 1.0])
        if vp[2] < 0:
            vp = -vp
        vps.append(vp)
    return tuple(vps)


def pitch_ratio(pitch_px, K, distance_mm: float, square_mm: float = SQUARE_MM) -> float | None:
    """Observed lattice pitch against the pitch that distance would imply.

    28 mm at ``distance_mm`` projects to ``f * 28 / distance`` pixels.  A ratio near
    1 means the lattice was indexed at the right spacing; a ratio near 1/3 or 1/7
    means adjacent detected lines are *not* adjacent squares - an index slip.  That
    slip is invisible to the homography residual, because the fit is self-consistent
    with the wrong spacing; it shows up only against an independent distance scale.

    ``distance_mm`` must therefore come from outside the lattice - FK, or a coarse
    prior.  It only has to be good enough to pick the right integer multiple (say
    within +-30%), because the pitch itself is still measured.
    """
    if pitch_px is None or distance_mm is None or distance_mm <= 0:
        return None
    f = float(np.asarray(K, float)[0, 0])
    expected = f * float(square_mm) / float(distance_mm)
    if expected <= 0:
        return None
    return float(pitch_px) / expected
