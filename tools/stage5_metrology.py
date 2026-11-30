"""Stage-5 pitch selection: Stage-4 metrology with a validated pitch choice.

Stage 4 (`stage4_grid_metrology_common.measure_grid`) picks the pitch by
preferring the fine marker-margin comb (P = 7 x P/7) whenever it captures two
lines per family, searching for that comb in an **absolute** 10..34 px window.
At grasp height that is right, and it produced the validated 23/23 result.

It fails at the top of a descent for two separate reasons, and they point in
opposite directions - which is why simply switching the preference is not a fix:

* at 199 mm the true margin comb is 11.1 px, sitting on the window edge and
  under-weighted, so a spurious 28 px peak wins; 7 x 28 = 196 px against a true
  77.7 px and the lattice collapses to four intersections (Stage 4 rejects it);
* at 124 mm the dominant pooled peak is 45 px - a third of the true 124.7 px -
  and a count-first rule would pick it, because piece and jaw edges put more
  clusters on a 45 px comb than the four real board lines do.

Both are the same underlying question: *is this pitch physically credible for
this print?*  It is, exactly when the print's own geometry is present in the
data: every 28 mm cell carries a 20 mm marker, so the face carries a 4 mm
comb at **P/7** and a cell comb at **P**.  A candidate pitch is therefore
accepted only when the pooled difference histogram shows a peak at the pitch
*and* one at P/7.  That single test rejects 196 px (no 196 px peak), rejects
45 px (no 6.4 px peak), and keeps 78.5 px and 129.5 px - at both ends of the
range, without any window that has to be re-tuned per height.

Everything else in the pipeline - segment detection, vanishing points, family
assignment, rectification, line merging, lattice indexing, homography
decomposition, the plausibility gate - is Stage 4's code, called as-is.

``pitch_policy="stage4"`` reproduces the Stage-4 choice exactly (no
refinement), so both can be run on the same frames: the report's parity check
uses that to show the Stage-5 pipeline reproduces all 23 Stage-4 grasp-height
numbers before any descent number is trusted.
"""
from __future__ import annotations

import numpy as np

import stage4_grid_metrology_common as G

SQUARE_MM = G.SQUARE_MM

#: Tolerance for "a peak exists at this position", and the minimum peak weight
#: relative to the strongest peak in the pooled histogram.
PITCH_TOL = 0.07
FINE_TOL = 0.12
MIN_PEAK_FRAC = 0.03
#: A candidate that also shows the print's P/7 margin comb - the only absolute
#: scale reference on this face - scores 50 % higher than one that does not.
MARGIN_BONUS = 1.5


def _local_peaks(grid, hist):
    peaks = []
    for i in range(1, len(hist) - 1):
        if hist[i] >= hist[i - 1] and hist[i] > hist[i + 1] and hist[i] > 0:
            peaks.append((float(grid[i]), float(hist[i])))
    return peaks


def _peak_near(peaks, target, tol_frac, min_weight):
    best = None
    for pos, w in peaks:
        if w < min_weight:
            continue
        if abs(pos - target) <= tol_frac * target:
            if best is None or w > best[1]:
                best = (pos, w)
    return best


def _choose_validated(clA, clB, pooled, res_tol):
    """Pick the pitch that best explains the lattice, anchored by the P/7 comb.

    Candidates are *every* local peak of the pooled difference histogram in the
    plausible pitch band - not just the coarse peak and its multiples - because
    at intermediate range the dominant peak is often a piece-edge spacing (a
    fraction of the true cell) while the true pitch is a strong but not
    dominant peak.

    Scoring: lattice lines captured across both families, with a 1.5x bonus for a
    candidate whose P/7 margin comb is present (the print puts a 20 mm marker in
    every 28 mm cell, so the face carries a 4 mm comb at exactly P/7 - it is the
    scale anchor, and a candidate without it may be a multiple of the truth).
    A 3x3 lattice (9 intersections) is preferred; if none exists the best 2x2
    candidate is returned and marked weak.
    """
    posA = [c.rect_pos for c in clA]
    supA = [c.support for c in clA]
    posB = [c.rect_pos for c in clB]
    supB = [c.support for c in clB]
    grid, hist = G._diff_hist_pooled([posA, posB], [supA, supB], span=(6.0, 420.0))
    peaks = _local_peaks(grid, hist)
    if not peaks:
        return None, None, {"reason": "no_diff_peaks"}
    max_w = max(w for _, w in peaks)
    min_w = MIN_PEAK_FRAC * max_w

    cand_pitch = [p for p, w in peaks if w >= min_w and 56.0 <= p <= 420.0]
    # keep the derived candidates too: they can sit on a shoulder of a peak
    coarse = pooled.get("coarse_peak")
    fine = pooled.get("fine_peak")
    for extra in (coarse, 2 * coarse if coarse else None, coarse / 2.0 if coarse else None,
                  7 * fine if fine else None):
        if extra and 56.0 <= extra <= 420.0:
            cand_pitch.append(float(extra))
    entries, seen = [], set()
    for pitch in cand_pitch:
        key = round(float(pitch), 2)
        if key in seen:
            continue
        seen.add(key)
        cell = _peak_near(peaks, pitch, PITCH_TOL, min_w)
        margin = _peak_near(peaks, pitch / 7.0, FINE_TOL, min_w)
        cA = G._comb_score(posA, supA, pitch, res_tol)
        cB = G._comb_score(posB, supB, pitch, res_tol)
        total = cA[0] + cB[0]
        entries.append({
            "pitch": float(pitch),
            "cell_peak": None if cell is None else round(cell[0], 2),
            "margin_peak": None if margin is None else round(margin[0], 2),
            "has_cell": cell is not None, "has_margin": margin is not None,
            "countA": cA[0], "countB": cB[0], "support": round(cA[1] + cB[1], 0),
            "score": round(total * (MARGIN_BONUS if margin is not None else 1.0), 2),
            "square": bool(cA[0] >= 3 and cB[0] >= 3),
        })
    square = [e for e in entries if e["square"] and e["has_cell"]]
    pool = square if square else [e for e in entries if e["countA"] >= 2 and e["countB"] >= 2]
    weak = not square
    if not pool:
        return None, None, {"peaks": [(round(p, 1), round(w)) for p, w in peaks[:12]],
                            "candidates": entries, "reason": "no_valid_candidate"}
    # Submultiple guard.  If 2P or 3P is *also* a credible lattice explaining a
    # comparable number of lines, then P is a fraction of a real lattice, not the
    # cell: a genuine 28 mm lattice cannot have half as many lines again at twice
    # its pitch.  This is what rejects a P/2 lock that happens to also satisfy the
    # margin test by coincidence (measured: a 58 px lock on a 116 px lattice).
    for e in pool:
        big = [o for o in pool
               if 1.9 <= (o["pitch"] / e["pitch"]) <= 3.1
               and (o["countA"] + o["countB"]) >= 0.75 * (e["countA"] + e["countB"])]
        if big:
            e["submultiple_of"] = round(max(o["pitch"] for o in big), 2)
    trimmed = [e for e in pool if "submultiple_of" not in e]
    pool = trimmed or pool
    top = max(e["score"] for e in pool)
    near = [e for e in pool if e["score"] >= 0.90 * top]
    pick = max(near, key=lambda e: (e["pitch"], e["score"]))
    tag = "validated" if not weak else "validated_weak"
    return float(pick["pitch"]), f"{tag}:{pick['pitch']:.1f}", {
        "peaks": [(round(p, 1), round(w)) for p, w in peaks[:12]],
        "candidates": entries, "weak": weak,
    }


def _pooled_peaks(clA, clB):
    grid, hist = G._diff_hist_pooled([[c.rect_pos for c in clA], [c.rect_pos for c in clB]],
                                     [[c.support for c in clA], [c.support for c in clB]],
                                     span=(6.0, 420.0))
    peaks = _local_peaks(grid, hist)
    if not peaks:
        return []
    max_w = max(w for _, w in peaks)
    return [(p, w) for p, w in peaks if w >= MIN_PEAK_FRAC * max_w]


def _credible(pitch: float, peaks) -> tuple[bool, dict]:
    """Is this pitch physically credible for the printed face?

    The face carries a 4 mm comb at exactly P/7 inside every 28 mm cell, so a
    credible pitch shows a histogram peak at P and at P/7.  A pitch that does not
    is a multiple or a fraction of the real lattice, and its metric scale is
    wrong however tidy the homography looks.
    """
    if not peaks or pitch is None:
        return False, {"reason": "no_peaks"}
    min_w = max(w for _, w in peaks) * MIN_PEAK_FRAC
    cell = _peak_near(peaks, pitch, PITCH_TOL, min_w)
    margin = _peak_near(peaks, pitch / 7.0, FINE_TOL, min_w)
    return (cell is not None and margin is not None), {
        "cell_peak": None if cell is None else round(cell[0], 2),
        "margin_peak": None if margin is None else round(margin[0], 2),
        "expected_margin": round(float(pitch) / 7.0, 2),
    }


def _refine_pitch(clusters, pitch: float, phase: float, res_tol: float):
    """Weighted least squares of rectified position against integer index."""
    rows = []
    for cl in clusters:
        idx = round((cl.rect_pos - phase) / pitch)
        resid = abs(cl.rect_pos - (idx * pitch + phase))
        if resid <= res_tol:
            rows.append((float(idx), float(cl.rect_pos), float(cl.support)))
    if len(rows) < 2:
        return pitch, phase, None
    idx = np.array([r[0] for r in rows])
    pos = np.array([r[1] for r in rows])
    w = np.array([r[2] for r in rows])
    if len(set(idx.tolist())) < 2:
        return pitch, phase, None
    sw = w.sum()
    mi = (w * idx).sum() / sw
    mp = (w * pos).sum() / sw
    denom = (w * (idx - mi) ** 2).sum()
    if denom <= 1e-9:
        return pitch, phase, None
    a = (w * (idx - mi) * (pos - mp)).sum() / denom
    b = mp - a * mi
    if not (0.9 * pitch <= a <= 1.1 * pitch):
        return pitch, phase, None                 # a bad fit must not move pitch
    return float(a), float(b), {"n_points": len(rows),
                                "pitch_before": round(float(pitch), 3),
                                "pitch_after": round(float(a), 3),
                                "rel_change": round(abs(a - pitch) / pitch, 4)}


def measure_grid5(gray: np.ndarray, K=None, square_mm=SQUARE_MM,
                  lmin: float = 35.0, merge_tol: float = 6.0, res_tol: float = 6.0,
                  vp_tol_deg: float = 1.5, min_points: int = 6,
                  pitch_policy: str = "validated") -> dict:
    """Stage-4 lattice measurement; ``pitch_policy`` picks the pitch candidate."""
    if pitch_policy not in ("validated", "stage4", "stage4_first"):
        raise ValueError(f"unknown pitch_policy {pitch_policy!r}")
    if pitch_policy == "stage4_first":
        # Stage 4's selection stays the primary: it is the validated one, and on
        # the 23 grasp-height poses it is reproduced exactly.  The validated
        # pitch is only consulted when Stage 4's choice yields no usable lattice,
        # which is the long-range regime Stage 4 never covered.
        first = measure_grid5(gray, K, square_mm=square_mm, lmin=lmin, merge_tol=merge_tol,
                              res_tol=res_tol, vp_tol_deg=vp_tol_deg,
                              min_points=min_points, pitch_policy="stage4")
        if first.get("ok"):
            dbg = first.get("_debug") or {}
            cred, detail = (True, {})
            if dbg.get("clusters_A") is not None:
                cred, detail = _credible(float(first["pitch_px"]),
                                         _pooled_peaks(dbg["clusters_A"], dbg["clusters_B"]))
            first["pitch_credible"] = cred
            first["credibility"] = detail
            if cred:
                first["pitch_policy"] = "stage4"
                first["fallback_used"] = False
                return first
            # Stage 4 produced a number, but the pitch it used is not credible for
            # this print (no P/7 comb): that is a wrong-scale answer, not a result.
        second = measure_grid5(gray, K, square_mm=square_mm, lmin=lmin, merge_tol=merge_tol,
                               res_tol=res_tol, vp_tol_deg=vp_tol_deg,
                               min_points=min_points, pitch_policy="validated")
        second["pitch_policy"] = "validated_fallback" if second.get("ok") else "none"
        second["fallback_used"] = True
        second["stage4_reason"] = first.get("reason")
        second["stage4_pitch_px"] = first.get("pitch_px")
        second["stage4_pitch_credible"] = first.get("pitch_credible")
        if second.get("ok"):
            dbg = second.get("_debug") or {}
            cred, detail = _credible(float(second["pitch_px"]),
                                     _pooled_peaks(dbg["clusters_A"], dbg["clusters_B"]))
            second["pitch_credible"] = cred
            second["credibility"] = detail
            if not cred:
                second["ok"] = False
                second["reason"] = (f"validated pitch {second['pitch_px']} not credible "
                                    f"(no P/7 comb at {float(second['pitch_px'])/7.0:.2f})")
                return second
        if not second.get("ok"):
            second["reason"] = (f"stage4 ({first.get('reason')}; pitch "
                                f"{first.get('pitch_px')} credible={first.get('pitch_credible')})"
                                f" | validated: {second.get('reason')}")
        return second
    K = G.camera_matrix(K)
    out = {"ok": False, "pitch_policy": pitch_policy}
    segs, lengths = G.detect_segments(gray, lmin=lmin)
    out["n_segments"] = int(len(segs))
    if len(segs) < 8:
        out["reason"] = f"too few long segments ({len(segs)})"
        return out
    vp1, vp2, vpinfo = G.estimate_vps(segs, K, tol_deg=vp_tol_deg)
    out["vp"] = vpinfo
    if vp1 is None:
        out["reason"] = vpinfo["status"]
        return out
    tol = np.sin(np.radians(2.0))
    famA, famB, rejected = [], [], []
    for k in range(len(segs)):
        mid, d = G._mid_dir(segs[k])
        ra = G._ang_res(mid, d, vp1)
        rb = G._ang_res(mid, d, vp2)
        if ra < tol and ra <= rb:
            famA.append(k)
        elif rb < tol:
            famB.append(k)
        else:
            rejected.append(k)
    out.update(n_family_A=len(famA), n_family_B=len(famB), n_vp_rejected=len(rejected))
    R, H_rect = G.rectification(vp1, vp2, K)
    clA = G.merge_family(segs, lengths, famA, H_rect, axis=1, tol=merge_tol)
    clB = G.merge_family(segs, lengths, famB, H_rect, axis=0, tol=merge_tol)
    out["n_line_clusters_A"] = len(clA)
    out["n_line_clusters_B"] = len(clB)
    if len(clA) < 2 or len(clB) < 2:
        out["reason"] = f"too few line clusters A={len(clA)} B={len(clB)}"
        return out

    pooled = G.estimate_pitch_pooled(clA, clB, res_tol=res_tol)
    out["pitch_pooled"] = pooled
    refine = None
    if pitch_policy == "stage4":
        pitch = pooled.get("pitch")
        out["pitch_method"] = pooled.get("method")
        out["pitch_selection"] = None
    else:
        pitch, name, detail = _choose_validated(clA, clB, pooled, res_tol)
        out["pitch_method"] = name
        out["pitch_selection"] = detail
    out["pitch_agreement"] = "pooled"
    if pitch is None:
        out["reason"] = ("pitch estimation failed: "
                         f"{(out.get('pitch_selection') or {}).get('reason', 'no candidate')}")
        return out

    posA = [c.rect_pos for c in clA]
    supA = [c.support for c in clA]
    posB = [c.rect_pos for c in clB]
    supB = [c.support for c in clB]
    phaseA, _, _ = G.lattice_phase(posA, supA, pitch, res_tol)
    phaseB, _, _ = G.lattice_phase(posB, supB, pitch, res_tol)
    if pitch_policy != "stage4":
        pA2, phA2, rA = _refine_pitch(clA, pitch, phaseA, res_tol)
        pB2, phB2, rB = _refine_pitch(clB, pitch, phaseB, res_tol)
        near = [v for v, r in ((pA2, rA), (pB2, rB)) if r is not None]
        near = [v for v in near if abs(v - pitch) <= 0.05 * pitch]
        if near:
            phaseA = phA2 if (rA is not None and abs(pA2 - pitch) <= 0.05 * pitch) else phaseA
            phaseB = phB2 if (rB is not None and abs(pB2 - pitch) <= 0.05 * pitch) else phaseB
            refine = {"A": rA, "B": rB, "pitch_refined": round(float(np.mean(near)), 3)}
            pitch = float(np.mean(near))
    out["pitch_refine"] = refine

    out["pitch_px"] = round(float(pitch), 3)
    linesA, infoA = G.build_lattice(clA, pitch, phaseA, res_tol)
    linesB, infoB = G.build_lattice(clB, pitch, phaseB, res_tol)
    out["lattice_A"] = infoA
    out["lattice_B"] = infoB
    if len(linesA) < 2 or len(linesB) < 2:
        out["reason"] = f"too few lattice lines A={len(linesA)} B={len(linesB)}"
        return out
    hom = G.homography_and_distance(linesA, linesB, K, square_mm=square_mm,
                                    min_points=min_points)
    out["homography"] = hom
    if not hom.get("ok"):
        out["reason"] = hom.get("reason", "homography failed")
        return out
    d_val = float(hom["plane_distance_mm"])
    if not (10.0 <= d_val <= 400.0):
        out["reason"] = f"implausible plane distance {d_val:.0f} mm (outside 10-400)"
        out["rejected_plane_distance_mm"] = round(d_val, 3)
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
