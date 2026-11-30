"""Synthetic unit tests for tools/stage4_grid_metrology_common.py.

Pure geometry (numpy/cv2); no simulator, no EGL.  These lock down the four
properties the brief requires:

* a known plane + grid projected through a known K must round-trip to the right
  camera-to-plane distance;
* using the wrong physical pitch must fail (metric scale is anchored by the
  known 28 mm cell, not fitted);
* a missing lattice line must be detected as a gap;
* a non-orthogonal VP pair must be rejected.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import stage4_grid_metrology_common as G  # noqa: E402


def _projector(d_mm, tilt=0.18):
    """World->pixel projector for a plane z=0 viewed from height ``d_mm``."""
    K = G.camera_matrix()
    R0 = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    a = tilt
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    R = Rx @ R0
    C = np.array([0.02, -0.01, d_mm / 1000.0])        # camera centre, metres
    t = -R @ C
    n = R @ np.array([0, 0, 1.0])
    d_true = abs(n @ t) * 1000.0
    def proj(P):
        Xc = R @ np.array([P[0] / 1000.0, P[1] / 1000.0, 0.0]) + t
        if Xc[2] <= 1e-6:
            return None
        p = K @ Xc
        return p[:2] / p[2]
    return K, proj, d_true


def make_grid_image(d_mm=150.0, pitch=28.0, ncell=8, borders=True,
                    bg=120, ink=30):
    """Render a synthetic top-down view of a printed square lattice.

    ``borders`` adds the ChArUco marker borders at +/- pitch/7 inside each cell,
    reproducing the real printed face (20 mm marker in a 28 mm cell).
    """
    w, h = 640, 480
    img = np.full((h, w), bg, np.uint8)
    K, proj, d_true = _projector(d_mm)
    lo, hi = -ncell / 2 * pitch, ncell / 2 * pitch
    lines = np.arange(lo, hi + 0.1, pitch)

    def draw(P, Q):
        pp, qq = proj(P), proj(Q)
        if pp is None or qq is None:
            return
        cv2.line(img, tuple(np.round(pp).astype(int)), tuple(np.round(qq).astype(int)),
                 ink, 1, cv2.LINE_AA)

    for c in lines:
        draw([c, lo], [c, hi])
        draw([lo, c], [hi, c])
    if borders:
        m = pitch / 7.0
        for c in lines:
            for off in (m, -m):
                draw([c + off, lo + m], [c + off, hi - m])
                draw([lo + m, c + off], [hi - m, c + off])
    return img, d_true


def _dummy_cluster(pos, support=300.0):
    return G.LineCluster(rect_pos=pos, support=support, members=[0],
                         line=np.array([0.0, 1.0, 0.0]), endpoints=np.zeros((2, 2)))


def test_round_trip_distance_with_marker_margins():
    img, d_true = make_grid_image(d_mm=150.0, borders=True)
    r = G.measure_grid(img)
    assert r["ok"], r.get("reason")
    assert abs(r["plane_distance_mm"] - d_true) < 1.0, (r["plane_distance_mm"], d_true)


def test_round_trip_second_height():
    img, d_true = make_grid_image(d_mm=105.0, borders=True)
    r = G.measure_grid(img)
    assert r["ok"], r.get("reason")
    assert abs(r["plane_distance_mm"] - d_true) < 1.5, (r["plane_distance_mm"], d_true)


def test_wrong_pitch_fails():
    img, d_true = make_grid_image(d_mm=150.0, borders=True)
    good = G.measure_grid(img, square_mm=28.0)
    wrong = G.measure_grid(img, square_mm=20.0)
    assert good["ok"] and wrong["ok"]
    assert abs(good["plane_distance_mm"] - d_true) < 1.0
    # metric scale is anchored by the declared pitch; declaring 20 mm for a 28 mm
    # cell scales the distance by 20/28 and must land far from truth.
    assert abs(wrong["plane_distance_mm"] - d_true) > 20.0
    assert wrong["plane_distance_mm"] < good["plane_distance_mm"]


def test_missing_line_detected_as_gap():
    positions = [0.0, 148.0, 296.0, 444.0, 740.0, 888.0]   # index 4 (592) missing
    clusters = [_dummy_cluster(p) for p in positions]
    lines, info = G.build_lattice(clusters, pitch=148.0, phase=0.0, res_tol=5.0)
    assert info["n_gaps"] == 1
    gap = info["gaps"][0]
    assert gap["missing"] == [4]
    assert gap["from_index"] == 3 and gap["to_index"] == 5
    assert len(lines) == 6


def test_missing_line_changes_index_span_not_scale():
    full = [_dummy_cluster(i * 148.0) for i in range(6)]
    missing = [_dummy_cluster(i * 148.0) for i in (0, 1, 2, 4, 5)]
    _, info_full = G.build_lattice(full, 148.0, 0.0, 5.0)
    _, info_miss = G.build_lattice(missing, 148.0, 0.0, 5.0)
    assert info_full["n_gaps"] == 0
    assert info_miss["n_gaps"] == 1
    # the pitch is unchanged, so the metric scale is not silently doubled
    assert info_full["pitch_px"] == info_miss["pitch_px"]


def test_non_orthogonal_pair_rejected():
    K = G.camera_matrix()
    d1 = np.array([0.2, 0.1, 1.0]); d1 /= np.linalg.norm(d1)
    d2 = np.array([0.5, 0.7, 1.0]); d2 /= np.linalg.norm(d2)   # ~54 deg, not 90
    assert abs(float(d1 @ d2)) > 0.3
    v1 = K @ d1
    v2 = K @ d2
    rng = np.random.default_rng(1)

    def segs_for_vp(vp, n=10):
        vpe = vp[:2] / vp[2]
        out = []
        for _ in range(n):
            p = rng.uniform([60, 60], [580, 420])
            dirv = vpe - p
            dn = np.linalg.norm(dirv)
            if dn < 1e-6:
                continue
            dirv /= dn
            L = rng.uniform(90, 220)
            out.append([p[0], p[1], p[0] + dirv[0] * L, p[1] + dirv[1] * L])
        return np.array(out)

    segs = np.vstack([segs_for_vp(v1), segs_for_vp(v2)])
    vpA, vpB, info = G.estimate_vps(segs, K)
    assert info["status"].startswith("non_orthogonal_pair"), info
    assert vpA is None and vpB is None


def test_distort_undistort_recovers_distance():
    img, d_true = make_grid_image(d_mm=110.0, borders=True)
    K = G.camera_matrix()
    dist = np.array([-0.102251, 0.685733, 0.001112, 0.003239, 0.0])
    distorted = G.distort_image(img, K, dist)
    recovered = G.undistort_image(distorted, K, dist)
    r = G.measure_grid(recovered)
    assert r["ok"], r.get("reason")
    assert abs(r["plane_distance_mm"] - d_true) < 2.0, (r["plane_distance_mm"], d_true)
