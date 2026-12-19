#!/usr/bin/env python3
"""Task 61 — fit a camera-frame aim ray to the dual-laser midpoint observations.

Each observation's camera-frame point is the average of the two laser spots in
board mm (through the same-frame PnP plane) transformed back to the camera.
The model is one fixed line: the tool-axis camera ray with 2 lateral-origin and
2 direction perturbations.  Writes the tool-frame ray for live/aim_ray.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live")]
CFG = json.loads((ROOT / "live/live_config.json").read_text())
CAL = json.loads((ROOT / CFG["calibration"]).read_text())
CIT = np.asarray(CAL["camera_in_tool"], float)
GL = np.diag([1.0, -1.0, -1.0])
POS = CIT[:3, 3]
RCV = GL @ CIT[:3, :3].T               # tool -> OpenCV camera
D0 = RCV @ np.array([0.0, 0.0, -1.0])
O0 = -RCV @ POS
E1 = np.array([1.0, 0.0, 0.0])
E1 = E1 - D0 * float(E1 @ D0)
E1 /= np.linalg.norm(E1)
E2 = np.cross(D0, E1)


def line(p):
    d = D0 + p[2] * E1 + p[3] * E2
    d = d / np.linalg.norm(d)
    o = O0 + p[0] * E1 + p[1] * E2
    return o, d


def perp_residuals(p, obs):
    o, d = line(p)
    return np.array([float(np.linalg.norm(np.cross(x["P"] - o, d))) for x in obs])


def board_residuals(p, obs):
    out = []
    for x in obs:
        R = cv2.Rodrigues(np.asarray(x["rvec"], float))[0]
        t = np.asarray(x["tvec"], float)
        o, d = line(p)
        n = R[:, 2]
        s = float(n @ (t - o)) / float(n @ d)
        Q = o + s * d
        b = (R.T @ (Q - t)) * 1000.0
        out.append(b[:2] - x["board_mm"])
    return out


def old_ray_params(ray):
    """Express an existing tool-frame aim ray in this fit parameterisation."""
    Ot = np.asarray(ray["origin_tool_mm"], float) / 1000.0
    dt = np.asarray(ray["direction_tool"], float)
    dt /= np.linalg.norm(dt)
    # tool -> camera
    Oc = RCV @ (Ot - POS)
    dc = RCV @ dt
    # decompose relative to D0
    p = np.zeros(4)
    p[0] = float((Oc - O0) @ E1)
    p[1] = float((Oc - O0) @ E2)
    p[2] = float((dc @ E1) / (dc @ D0))
    p[3] = float((dc @ E2) / (dc @ D0))
    # direction p effect is on unnormalised D0+p2E1+p3E2 with p2/p3 as offsets
    # Solve exactly: dc = lambda*(D0+p2E1+p3E2)
    p[2] = float((dc @ E1) / (dc @ D0))
    p[3] = float((dc @ E2) / (dc @ D0))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=ROOT / "reports/task61_aim_calib_20261219.json")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "reports/task61_dual_laser_aim_fit_20261219.json")
    ap.add_argument("--write-ray", type=Path, default=None,
                    help="write candidate aim_ray JSON to this path")
    args = ap.parse_args()
    data = json.loads(args.data.read_text())
    obs = []
    for e in data.get("entries", []):
        p = e.get("pnp")
        if not p:
            continue
        obs.append({
            "tag": e["tag"], "square": e.get("square"),
            "P": np.asarray(p["P_mid_m"], float),
            "board_mm": np.asarray(p["board_midpoint_mm"], float)[:2],
            "rvec": p["rvec"], "tvec": p["tvec"],
            "rms_px": p.get("rms_px"),
            "marker_ids": e.get("marker_ids"),
            "centers_px": e["detection"]["centers_px"],
            "midpoint_px": e["midpoint_px"],
        })
    if len(obs) < 4:
        print("need >=4 PnP observations; have", len(obs))
        return 1
    old_path = ROOT / "live/aim_ray.json"
    old = json.loads(old_path.read_text()) if old_path.exists() else None
    oldp = old_ray_params(old) if old else None

    sol = least_squares(lambda p: perp_residuals(p, obs), np.zeros(4),
                        method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    p = sol.x
    rv_new = perp_residuals(p, obs) * 1000.0
    bv_new = board_residuals(p, obs)
    O, D = line(p)
    Ot = RCV.T @ O + POS
    dt = RCV.T @ D
    angle = float(np.degrees(np.arccos(np.clip(D0 @ D, -1.0, 1.0))))
    report = {
        "schema": "task61-aim-ray-fit/1",
        "n_obs": len(obs),
        "observations": [
            {"tag": o["tag"], "board_mm": o["board_mm"].round(3).tolist(),
             "markers": o["marker_ids"], "pnp_rms_px": o["rms_px"]}
            for o in obs],
        "params_camera": [float(v) for v in p],
        "offsets_mm": (p[:2] * 1000.0).round(2).tolist(),
        "tilt_deg": round(angle, 2),
        "perp_residuals_mm": rv_new.round(2).tolist(),
        "perp_rms_mm": round(float(np.sqrt(np.mean(rv_new ** 2))), 2),
        "board_residuals_mm": [b.round(2).tolist() for b in bv_new],
        "board_residual_norms_mm": [round(float(np.linalg.norm(b)), 2)
                                    for b in bv_new],
        "origin_tool_mm": (Ot * 1000.0).round(3).tolist(),
        "direction_tool": (dt / np.linalg.norm(dt)).round(5).tolist(),
    }
    if oldp is not None:
        rv_old = perp_residuals(oldp, obs) * 1000.0
        bv_old = board_residuals(oldp, obs)
        report["old_ray"] = {
            "perp_residuals_mm": rv_old.round(2).tolist(),
            "perp_rms_mm": round(float(np.sqrt(np.mean(rv_old ** 2))), 2),
            "board_residuals_mm": [b.round(2).tolist() for b in bv_old],
            "board_residual_norms_mm": [round(float(np.linalg.norm(b)), 2)
                                        for b in bv_old],
        }
    if len(obs) > 4:
        loo = []
        for i, o in enumerate(obs):
            tr = obs[:i] + obs[i + 1:]
            s_ = least_squares(lambda q: perp_residuals(q, tr), np.zeros(4),
                               method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14)
            loo.append({"tag": o["tag"],
                        "perp_mm": round(float(np.linalg.norm(
                            np.cross(o["P"] - line(s_.x)[0], line(s_.x)[1]))
                            * 1000.0), 2),
                        "board_mm": board_residuals(s_.x, [o])[0].round(2).tolist()})
        report["loo"] = loo
    if len(obs) == 4:
        report["loo"] = "skipped: 3 points < 4 parameters"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "n_obs", "offsets_mm", "tilt_deg", "perp_residuals_mm", "perp_rms_mm",
        "board_residual_norms_mm", "origin_tool_mm", "direction_tool")},
        indent=2))
    if "old_ray" in report:
        print("old ray:", json.dumps(report["old_ray"], indent=2))
    if args.write_ray is not None:
        ray = {
            "schema": "aim-ray/1",
            "date": "2026-12-19",
            "source": "reports/task61_dual_laser_aim_fit_20261219.json",
            "method": ("Least-squares fit of one fixed camera-frame line to the "
                       "dual finger-laser midpoint at "
                       f"{len(obs)} poses (midpoint averaged in board mm; 2 "
                       "lateral + 2 direction dof). Perp residual RMS "
                       f"{report['perp_rms_mm']} mm; board-plane residuals "
                       f"{report['board_residual_norms_mm']} mm. Replaces the "
                       "2026-12-16 single-laser fit."),
            "origin_tool_mm": report["origin_tool_mm"],
            "direction_tool": report["direction_tool"],
        }
        args.write_ray.write_text(json.dumps(ray, indent=2) + "\n")
        print("wrote", args.write_ray)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
