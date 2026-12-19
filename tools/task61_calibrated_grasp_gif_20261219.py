#!/usr/bin/env python3
"""Calibrated-aim open-jaw grasp of the pawn on e6, recorded from /stream.

The live aim ray (live/aim_ray.json, dual-laser calibration) is used to bring
the aim point to the e6 square centre while the jaws are open; the arm then
descends to the pawn, closes the jaws slowly, and lifts.  Every translational
leg is dry-run + phase2 clearance checked; roll branch, mode and fault are
checked after each leg.  The console /stream is recorded in a background thread
with its overlay (POST /aim supplies the target label).

Run on the BC-250:
  ROBOT_GRIPPER=cad_parallel ROBOT_GRIPPER_ASSETS=$PWD/.private/gripper-assets-5y \
  .venv/bin/python tools/task61_calibrated_grasp_gif_20261219.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/brian/robot-arm-sim")
sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tools")]
_spec = importlib.util.spec_from_file_location(
    "t50", ROOT / "tools/task50_irl_20261208.py")
t50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t50)
C = "http://127.0.0.1:8081"
t50.CONSOLE = C
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")
TARGET = (14.0, 42.0)          # e6 centre, board mm
Z_GRASP = 15.0
JAW_OPEN = 64.0
JAW_CLOSE = 13.0
PAWN = "pawn@e6"


def get(path, timeout=12.0):
    with urllib.request.urlopen(C + path, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def post(path, body, timeout=90.0):
    req = urllib.request.Request(
        C + path, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "detail": e.read().decode()[:500]}


def bridge():
    return get("/state").get("bridge") or {}


def pose():
    return get("/pose")


def tip():
    return [float(v) for v in pose()["tip_mm"]]


def joints():
    b = bridge()
    return [float(b["joints"][n]) for n in JOINTS]


class Recorder:
    """Separate-process capture of the console's annotated MJPEG stream."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.frames_dir = out_dir / "stream_frames"
        self.manifest = out_dir / "stream_manifest.json"
        self.stop_file = out_dir / "stream.stop"
        self.proc = None
        self.error = None

    def start(self):
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        if self.stop_file.exists():
            self.stop_file.unlink()
        cmd = [str(ROOT / ".venv/bin/python"),
               str(ROOT / "tools/stream_capture_child.py"),
               "--console", C,
               "--frames-dir", str(self.frames_dir),
               "--manifest", str(self.manifest),
               "--stop-file", str(self.stop_file)]
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT))
        for _ in range(30):
            if self.manifest.exists() or len(list(self.frames_dir.glob("f*.jpg"))) >= 2:
                break
            time.sleep(0.2)

    def stop_rec(self, mp4: Path):
        self.stop_file.write_text("stop\n")
        if self.proc is not None:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.error = "recorder child did not stop"
        info = {"frames": 0, "fps": 4.0, "elapsed_s": 0.0}
        if self.manifest.exists():
            try:
                info.update(json.loads(self.manifest.read_text()))
            except Exception as exc:                  # noqa: BLE001
                self.error = f"manifest: {exc}"
        n = int(info.get("frames", 0))
        fps = float(info.get("fps", 4.0) or 4.0)
        if n:
            first = cv2.imread(str(self.frames_dir / "f00000.jpg"))
            h, w = first.shape[:2]
            mp4.parent.mkdir(parents=True, exist_ok=True)
            wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (w, h))
            for i in range(n):
                fr = cv2.imread(str(self.frames_dir / f"f{i:05d}.jpg"))
                if fr is not None:
                    wr.write(fr)
            wr.release()
        info.update({"mp4": str(mp4), "error": self.error})
        return info


def clearance_or_abort(start, target, label, min_path_z=None):
    ok, text = t50.clearance(start, target)
    last = text.splitlines()[-1] if text else "(no clearance output)"
    print(f"  clearance: {last}", flush=True)
    if ok != 0:
        raise RuntimeError(f"clearance check failed for {label}: {last}")
    if min_path_z is not None:
        import re
        m = re.search(r"min z\s+(-?\d+(?:\.\d+)?)", text)
        if m is None:
            raise RuntimeError(f"no path min z for {label}")
        if float(m.group(1)) < float(min_path_z):
            raise RuntimeError(
                f"path min z {float(m.group(1)):.1f} < {min_path_z} for {label}")
    return last


def move_leg(body, label, *, min_path_z=None, clearance=True):
    b = bridge()
    if b.get("mode") != "REMOTE" or b.get("fault"):
        raise RuntimeError(f"bridge not ready: {b.get('mode')} fault={b.get('fault')}")
    body = dict(body)
    if clearance:
        dry = post("/move", {**body, "dry_run": True}, timeout=35)
        if dry.get("http_error"):
            raise RuntimeError(f"dry-run refused {label}: {dry.get('detail')}")
        target = dry.get("target_joints")
        if not target:
            raise RuntimeError(f"no target joints for {label}: {json.dumps(dry)[:300]}")
        start = joints()
        clearance_or_abort(start, [float(target[n]) for n in JOINTS],
                           label, min_path_z=min_path_z)
    r = post("/move", body, timeout=90)
    if r.get("http_error"):
        raise RuntimeError(f"move refused {label}: {r.get('detail')}")
    time.sleep(0.8)
    b2 = bridge()
    if b2.get("fault") or b2.get("mode") != "REMOTE":
        raise RuntimeError(f"post-move guard failed {label}: "
                           f"mode={b2.get('mode')} fault={b2.get('fault')}")
    p = pose()
    print(f"  -> tip {p['tip_mm']} roll {p['joints_deg']['wrist_roll']:.2f} "
          f"jaw {p['joints_deg']['gripper']:.2f}", flush=True)
    return r


def aim_to(target=TARGET, tol=2.0, max_steps=5):
    """One calibrated aim_point iteration at a time, each clearance-checked."""
    for i in range(max_steps):
        ap = get("/aim-point")
        ab = ap.get("aim_board_mm")
        err = (math.hypot(float(target[0]) - float(ab[0]),
                          float(target[1]) - float(ab[1]))
               if ab is not None else None)
        print(f"AIM check {i}: board={ab} err={err} ok={ap.get('ok')} "
              f"ray={ap.get('aim_ray')} frame={ap.get('frame_source')}", flush=True)
        if err is not None and err <= tol and ap.get("ok"):
            return ap
        body = {"mode": "aim_point", "x_mm": float(target[0]),
                "y_mm": float(target[1]), "tolerance_mm": float(tol),
                "iterations": 1, "roll_lock": True}
        dry = post("/move", {**body, "dry_run": True}, timeout=35)
        if dry.get("http_error"):
            raise RuntimeError(f"aim_point dry-run refused: {dry.get('detail')}")
        steps = dry.get("steps") or []
        if not steps or not steps[0].get("target_joints"):
            raise RuntimeError(f"aim_point dry-run gave no step: {json.dumps(dry)[:400]}")
        target_j = [float(steps[0]["target_joints"][n]) for n in JOINTS]
        start = joints()
        clearance_or_abort(start, target_j, f"aim_point {i}")
        roll0 = start[4]
        r = post("/move", body, timeout=90)
        if r.get("http_error"):
            raise RuntimeError(f"aim_point refused: {r.get('detail')}")
        print(f"  aim step {i}: final {r.get('final_aim_mm')} "
              f"err {r.get('final_error_mm')} mm stalled={r.get('stalled')} "
              f"iters={r.get('iterations')}", flush=True)
        time.sleep(0.9)
        st = bridge()
        if st.get("fault") or st.get("mode") != "REMOTE":
            raise RuntimeError("post-aim guard failed")
        if abs(float(st["joints"]["wrist_roll"]) - roll0) > 3.0:
            raise RuntimeError("roll branch changed during aim_point")
    ap = get("/aim-point")
    return ap


def rel_to(z, label, floor):
    cur = tip()
    dz = round(float(z) - float(cur[2]), 2)
    body = {"mode": "rel", "dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": dz,
            "tolerance_mm": 1.5, "max_dz_frac": 1.8,
            "min_tip_z_mm": float(floor)}
    print(f"\n[leg] {label}: rel dz {dz:+.2f} -> tip z {z:g}", flush=True)
    return move_leg(body, label, min_path_z=floor - 2.0)


def jaw(v, label, *, check=True):
    print(f"\n[jaw] {label}: -> {v:.1f}", flush=True)
    r = post("/move", {"mode": "joint", "jaw": float(v)}, timeout=60)
    if check and r.get("http_error"):
        print(f"  jaw command returned {r.get('detail')}", flush=True)
    time.sleep(0.45)
    try:
        print(f"  measured jaw {bridge()['joints']['gripper']:.2f}", flush=True)
    except Exception:
        pass
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "reports/task61_grasp_e6_20261219")
    ap.add_argument("--dry-plan", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"schema": "task61-grasp/1", "target_mm": list(TARGET),
           "z_grasp_mm": Z_GRASP, "jaw_open": JAW_OPEN, "jaw_close": JAW_CLOSE,
           "events": []}

    def save_log():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "grasp_log.json").write_text(json.dumps(log, indent=2) + "\n")
    b = bridge()
    print("START", {k: b.get(k) for k in ("mode", "fault", "error")},
          "jaw", b["joints"].get("gripper"), "tip", tip(), flush=True)
    if b.get("mode") != "REMOTE" or b.get("fault"):
        print("ABORT: bridge not ready")
        return 1

    # Home first (stored recovery pose).  This is a no-op if already home.
    hp = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "tools/home_arm.py"),
         "--reason", "task61 calibrated grasp"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    print((hp.stdout + hp.stderr).strip()[-500:], flush=True)
    if hp.returncode != 0:
        print("ABORT: home check failed")
        return 1
    log["start_tip"] = tip()
    log["start_joints"] = dict(zip(JOINTS, joints()))

    # Mark the target on the console overlay before recording starts.
    print("POST /aim", TARGET, flush=True)
    post("/aim", {"x_mm": TARGET[0], "y_mm": TARGET[1], "z_mm": Z_GRASP,
                  "label": PAWN})

    # Open the jaws from the carried 39.3 to the open command for a pawn.
    jaw(JAW_OPEN, "open jaws")
    log["events"].append({"event": "open", "jaw": JAW_OPEN})
    save_log()

    rec = Recorder(out_dir)
    rec.start()
    time.sleep(1.0)
    mp4 = out_dir / "grasp_e6.mp4"
    try:
        # 1) Put the calibrated aim point on e6 at the current high pose.
        # The 4-marker frame here is the trustworthy one; do NOT re-run
        # aim_point lower where fewer markers give a shifted board frame.
        ap_high = aim_to(TARGET, tol=2.0, max_steps=8)
        p0 = pose()
        ab = ap_high.get("aim_board_mm")
        aim_err = (math.hypot(TARGET[0] - float(ab[0]),
                              TARGET[1] - float(ab[1]))
                   if ab is not None else float("inf"))
        print("after high aim", p0["tip_mm"], p0["joints_deg"],
              "aim", ab, "err", round(aim_err, 2), flush=True)
        log["aim_high"] = {"tip": p0["tip_mm"], "joints": p0["joints_deg"],
                           "aim_board_mm": ab, "error_mm": round(aim_err, 2)}
        log["events"].append({"event": "aim_high", "tip": p0["tip_mm"]})
        save_log()
        if aim_err > 2.5:
            raise RuntimeError(f"high aim did not converge: {aim_err:.2f} mm")

        # 2) Descend in the column with ABSOLUTE xyz targets, holding the
        # tip x/y that put the calibrated aim on e6.  (The earlier run used
        # rel legs and then a low-height aim_point; both let the aim drift
        # 3-11 mm away from e6.)
        hold_x = round(float(p0["tip_mm"][0]), 2)
        hold_y = round(float(p0["tip_mm"][1]), 2)
        for z, floor in ((60.0, 35.0), (40.0, 28.0), (28.0, 20.0),
                         (20.0, 14.0), (Z_GRASP, 10.0)):
            label = f"descend xyz z{z:g}"
            print(f"\n[leg] {label}: ({hold_x}, {hold_y}, {z})", flush=True)
            move_leg({"mode": "xyz", "x_mm": hold_x, "y_mm": hold_y,
                      "z_mm": z, "tolerance_mm": 3.0,
                      "min_tip_z_mm": max(10.0, floor)},
                     label, min_path_z=floor - 2.0)
            log.setdefault("descent", []).append({"z": z, "tip": tip()})
            save_log()
        p1 = pose()
        ap1 = get("/aim-point")
        print("at grasp z:", p1["tip_mm"], "aim", ap1.get("aim_board_mm"),
              "frame", ap1.get("frame_source"), flush=True)
        log["at_grasp"] = {"tip": p1["tip_mm"], "joints": p1["joints_deg"],
                           "aim_board_mm": ap1.get("aim_board_mm"),
                           "aim_pixel": ap1.get("aim_pixel"),
                           "frame_source": ap1.get("frame_source"),
                           "frame_meas_age_s": ap1.get("frame_meas_age_s")}
        log["events"].append({"event": "at_grasp", "tip": p1["tip_mm"]})
        save_log()

        # 5) Slow close, so the stream shows the grasp moment.
        print("\nSLOW CLOSE", flush=True)
        close_log = []
        for jv in np.linspace(JAW_OPEN, JAW_CLOSE, 11):
            r = jaw(float(jv), f"close {jv:.1f}", check=False)
            close_log.append({"cmd": round(float(jv), 2),
                              "err": None if not r.get("http_error")
                              else r.get("detail")})
        time.sleep(0.8)
        log["close"] = close_log
        log["jaw_after_close"] = bridge()["joints"]["gripper"]
        print("jaw after close", log["jaw_after_close"], flush=True)
        log["events"].append({"event": "close"})
        save_log()

        # 6) Lift in three vertical legs (absolute xyz keeps xy steady).
        for z, floor in ((30.0, 12.0), (45.0, 12.0), (60.0, 12.0)):
            label = f"lift xyz z{z:g}"
            print(f"\n[leg] {label}: ({hold_x}, {hold_y}, {z})", flush=True)
            move_leg({"mode": "xyz", "x_mm": hold_x, "y_mm": hold_y,
                      "z_mm": z, "tolerance_mm": 3.0,
                      "min_tip_z_mm": 10.0}, label, min_path_z=10.0)
            log.setdefault("lift", []).append({"z": z, "tip": tip()})
            save_log()
        p2 = pose()
        log["lifted"] = {"tip": p2["tip_mm"], "joints": p2["joints_deg"]}
        log["events"].append({"event": "lifted", "tip": p2["tip_mm"]})
        print("LIFTED", p2["tip_mm"], p2["joints_deg"], flush=True)
        save_log()
    except Exception as exc:                          # noqa: BLE001
        log["error"] = f"{type(exc).__name__}: {exc}"
        print("ABORT:", log["error"], flush=True)
        try:
            log["abort_tip"] = tip()
            log["abort_joints"] = bridge().get("joints")
        except Exception:
            pass
        save_log()
    finally:
        info = rec.stop_rec(mp4)
        log["recording"] = info
        print("RECORDING", info, flush=True)
        # An occupancy check after the lift: marker 27 sits on e6.
        try:
            if not log.get("error"):
                time.sleep(0.4)
                cap = post("/capture-view", {"label": "post_grasp_e6"}, timeout=25)
                ids = [int(m["id"]) for m in cap.get("markers") or []]
                log["post_capture"] = {"name": cap.get("name"), "markers": ids,
                                       "marker_27_present": 27 in ids,
                                       "marker_27_means_e6_empty": 27 in ids}
                print("POST CAPTURE", log["post_capture"], flush=True)
        except Exception as exc:
            print("post capture failed:", exc, flush=True)
        log["final"] = {"tip": tip(), "joints": bridge().get("joints"),
                        "mode": bridge().get("mode"), "fault": bridge().get("fault"),
                        "error": bridge().get("error")}
        save_log()
        print("LOG", out_dir / "grasp_log.json", flush=True)
    return 0 if not log.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
