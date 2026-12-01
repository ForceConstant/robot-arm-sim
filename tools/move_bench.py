#!/usr/bin/env python3
"""#33: time the same small set of real moves, twice each, and print the split.

Used as the A/B for any change to the move path: it reports wall time per move
and the landing error, so a latency win that costs accuracy is visible in the
same table as the win.

    .venv/bin/python tools/move_bench.py --reps 2
"""
from __future__ import annotations

import argparse, json, pathlib, statistics as st, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN = (ROOT / "live" / "bridge_token.txt").read_text().strip()
LIVE = "http://127.0.0.1:8080"


def post(path: str, body: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(LIVE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "X-Bridge-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def state() -> dict:
    req = urllib.request.Request(LIVE + "/state", headers={"X-Bridge-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())["bridge"]["joints"]


def one(joints: dict, label: str) -> dict:
    t0 = time.perf_counter()
    r = post("/move", {"mode": "joint", "joints": joints})
    wall = time.perf_counter() - t0
    t = r.get("timing_s") or {}
    legs = t.get("legs") or []
    return {"label": label, "wall_s": round(wall, 2),
            "server_s": t.get("move_total"),
            "legs": [{"role": l.get("role"), "ticks": l.get("ticks"),
                      "total": l.get("total"), "settle_ticks": l.get("settle_ticks")}
                     for l in legs],
            "error_deg": r.get("error_deg"), "needed_deg": r.get("needed_deg")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    # Generated receipts go to tmp, never into the tracked tree (cleanup plan §5).
    ap.add_argument("--out", default=str(
        pathlib.Path(tempfile.gettempdir()) / "robot-arm-sim" / "move_bench.json"))
    args = ap.parse_args()

    rows = []
    post("/home", {})
    base_e = state()["elbow_flex"]
    base_p = state()["shoulder_pan"]

    def park():
        """Return to the base pose WITHOUT measuring it.

        The first version left the arm where the previous move put it, so
        "elbow +3 #2" commanded the same absolute target as #1 and measured a
        no-op.  Every measured move now starts from the same base.
        """
        post("/move", {"mode": "joint", "joints": {"elbow_flex": base_e,
                                                   "shoulder_pan": base_p}})

    moves = [("elbow +3", {"elbow_flex": base_e + 3}),
             ("elbow +15", {"elbow_flex": base_e + 15}),
             ("elbow -15", {"elbow_flex": base_e - 15}),
             ("pan +10", {"shoulder_pan": base_p + 10}),
             ("pan -10", {"shoulder_pan": base_p - 10})]
    for rep in range(args.reps):
        for label, joints in moves:
            park()
            rows.append(one(joints, f"{label} #{rep+1}"))
    post("/home", {})

    for r in rows:
        print(f"  {r['label']:16s} wall {r['wall_s']:5.2f}s  "
              f"legs {[(l['role'], l['ticks'], l['settle_ticks']) for l in r['legs']]}  "
              f"err {r['error_deg']}")
    by = {}
    for r in rows:
        by.setdefault(r["label"].split(" #")[0], []).append(r["wall_s"])
    print(f"\n{'move':16s} {'median wall':>12s}")
    for k, v in by.items():
        print(f"{k:16s} {st.median(v):>12.2f}s")
    overall = st.median([r["wall_s"] for r in rows])
    print(f"{'overall median':16s} {overall:>12.2f}s")
    Path(args.out).write_text(json.dumps({"reps": args.reps, "rows": rows,
                                          "median_wall_s": overall}, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
