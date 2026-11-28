#!/usr/bin/env python3
"""Aggregate chunked Stage 2 receipts into one receipt (pure JSON, no sim)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chunks = [json.loads(path.read_text()) for path in args.chunks]
    rows = [row for chunk in chunks for row in chunk["results"]]
    rows.sort(key=lambda row: row["case"]["bucket"] + "/" + row["case"]["episode"])
    report = dict(schema="stage2-bounded-act-handoff/1", results=rows,
                  frozen=chunks[0]["frozen"], seeds=chunks[0]["seeds"],
                  runtime=chunks[0]["runtime"],
                  seconds=round(sum(chunk.get("seconds", 0) for chunk in chunks), 2),
                  source_sha256=chunks[0]["source_sha256"],
                  checkpoint_template=chunks[0].get("checkpoint_template", ""),
                  scope="simulation only; no physical arm or gripper commands",
                  capture_age="synchronous sim render; NOT a Pi capture-timestamp claim",
                  gate="pre-declared before evaluation; no gate tuned after results",
                  chunk_files=[str(path) for path in args.chunks])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(schema=report["schema"], cases=len(rows),
                          seconds=report["seconds"])))


if __name__ == "__main__":
    main()
