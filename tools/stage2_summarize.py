#!/usr/bin/env python3
"""Summarize a Stage 2 bounded-handoff receipt into report-ready numbers.

Pure JSON/stdlib: no torch, no MuJoCo, no arm.  Computes per-family, per-seed
and per-cadence capture success, placement error, inference cost/latency,
fallback coverage and unsafe-action totals from a stage2_act_handoff receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rate(successes: int, total: int) -> str:
    return f"{successes}/{total} ({100.0 * successes / total:.1f}%)" if total else "0/0"


class Acc:
    def __init__(self):
        self.n = 0
        self.ok = 0
        self.err = []
        self.replans = []
        self.commands = 0
        self.inf_total = 0.0
        self.inf_max = 0.0
        self.unsafe = []
        self.contacts = 0
        self.in_window = 0
        self.fallback = 0
        self.fb_reasons = defaultdict(int)
        self.abstain = 0

    def add(self, row, *, act: bool) -> None:
        result = row[f"act_cadence_{act}"] if act else row["baseline"]
        self.n += 1
        self.ok += int(result["success"])
        self.err.append(result["placement_error_mm"])
        if not act:
            return
        self.replans.append(result["replans"])
        self.commands += result["commands"]
        self.inf_total += result["inference_s"]["total"]
        self.inf_max = max(self.inf_max, result["inference_s"]["max"] or 0.0)
        self.unsafe.extend(result["unsafe_actions"])
        self.contacts += result["contact_hits"]
        self.in_window += int(result.get("alignment_in_window", False))
        reason = result.get("fallback_reason")
        if reason:
            self.fallback += 1
            self.fb_reasons[reason] += 1
            if reason == "policy_abstain":
                self.abstain += 1

    def merge(self, other: "Acc") -> None:
        self.n += other.n
        self.ok += other.ok
        self.err.extend(other.err)
        self.replans.extend(other.replans)
        self.commands += other.commands
        self.inf_total += other.inf_total
        self.inf_max = max(self.inf_max, other.inf_max)
        self.unsafe.extend(other.unsafe)
        self.contacts += other.contacts
        self.in_window += other.in_window
        self.fallback += other.fallback
        self.abstain += other.abstain
        for reason, count in other.fb_reasons.items():
            self.fb_reasons[reason] += count

    def render(self, *, act: bool) -> dict:
        out = dict(n=self.n, success=rate(self.ok, self.n),
                   median_error_mm=round(statistics.median(self.err), 3) if self.err else None)
        if act:
            out.update(fallback=rate(self.fallback, self.n),
                       fallback_reasons=dict(self.fb_reasons), abstentions=self.abstain,
                       replan_mean=round(statistics.mean(self.replans), 2) if self.replans else None,
                       commands_total=self.commands,
                       inference_total_s=round(self.inf_total, 3),
                       inference_max_s=round(self.inf_max, 4),
                       unsafe_actions=len(self.unsafe), neighbor_contacts=self.contacts,
                       alignment_in_window=rate(self.in_window, self.n))
        return out


def summarize(report: dict) -> dict:
    rows = report["results"]
    baseline = defaultdict(Acc)     # scope, family, crowding
    act = defaultdict(Acc)          # scope, family, crowding, cadence
    for row in rows:
        family = row["case"]["bucket"].split("/")[2]
        crowding = row["case"]["bucket"].split("/")[3]
        seed = row["policy_seed"]
        baseline[("all", family, crowding)].add(row, act=0)
        baseline[("all", family, "all")].add(row, act=0)
        for cadence in (5, 30):
            act[("all", family, crowding, cadence)].add(row, act=cadence)
            act[("all", family, "all", cadence)].add(row, act=cadence)
            act[(seed, family, crowding, cadence)].add(row, act=cadence)
            act[(seed, family, "all", cadence)].add(row, act=cadence)
    return dict(schema="stage2-summary/1", cases=len(rows), seeds=report.get("seeds", []),
                seconds=report.get("seconds"),
                baseline={"/".join(str(v) for v in key): acc.render(act=False)
                          for key, acc in baseline.items()},
                act={"/".join(str(v) for v in key): acc.render(act=True)
                     for key, acc in act.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.receipt.read_text())
    summary = summarize(report)
    summary["receipt_sha256"] = sha(args.receipt)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("schema", "cases", "seeds", "seconds", "receipt_sha256")}))


if __name__ == "__main__":
    main()
