#!/usr/bin/env python3
"""List-price cost and run budget of the reference runs of Claude Opus 5 with the record.

Claude Opus 5 is not one of the seven models; it was run on the benchmarks of the suite and on the two tests after
training as a reference, because it answered the units that the Claude models declined. Tokens are the usage that
Claude Code recorded for each call. Rates are the Claude Opus 5 rows of data/model_prices.csv (Anthropic pricing
page, 29 November 2026). Cache writes are priced by their recorded split between one-hour and five-minute writes; rows
stored before the runner kept the split (24 and 25 November 2026) are priced at the one-hour rate, the rate that
Claude Code requests on a subscription (see checks/review_2026-11-29/cost/REPORT.md).

Stored answers of a completed run are read from predictions.jsonl. For a run that did not complete, they are read
from the result table of its checkpoint, which also holds answers stored after the last snapshot. Failed attempts
(output limit, usage limit, other errors) are read from the attempt table of the checkpoint and priced from their
recorded usage, with the attempts that reached the client's output limit counted apart. The cost of an incomplete run
is a lower bound: calls in flight when a run was stopped, and streams that the client retried within a call, have no
usage in the run records.

Writes data/opus5_reference_costs.csv: one row per benchmark, then totals over the completed runs of the suite (the
benchmarks of the reference numbers), the two tests after training and the incomplete runs.
"""
import os
import csv, json, sqlite3, statistics
from decimal import Decimal
from pathlib import Path

EXP = (Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1")))
MS = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2]))
MODEL = "claude-opus-5"
M = Decimal(1_000_000)
OUTPUT_LIMIT = 256_000      # Claude Code stops a response after four continuations of 64,000 output tokens


def rates():
    out = {}
    for r in csv.DictReader((MS / "data" / "model_prices.csv").open()):
        if r["model"] == MODEL and r["tier"] == "all_context":
            out[r["component"]] = Decimal(r["usd_per_unit"]) / M
    need = {"uncached_input", "cache_write", "cache_write_1h", "cache_read", "output"}
    if not need <= out.keys():
        raise SystemExit(f"Cannot proceed - Claude Opus 5 rates missing from data/model_prices.csv: {need - out.keys()}")
    return out


def cost(usage, r):
    usage = usage or {}
    write = int(usage.get("cache_creation_input_tokens") or 0)
    split = usage.get("cache_creation")
    if isinstance(split, dict):
        w1h, w5m = int(split.get("ephemeral_1h_input_tokens") or 0), int(split.get("ephemeral_5m_input_tokens") or 0)
        if w1h + w5m != write:
            raise SystemExit(f"cache-write split does not add up: {usage}")
        recorded = True
    else:
        w1h, w5m, recorded = write, 0, False
    c = (int(usage.get("input_tokens") or 0) * r["uncached_input"] + w1h * r["cache_write_1h"] + w5m * r["cache_write"]
         + int(usage.get("cache_read_input_tokens") or 0) * r["cache_read"] + int(usage.get("output_tokens") or 0) * r["output"])
    return c, recorded


def checkpoint_rows(folder):
    path = folder / "predictions.jsonl.checkpoint.sqlite3"
    if not path.is_file():
        return [], []
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        results = [json.loads(v) for v, in db.execute("SELECT row_json FROM result ORDER BY idx")]
        attempts = [json.loads(v) for v, in db.execute("SELECT row_json FROM attempt ORDER BY number")]
    return results, attempts


def main():
    r = rates()
    from paper_suite import EXPERIMENT
    manifest = json.loads((EXPERIMENT / "kept_v2_manifest.json").read_text())
    suite = manifest["main_36"]
    benches = suite + manifest["post_cutoff_2"]
    rows, per = [], {}
    for bench in benches:
        folder = EXP / "conversions" / bench / "runs" / MODEL
        if not (folder / "run.json").is_file():
            continue
        run = json.loads((folder / "run.json").read_text())
        results, attempts = checkpoint_rows(folder)
        if run.get("state") == "completed":
            calls = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines() if line.strip()]
        else:
            calls = results
        calls = [c for c in calls if c["view"] == "record"]
        failed = [a for a in attempts if a.get("error") and a.get("view") == "record"]
        at_limit = [a for a in failed if int((a.get("usage") or {}).get("output_tokens") or 0) >= OUTPUT_LIMIT]
        priced = [cost(c["usage"], r) for c in calls]
        group = ("incomplete runs" if run.get("state") != "completed" else
                 "completed runs of the suite" if bench in suite else "tests after training")
        per[bench] = dict(group=group, costs=[c for c, _ in priced], seconds=[c["seconds"] for c in calls],
                          outputs=[int((c["usage"] or {}).get("output_tokens") or 0) for c in calls],
                          failed=failed, at_limit=at_limit)
        rows.append({"benchmark": bench, "in_suite": bench in suite, "state": run.get("state"), "group": group,
                     "calls": len(calls), "declined": sum(bool(c.get("declined")) for c in calls),
                     "calls_with_recorded_cache_split": sum(rec for _, rec in priced),
                     "total_cost_usd": float(sum(c for c, _ in priced)),
                     "median_cost_usd": float(statistics.median(c for c, _ in priced)) if priced else None,
                     "median_seconds": statistics.median(per[bench]["seconds"]) if calls else None,
                     "median_output_tokens": statistics.median(per[bench]["outputs"]) if calls else None,
                     "failed_attempts": len(failed), "failed_attempts_output_limit": len(at_limit),
                     "failed_attempt_cost_usd": float(sum(cost(a.get("usage"), r)[0] for a in failed)),
                     "output_limit_attempt_cost_usd": float(sum(cost(a.get("usage"), r)[0] for a in at_limit))})
    totals = []
    for group in ("completed runs of the suite", "tests after training", "incomplete runs"):
        keys = [b for b in per if per[b]["group"] == group]
        costs = [c for b in keys for c in per[b]["costs"]]
        if not keys:
            continue
        part = [x for x in rows if x["group"] == group]
        totals.append({"benchmark": f"all {group}", "in_suite": None, "state": None, "group": group,
                       "calls": len(costs), "declined": sum(x["declined"] for x in part),
                       "calls_with_recorded_cache_split": sum(x["calls_with_recorded_cache_split"] for x in part),
                       "total_cost_usd": float(sum(costs)),
                       "median_cost_usd": float(statistics.median(costs)) if costs else None,
                       "median_seconds": statistics.median(s for b in keys for s in per[b]["seconds"]),
                       "median_output_tokens": statistics.median(o for b in keys for o in per[b]["outputs"]),
                       "failed_attempts": sum(x["failed_attempts"] for x in part),
                       "failed_attempts_output_limit": sum(x["failed_attempts_output_limit"] for x in part),
                       "failed_attempt_cost_usd": sum(x["failed_attempt_cost_usd"] for x in part),
                       "output_limit_attempt_cost_usd": sum(x["output_limit_attempt_cost_usd"] for x in part)})
    out = MS / "data" / "opus5_reference_costs.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows + totals)
    for t in totals:
        print(f"{t['benchmark']}: {t['calls']} calls, US${t['total_cost_usd']:.2f}, median per call "
              f"US${t['median_cost_usd']:.4f}; failed attempts {t['failed_attempts']} US${t['failed_attempt_cost_usd']:.2f}, "
              f"of which {t['failed_attempts_output_limit']} at the output limit US${t['output_limit_attempt_cost_usd']:.2f}")
    print(f"wrote {out.relative_to(MS)}")


if __name__ == "__main__":
    main()
