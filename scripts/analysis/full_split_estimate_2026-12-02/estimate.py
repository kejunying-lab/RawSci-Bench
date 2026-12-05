#!/usr/bin/env python3
"""How many more calls, and at what list price, to run every model on the full official test split of each benchmark.
Inputs: data/tests.csv (test_units_total, units_sampled) and data/model_costs_by_benchmark.csv (observed mean cost
and median seconds per call, with the record, per model and benchmark). Cost of a further call = the observed mean
cost per call of that model on that benchmark; no new prices are assumed."""
import csv, collections
from pathlib import Path
D = Path(__file__).resolve().parents[2] / "data"
tests = {r["test"]: r for r in csv.DictReader(open(D / "tests.csv"))}
cost = [r for r in csv.DictReader(open(D / "model_costs_by_benchmark.csv")) if r["cohort"] == "with_record" and r["in_main_suite"] == "True"]
rows = []
for r in cost:
    t = tests.get(r["benchmark"])
    if not t: continue
    total, done = int(t["test_units_total"]), int(t["units_sampled"])
    more = max(total - done, 0)
    mc = float(r["mean_cost_usd"] or 0); sec = float(r["median_seconds"] or 0)
    rows.append(dict(test=r["benchmark"], model=r["model"], units_total=total, units_done=done, more_calls=more,
                     mean_cost_usd=mc, more_cost_usd=round(more * mc, 2), median_seconds=sec, more_hours_serial=round(more * sec / 3600, 1)))
out = Path(__file__).with_name("full_split_by_model_benchmark.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def summ(cap=None):
    calls = cost_ = hours = 0.0
    for r in rows:
        m = r["more_calls"] if cap is None else max(min(r["units_total"], cap) - r["units_done"], 0)
        calls += m; cost_ += m * r["mean_cost_usd"]; hours += m * r["median_seconds"] / 3600
    return int(calls), round(cost_), round(hours)
print("benchmark-model pairs:", len(rows), "| models:", len({r['model'] for r in rows}))
for cap in (None, 10000, 2000, 1000, 500, 200):
    print(f"cap {cap or 'full split'}: more calls {summ(cap)[0]:,}  list price US${summ(cap)[1]:,}  serial call-hours {summ(cap)[2]:,}")
by = collections.defaultdict(lambda: [0, 0.0])
for r in rows: by[r["model"]][0] += r["more_calls"]; by[r["model"]][1] += r["more_cost_usd"]
for m, (c, u) in sorted(by.items()): print(f"  {m}: {c:,} calls, US${u:,.0f}")
big = sorted({(r["test"], r["units_total"]) for r in rows}, key=lambda x: -x[1])[:8]
print("largest splits:", big)
