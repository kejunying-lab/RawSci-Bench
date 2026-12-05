#!/usr/bin/env python3
"""Experiment 1 analysis: zero-shot scores across model generations and the effect of worked examples.

Reads the rawbench export of exp1/conversions (scores computed by rawbench from the stored
answers; nothing is simulated) and the earlier runs in conversions/ for the same tests.
Writes exp1/results.json and prints the tables.

Two normalised measures per test and model:
  position = (score - floor) / (specialist - floor)   defined when the specialist differs from the floor by 5% or more
  skill    = (score - floor) / (best - floor)         best is the metric's optimum
A test counts as above the baseline when the bootstrap interval of the score excludes the floor.
"""
import json, math, os, statistics, subprocess, sys
from pathlib import Path

X = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
W = X.parent
os.environ["RAWBENCH_WORK"] = str(W)
MANIFEST = json.loads((X / "kept_v2_manifest.json").read_text()) if (X / "kept_v2_manifest.json").is_file() else None
MAIN_SET = set(MANIFEST["main_36"]) if MANIFEST else None
DROPPED_SET = set(MANIFEST["dropped_redundant_24"]) if MANIFEST else set()
LADDERS = {"Claude Opus": ["claude-opus-4-5", "claude-opus-5", "claude-opus-5-5"],
           "GPT Sol": ["gpt-5.6-sol", "gpt-6-sol", "gpt-6.2-sol"],
           "Gemini": ["gemini-4-neon"]}
NEWEST = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
SHOTS = "-k8"
PROSPECTIVE = {"w4-neon-prospective", "w4-tu-continuation", "w7-protein-post-contacts"}  # reported on their own


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial CI without scipy."""
    if n <= 0:
        return (None, None)
    def binom_cdf(x, n_, p):
        total = 0.0
        for i in range(0, x + 1):
            total += math.comb(n_, i) * (p ** i) * ((1.0 - p) ** (n_ - i))
        return total

    def solve(target_fn):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if target_fn(mid):
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    lower = 0.0 if k == 0 else solve(lambda p: (1.0 - binom_cdf(k - 1, n, p)) >= alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) <= alpha / 2)
    return (lower, upper)


def export(root, out):
    return {c['id']: c for c in json.loads(out.read_text())['conversions']}


# Strongest published specialist on the same split and metric (literature scan of 24 November 2026); replaces the
# specialist recorded at conversion for every test listed.
STRONGEST = json.loads((X / "specialists_strongest.json").read_text())["tests"]


def answered(view):
    """A view scored from stored answers; a view with no answers is scored as all-missing and is not a result."""
    return bool(view) and bool(view.get("answered") or view.get("rejected"))


def bars(c, folder):
    direction = c["metric"]["direction"]
    best = c["metric"].get("best", 1.0 if direction == "higher" else 0.0)
    floor = (c["bars"].get("floor") or {}).get("score")
    if floor is None:
        checks = json.loads((folder / "checks.json").read_text())
        floor = (checks.get("floor") or {}).get("score")
    spec = (c["bars"].get("specialist") or {}).get("score")
    base_id = c["id"][:-len(SHOTS)] if c["id"].endswith(SHOTS) else c["id"]
    if base_id in STRONGEST:
        spec = STRONGEST[base_id]["score"]
    return direction, best, floor, spec


def measures(view, direction, best, floor, spec, *, metric_name=""):
    if not view or view.get("value") is None or not view.get("units"):
        return None
    v, (lo, hi) = view["value"], view["interval"] or (None, None)
    n = view["units"]
    exact_lo = exact_hi = None
    # Exact Clopper-Pearson CI for proportion/accuracy metrics (fixes degenerate [1, 1] / [0, 0] bootstrap intervals).
    mlow = (metric_name or "").lower()
    if any(k in mlow for k in ("accuracy", "pass rate", "top-1", "isomorphism")) and "balanced" not in mlow and 0.0 <= v <= 1.0:
        k_est = round(v * n)
        if abs(k_est / n - v) < 1e-6:
            exact_lo, exact_hi = clopper_pearson(k_est, n)
    out = {"score": v, "lo": lo, "hi": hi, "exact_lo": exact_lo, "exact_hi": exact_hi,
           "units": n, "answered": view.get("answered"), "parsed": view.get("parsed"),
           "parse_coverage": view.get("parse_coverage"),
           "unparseable": view.get("unparseable", 0), "rejected": view.get("rejected", 0),
           "tool_flagged": view.get("tool_flagged", 0), "position": None, "skill": None, "above_floor": None}
    if floor is not None:
        if best != floor:
            out["skill"] = (v - floor) / (best - floor)
        # Use exact lower/upper bound when bootstrap degenerates on a proportion at 0 or 1.
        eff_lo = exact_lo if (exact_lo is not None and lo is not None and lo == hi) else lo
        eff_hi = exact_hi if (exact_hi is not None and lo is not None and lo == hi) else hi
        if eff_lo is not None:
            out["above_floor"] = (eff_lo > floor) if direction == "higher" else (eff_hi < floor)
        if spec is not None and abs(spec - floor) >= 0.05 * max(abs(floor), abs(spec), 1e-12):
            out["position"] = (v - floor) / (spec - floor)
    return out


def main():
    new = export(X / "conversions", X / "export.json")
    old = export(W / "conversions", X / "export_earlier.json")
    rem = export(X / "removed" / "conversions", X / "export_removed.json") if (X / "removed" / "conversions").is_dir() else {}
    tests = {}
    dropped_tests = {}
    for cid, c in sorted(new.items()):
        if cid in PROSPECTIVE:
            continue
        base = cid[:-len(SHOTS)] if cid.endswith(SHOTS) else cid
        is_dropped = MAIN_SET is not None and base not in MAIN_SET
        target_dict = dropped_tests if is_dropped else tests
        direction, best, floor, spec = bars(c, X / "conversions" / cid)
        mname = c["metric"].get("name") or c["metric"]["id"]
        entry = target_dict.setdefault(base, {"title": new.get(base, c)["title"], "domain": c["domain"], "record_type": c["record_type"],
                                              "operation": c["question"], "metric": mname,
                                              "direction": direction, "best": best, "floor": floor, "specialist": spec,
                                              "zero": {}, "removed": {}, "shots": {}, "earlier": {}})
        for model, s in (c.get("scores") or {}).items():
            views = s.get("views", {})
            m = measures(views.get("record"), direction, best, floor, spec, metric_name=mname)
            if m and s.get("state") == "completed":
                entry["shots" if cid.endswith(SHOTS) else "zero"][model] = m
            if not cid.endswith(SHOTS) and s.get("state") == "completed" and answered(views.get("metadata")):
                r = measures(views.get("metadata"), direction, best, floor, spec, metric_name=mname)
                if r:
                    entry["removed"][model] = r
        if base in rem and not cid.endswith(SHOTS):  # record-removed view run in a copy of the conversion
            for model, s in (rem[base].get("scores") or {}).items():
                mv = (s.get("views") or {}).get("metadata")
                r = measures(mv, direction, best, floor, spec, metric_name=mname) if answered(mv) else None
                if r and s.get("state") == "completed" and model not in entry["removed"]:
                    entry["removed"][model] = r
        if base in old and not cid.endswith(SHOTS):
            for model, s in (old[base].get("scores") or {}).items():
                views = s.get("views", {})
                m = measures(views.get("record"), direction, best, floor, spec, metric_name=mname)
                if m and m["units"] >= 20:
                    entry["earlier"][model] = m
                r = measures(views.get("metadata"), direction, best, floor, spec, metric_name=mname) if answered(views.get("metadata")) else None
                if r and r["units"] >= 20 and model not in entry["removed"]:
                    entry["removed"][model] = r
    if dropped_tests:
        (X / "results_dropped_23.json").write_text(json.dumps({"tests": dropped_tests}, indent=1) + "\n")

    def med(values):
        values = [v for v in values if v is not None]
        return (round(statistics.median(values), 3), len(values)) if values else (None, 0)

    summary = {"models": {}, "ladders": {}, "shots": {}, "context": {}}
    models = sorted({m for t in tests.values() for m in t["zero"]})
    for model in models:
        rows = [t["zero"][model] for t in tests.values() if model in t["zero"]]
        summary["models"][model] = {
            "tests": len(rows), "above_floor": sum(r["above_floor"] is True for r in rows),
            "floor_defined": sum(r["above_floor"] is not None for r in rows),
            "median_skill": med(r["skill"] for r in rows), "median_position": med(r["position"] for r in rows),
            "reach_specialist": sum(r["position"] is not None and r["position"] >= 1 for r in rows),
            "position_defined": sum(r["position"] is not None for r in rows),
            "unparseable": sum(r["unparseable"] for r in rows), "tool_flagged": sum(r["tool_flagged"] for r in rows)}
    for family, ladder in LADDERS.items():
        common = [cid for cid, t in tests.items() if all(m in t["zero"] for m in ladder)]
        steps = []
        for older, newer in zip(ladder, ladder[1:]):
            better = worse = 0
            for cid in common:
                a, b = tests[cid]["zero"][older]["skill"], tests[cid]["zero"][newer]["skill"]
                if a is None or b is None or a == b:
                    continue
                better += b > a
                worse += b < a
            steps.append({"from": older, "to": newer, "tests_better": better, "tests_worse": worse})
        first_last = None
        if len(ladder) > 1:
            better = worse = 0
            for cid in common:
                a, b = tests[cid]["zero"][ladder[0]]["skill"], tests[cid]["zero"][ladder[-1]]["skill"]
                if a is None or b is None or a == b:
                    continue
                better += b > a
                worse += b < a
            first_last = {"tests_better": better, "tests_worse": worse}
        summary["ladders"][family] = {
            "models": ladder, "common_tests": len(common),
            "median_skill": {m: med(tests[c]["zero"][m]["skill"] for c in common) for m in ladder},
            "median_position": {m: med(tests[c]["zero"][m]["position"] for c in common) for m in ladder},
            "above_floor": {m: sum(tests[c]["zero"][m]["above_floor"] is True for c in common) for m in ladder},
            "steps": steps, "oldest_to_newest": first_last}
    for model in NEWEST:
        pairs = [(cid, t["zero"][model], t["shots"][model]) for cid, t in tests.items() if model in t["zero"] and model in t["shots"]]
        better = sum(s["skill"] is not None and z["skill"] is not None and s["skill"] > z["skill"] for _, z, s in pairs)
        worse = sum(s["skill"] is not None and z["skill"] is not None and s["skill"] < z["skill"] for _, z, s in pairs)
        summary["shots"][model] = {"tests": len(pairs), "better": better, "worse": worse,
                                   "median_skill_zero": med(z["skill"] for _, z, _ in pairs),
                                   "median_skill_shots": med(s["skill"] for _, _, s in pairs),
                                   "per_test": {cid: [round(z["score"], 4), round(s["score"], 4)] for cid, z, s in pairs}}
        both = [(cid, t["earlier"][model], t["zero"][model]) for cid, t in tests.items() if model in t["earlier"] and model in t["zero"]]
        summary["context"][model] = {"tests": len(both),
                                     "clean_better": sum(n["skill"] is not None and e["skill"] is not None and n["skill"] > e["skill"] for _, e, n in both),
                                     "clean_worse": sum(n["skill"] is not None and e["skill"] is not None and n["skill"] < e["skill"] for _, e, n in both),
                                     "median_skill_earlier": med(e["skill"] for _, e, _ in both),
                                     "median_skill_clean": med(n["skill"] for _, _, n in both)}
    (X / "results.json").write_text(json.dumps({"tests": tests, "summary": summary}, indent=1) + "\n")

    f = lambda v: "   -  " if v is None else f"{v:6.3f}"
    print("TEST".ljust(34), "floor   spec |", " ".join(m[-9:].rjust(9) for m in models))
    for cid, t in tests.items():
        print(cid[:34].ljust(34), f(t["floor"]), f(t["specialist"]), "|",
              " ".join((f(t["zero"][m]["score"]) + ("*" if t["zero"][m]["above_floor"] else " ")).rjust(9) if m in t["zero"] else "        ." for m in models))
    print("\n* interval excludes the baseline")
    for model, s in summary["models"].items():
        print(f"{model:18} tests {s['tests']:2}  above baseline {s['above_floor']}/{s['floor_defined']}  median skill {s['median_skill']}  "
              f"median position {s['median_position']}  reach specialist {s['reach_specialist']}/{s['position_defined']}  unparseable {s['unparseable']}  flagged {s['tool_flagged']}")
    for family, s in summary["ladders"].items():
        print("\n" + family, "common tests", s["common_tests"])
        for m in s["models"]:
            print(f"  {m:18} median skill {s['median_skill'][m]}  median position {s['median_position'][m]}  above baseline {s['above_floor'][m]}")
        print("  steps", s["steps"], "| oldest to newest", s["oldest_to_newest"])
    print("\nworked examples", json.dumps({m: {k: v for k, v in s.items() if k != 'per_test'} for m, s in summary["shots"].items()}))
    print("earlier runs against clean runs", json.dumps(summary["context"]))


if __name__ == "__main__":
    main()
