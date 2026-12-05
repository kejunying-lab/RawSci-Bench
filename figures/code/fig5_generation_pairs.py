"""Paired verdicts for the consecutive generation steps of Figure 5g, computed with the project's own procedure.

data/pairs_strict.csv stores paired verdicts for six generation steps only (Claude Opus 4.5 -> 5 -> 5.5 and
GPT-5.6 -> 6 -> 6.2 Sol). Panel g draws every release of the two lines, so the consecutive steps between
them need their own verdicts. This script imports EXP/compare_pairs.py and calls its `load`, `answers` and
`difference` functions unchanged: the same units both runs answered, the benchmark's own scorer and the same
unit bootstrap (seed 20261123). It first recomputes the six stored steps and stops unless every difference,
interval and verdict equals data/pairs_strict.csv, then computes the consecutive steps that are not stored.

Reads stored answers only and calls no model. Writes figures/provenance/fig5_generation_pairs.csv (columns
of pairs_strict.csv plus `stored`). Native scorers run from their conversion folders with temporary inputs
and outputs outside EXP.

Run: /opt/homebrew/bin/python3 -I figures/code/fig5_generation_pairs.py
"""
from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rawsci_common as R  # noqa: E402

OUT = R.PROVENANCE / "fig5_generation_pairs.csv"
STORED = R.DATA / "pairs_strict.csv"
LINES = {"Claude": list(R.CLAUDE_LINE), "GPT": list(R.GPT_LINE)}
FIRST_LAST = {fam: (line[0], line[-1]) for fam, line in LINES.items()}


def load_compare_pairs():
    path = R.EXP / "compare_pairs.py"
    if not path.is_file():
        raise SystemExit(f"Cannot proceed - required data file not found: {path}")
    spec = importlib.util.spec_from_file_location("compare_pairs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # defines functions and loads the tool; main() is not called
    return mod


def close(a, b, tol=1e-9):
    if a in (None, "") and b in (None, ""):
        return True
    if a in (None, "") or b in (None, ""):
        return False
    a, b = float(a), float(b)
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=tol)


def main():
    cp = load_compare_pairs()
    stored = list(csv.DictReader(STORED.open()))
    stored = [r for r in stored if r["comparison"] == "generation"]
    stored_keys = {(r["pair"], r["test"]): r for r in stored}
    tests = list(R.tests()["test"])
    steps = []
    for fam, line in LINES.items():
        steps += [(a, b) for a, b in zip(line, line[1:])]
    steps += [FIRST_LAST[f] for f in LINES]
    stored_pairs = sorted({r["pair"] for r in stored})
    steps += [tuple(p.split(" -> ")) for p in stored_pairs if tuple(p.split(" -> ")) not in steps]
    rows, mismatches = [], []
    conv_cache = {}
    for a, b in steps:
        pair = f"{a} -> {b}"
        # as in EXP/compare_pairs.py: a line is compared on the benchmarks of its oldest release (Methods); reference
        # runs of a middle release on other benchmarks do not enter
        oldest = next(line[0] for line in LINES.values() if a in line and b in line)
        for cid in tests:
            folder = R.EXP / "conversions" / cid
            runs = folder / "runs"
            if not (runs / a).is_dir() or not (runs / b).is_dir() or not (runs / oldest).is_dir():
                continue
            try:
                if cid not in conv_cache:
                    conv_cache[cid] = cp.load(folder)
                conv = conv_cache[cid]
                if cp.answers(conv, runs / oldest, "record") is None:
                    continue
                first, second = cp.answers(conv, runs / a, "record"), cp.answers(conv, runs / b, "record")
                if first is None or second is None:
                    continue
                res = cp.difference(conv, first, second)
            except Exception as exc:          # a scorer failure is reported, never filled in
                raise SystemExit(f"paired comparison failed for {pair} on {cid}: {exc}")
            if not res:
                continue
            row = dict(comparison="generation", pair=pair, test=cid, diff_better_positive=res["diff"],
                       lo="" if res["lo"] is None else res["lo"], hi="" if res["hi"] is None else res["hi"],
                       units=res["units"], verdict=res["verdict"], stored=(pair, cid) in stored_keys)
            rows.append(row)
            if (pair, cid) in stored_keys:
                s = stored_keys[(pair, cid)]
                ok = (close(row["diff_better_positive"], s["diff_better_positive"], 1e-6) and close(row["lo"], s["lo"], 1e-6)
                      and close(row["hi"], s["hi"], 1e-6) and int(row["units"]) == int(s["units"])
                      and (row["verdict"] == s["verdict"] or (row["verdict"] == "n/a" and s["verdict"] in ("", "n/a"))))
                if not ok:
                    mismatches.append((pair, cid, row, s))
            print(f"{pair:40} {cid:36} {res['diff']:+.4f} {res['verdict']}")
    missing = [k for k in stored_keys if not any((r["pair"], r["test"]) == k for r in rows)]
    if mismatches or missing:
        for m in mismatches:
            print("MISMATCH", m)
        print("MISSING", missing)
        raise SystemExit("the recomputed stored steps do not equal data/pairs_strict.csv; nothing written")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["comparison", "pair", "test", "diff_better_positive", "lo", "hi", "units",
                                           "verdict", "stored"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}: {len(rows)} rows; the {len(stored)} stored rows reproduced exactly")


if __name__ == "__main__":
    main()
