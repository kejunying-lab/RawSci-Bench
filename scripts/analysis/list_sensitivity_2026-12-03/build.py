#!/usr/bin/env python3
"""Recompute specialist standings under changes to the eligible lists and suite."""

import json
import sys
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[3]))
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(os.environ.get("RAWSCI_FIGURES_CODE", Path(__file__).resolve().parents[3] / "figures/code")))]
import rawsci_common as rc
from paper_suite import EXPERIMENT, SENSITIVITY_ONLY, configure_common, retired_flash_benchmarks

configure_common(rc)


def summarize(best, lists, tests, label, coverage):
    rows = []
    for test, score in best.items():
        specialists = lists.get(test, ())
        if not len(specialists):
            continue
        higher = tests.loc[test, "direction"] == "higher"
        n = sum(score >= x if higher else score <= x for x in specialists)
        rows.append((n, len(specialists), rc.channel_class(test)))
    sparse = [r for r in rows if r[2] == "sparse"]
    return dict(variant=label, coverage=coverage, suite_benchmarks=len(best), benchmarks=len(rows),
                top=sum(n == m for n, m, _ in rows), upper_half=sum(2 * n >= m for n, m, _ in rows),
                any=sum(n > 0 for n, _, _ in rows), sparse_benchmarks=len(sparse),
                sparse_top=sum(n == m for n, m, _ in sparse), sparse_upper_half=sum(2 * n >= m for n, m, _ in sparse),
                scores_matched=sum(n for n, _, _ in rows), scores=sum(m for _, m, _ in rows))


def main():
    tests = rc.table("tests.csv").set_index("test")
    st = rc.table("standing.csv")
    full = {test: group.score.tolist() for test, group in rc.published().groupby("test")}
    best = {test: (max(group.score) if tests.loc[test, "direction"] == "higher" else min(group.score))
            for test, group in st.groupby("test")}
    common = {test for test, group in st.groupby("test") if set(group.model) == set(rc.FRONTIER)}
    filtered = {
        test: [value for value in values if pd.isna(tests.loc[test, "floor"]) or
               (value > tests.loc[test, "floor"] if tests.loc[test, "direction"] == "higher"
                else value < tests.loc[test, "floor"])]
        for test, values in full.items()
    }
    out = []
    for label, lists in (("Main eligibility rules", full), ("Specialists above the trivial baseline", filtered)):
        for scope, ids in (("all available models", set(best)),
                           ("without retired Flash benchmarks", set(best) - retired_flash_benchmarks()),
                           ("all seven models tested", common)):
            out.append(summarize({test: best[test] for test in best if test in ids}, lists, tests, label, scope))
    dropped = json.loads((EXPERIMENT / "results_dropped_23.json").read_text())["tests"]
    published = rc._published()
    additions, lists, directions = {}, {}, {}
    for test in SENSITIVITY_ONLY:
        entry = dropped[test]
        directions[test] = entry["direction"]
        select = max if entry["direction"] == "higher" else min
        additions[test] = select(row["score"] for model, row in entry["zero"].items() if model in rc.FRONTIER)
        lists[test] = published.loc[(published["test"] == test) & published["included"], "score"].tolist()
        assert lists[test], test

    ecg, molhiv = SENSITIVITY_ONLY
    for included, label in (
        ((ecg,), "ECG200 included"),
        ((molhiv,), "ogbg-molhiv included"),
        (SENSITIVITY_ONLY, "ECG200 and ogbg-molhiv included"),
    ):
        added_tests = pd.DataFrame({"direction": {test: directions[test] for test in included}})
        out.append(summarize(best | {test: additions[test] for test in included},
                             full | {test: lists[test] for test in included},
                             pd.concat([tests, added_tests]), label, "all available models"))
    result = pd.DataFrame(out)
    result.to_csv(ROOT / "data/list_sensitivity.csv", index=False)
    result.to_csv(ROOT / "data/standing_sensitivity.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
