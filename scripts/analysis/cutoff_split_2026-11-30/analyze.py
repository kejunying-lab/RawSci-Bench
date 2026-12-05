"""Reproduce the benchmark age and training-cutoff comparisons."""

import calendar
import csv
from datetime import date
from pathlib import Path
import re

import numpy as np
from scipy.stats import mannwhitneyu, rankdata


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data"
SEED = 20261130
RESAMPLES = 10_000
EXCLUDED_MODEL = "claude-opus-4-6"
LINES = {
    "Claude Opus": (
        "claude-opus-4-5", "claude-opus-4-7", "claude-opus-4-8",
        "claude-opus-5", "claude-opus-5-5",
    ),
    "GPT Sol": ("gpt-5.6-sol", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.2-sol"),
}
FIELDS = (
    "comparison", "model", "line", "earlier_model", "later_model",
    "earlier_cutoff", "cutoff", "n_scored", "n_dated", "n",
    "group_a", "group_b", "n_a", "n_b", "n_date_overlap", "n_after_both",
    "median_a", "median_b", "median_difference", "rho", "ci_low", "ci_high",
    "n_bootstrap_defined", "mann_whitney_u", "p_two_sided", "note",
)


def read_csv(path):
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    except FileNotFoundError:
        raise SystemExit(f"Cannot proceed - required data file not found: {path}")


def index(rows, key):
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate values in {key}")
    return indexed


def date_range(value):
    if not value:
        return None
    if not re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", value):
        raise ValueError(f"Unsupported date precision: {value!r}")
    if len(value) == 10:
        day = date.fromisoformat(value)
        return day, day
    first = date.fromisoformat(value + "-01")
    last = first.replace(day=calendar.monthrange(first.year, first.month)[1])
    return first, last


def check_date_evidence(row, columns, locator):
    for column in columns:
        date_range(row[column])
        if row[column] and not (row["url"].startswith("https://") and row[locator].strip()):
            raise ValueError(f"Missing date evidence: {row}")
        if not row[column] and not row["note"].strip():
            raise ValueError(f"Missing reason for blank date: {row}")


def load_inputs():
    tests = index(read_csv(DATA / "tests.csv"), "test")
    dates = index(read_csv(ROOT / "benchmark_dates.csv"), "test")
    models = index(read_csv(ROOT / "model_cutoffs.csv"), "model")
    skills = {model: {} for model in models}
    seen = set()
    record_tests = set()
    record_models = set()
    for row in read_csv(DATA / "scores.csv"):
        test, model = row["test"], row["model"]
        if row["condition"] != "record":
            continue
        record_tests.add(test)
        if model == EXCLUDED_MODEL:
            continue
        record_models.add(model)
        if model not in models or (model, test) in seen:
            raise ValueError(f"Unexpected or duplicate record score for {model} and {test}")
        seen.add((model, test))
        if row["skill"].strip():
            value = float(row["skill"])
            if np.isfinite(value):
                skills[model][test] = value
    if len(tests) != 54 or set(tests) != set(dates) or set(tests) != record_tests:
        raise ValueError("The benchmark list, date file, and record scores must match.")
    if len(models) != 14 or record_models != set(models):
        raise ValueError("The model date file must match the 14 included models.")
    for row in dates.values():
        check_date_evidence(row, ("answer_release_date",), "quote_or_locator")
    for row in models.values():
        check_date_evidence(row, ("stated_cutoff", "release_date"), "quote")
    return dates, models, skills


def rank_correlation(x, y):
    x, y = rankdata(x, axis=-1), rankdata(y, axis=-1)
    x -= x.mean(axis=-1, keepdims=True)
    y -= y.mean(axis=-1, keepdims=True)
    numerator = (x * y).sum(axis=-1)
    denominator = np.sqrt((x * x).sum(axis=-1) * (y * y).sum(axis=-1))
    return np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan),
        where=denominator > 0,
    )


def age_row(model, scores, dates):
    tests = sorted(scores.keys() & dates.keys())
    n = len(tests)
    row = dict(comparison="spearman", model=model, n_scored=len(scores), n_dated=n, n=n,
               n_bootstrap_defined=0)
    if n < 2:
        return row | {"note": "Fewer than two dated benchmarks."}
    months = np.array([dates[test][0].year * 12 + dates[test][0].month for test in tests])
    skill = np.array([scores[test] for test in tests])
    rho = rank_correlation(months, skill)
    if not np.isfinite(rho):
        return row | {"note": "Constant date or skill."}
    idx = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    boot = rank_correlation(months[idx], skill[idx])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5]) if len(boot) else (None, None)
    return row | dict(rho=float(rho), ci_low=lo, ci_high=hi,
                      n_bootstrap_defined=len(boot))


def compare_groups(row, a, b, bootstrap=False):
    row |= dict(n=len(a) + len(b), n_a=len(a), n_b=len(b))
    if len(a):
        row["median_a"] = np.median(a)
    if len(b):
        row["median_b"] = np.median(b)
    unit = "benchmark steps" if row["comparison"] == "line" else "benchmarks"
    notes = [f"The {row[key]} group has fewer than five {unit}."
             for key, values in (("group_a", a), ("group_b", b)) if len(values) < 5]
    if notes:
        row["note"] = " ".join(notes)
    if not len(a) or not len(b):
        return row
    row["median_difference"] = row["median_a"] - row["median_b"]
    test = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic",
                       use_continuity=True)
    row |= dict(mann_whitney_u=test.statistic, p_two_sided=test.pvalue)
    if bootstrap:
        rng = np.random.default_rng(SEED)
        a_boot = rng.choice(a, size=(RESAMPLES, len(a)))
        b_boot = rng.choice(b, size=(RESAMPLES, len(b)))
        lo, hi = np.percentile(
            np.median(a_boot, axis=1) - np.median(b_boot, axis=1), [2.5, 97.5]
        )
        row |= dict(ci_low=lo, ci_high=hi, n_bootstrap_defined=RESAMPLES)
    return row


def cutoff_row(model, scores, dates, cutoff):
    start, end = date_range(cutoff)
    tests = sorted(scores.keys() & dates.keys())
    before = [scores[test] for test in tests if dates[test][1] < start]
    after = [scores[test] for test in tests if dates[test][0] > end]
    row = dict(comparison="cutoff", model=model, cutoff=cutoff, n_scored=len(scores),
               n_dated=len(tests), group_a="before cutoff", group_b="after cutoff",
               n_date_overlap=len(tests) - len(before) - len(after))
    return compare_groups(row, before, after, bootstrap=True)


def step_row(line, earlier, later, skills, dates, models):
    first_scores, second_scores = skills[earlier], skills[later]
    common = first_scores.keys() & second_scores.keys()
    tests = sorted(common & dates.keys())
    first, second = (models[model]["stated_cutoff"] for model in (earlier, later))
    row = dict(comparison="step", line=line, earlier_model=earlier, later_model=later,
               earlier_cutoff=first, cutoff=second, n_scored=len(common), n_dated=len(tests),
               group_a="before both cutoffs", group_b="between cutoffs")
    if not first or not second:
        return row | {"note": "A developer cutoff is missing."}, [], []
    first_range, second_range = date_range(first), date_range(second)
    if first_range > second_range:
        return row | {"note": "The stated cutoffs are in reverse order."}, [], []
    before, between, after = [], [], 0
    for test in tests:
        start, end = dates[test]
        delta = second_scores[test] - first_scores[test]
        if end < first_range[0]:
            before.append(delta)
        elif first_range[1] < start and end < second_range[0]:
            between.append(delta)
        elif start > second_range[1]:
            after += 1
    row |= dict(n_date_overlap=len(tests) - len(before) - len(between) - after,
                n_after_both=after)
    return compare_groups(row, before, between), before, between


def line_rows(line, members, skills, dates, models):
    rows, before, between = [], [], []
    for earlier, later in zip(members, members[1:]):
        row, a, b = step_row(line, earlier, later, skills, dates, models)
        rows.append(row)
        before.extend(a)
        between.extend(b)
    classified = [row for row in rows if "n_a" in row]
    totals = {key: sum(row[key] for row in classified)
              for key in ("n_scored", "n_dated", "n_date_overlap", "n_after_both")}
    pooled = dict(comparison="line", line=line, group_a="before both cutoffs",
                  group_b="between cutoffs", **totals)
    return [*rows, compare_groups(pooled, before, between)]


def summarize(rows, n_dated_benchmarks, n_benchmarks):
    lines = [
        "# Benchmark age and training cutoffs", "",
        f"Answer-release dates are documented for {n_dated_benchmarks} of "
        f"{n_benchmarks} benchmarks.", "",
    ]
    headings = {
        "spearman": "Answer release and skill",
        "cutoff": "Skill before and after the cutoff",
        "step": "Skill changes between releases",
    }
    previous = ""
    for row in rows:
        kind = row["comparison"]
        section = "step" if kind == "line" else kind
        if section != previous:
            lines.extend([f"## {headings[section]}", ""])
        previous = section
        if kind == "spearman":
            sentence = f"{row['model']} had {row['n']} dated benchmarks out of {row['n_scored']} scored."
            if row["rho"]:
                sentence += f" Spearman’s rho was {row['rho']}"
                if row["ci_low"]:
                    sentence += f" (95% bootstrap interval {row['ci_low']} to {row['ci_high']})"
                sentence += f" with {row['n_bootstrap_defined']} defined resamples."
        else:
            if kind == "cutoff":
                label = f"{row['model']} at its {row['cutoff']} cutoff"
            elif kind == "step":
                label = f"{row['earlier_model']} to {row['later_model']}"
            else:
                label = f"{row['line']} across consecutive releases"
            unit = "benchmarks" if kind in ("cutoff", "step") else "benchmark steps"
            sentence = f"{label} had {row['n_dated']} dated {unit} out of {row['n_scored']} scored."
            if row["n_a"]:
                for group, n, median in (("group_a", "n_a", "median_a"),
                                         ("group_b", "n_b", "median_b")):
                    sentence += f" The {row[group]} group had n = {row[n]}"
                    if row[median]:
                        measure = "skill" if kind == "cutoff" else "change in skill"
                        sentence += f" and median {measure} {row[median]}"
                    sentence += "."
                if row["median_difference"]:
                    sentence += f" The first minus second median was {row['median_difference']}"
                    if row["ci_low"]:
                        sentence += (f" (95% bootstrap interval {row['ci_low']} to {row['ci_high']}"
                                     f" from {row['n_bootstrap_defined']} resamples)")
                    sentence += (f". Mann–Whitney U was {row['mann_whitney_u']}"
                                 f" with two-sided p = {row['p_two_sided']}.")
            if row["n_date_overlap"] not in ("", "0"):
                sentence += f" {row['n_date_overlap']} had dates overlapping a cutoff."
            if row["n_after_both"] not in ("", "0"):
                sentence += f" {row['n_after_both']} fell after both cutoffs."
        if row["note"]:
            sentence += " " + row["note"]
        lines.extend([sentence, ""])
    return "\n".join(lines)


def main():
    benchmark_rows, models, skills = load_inputs()
    dates = {test: date_range(row["answer_release_date"]) for test, row in benchmark_rows.items()
             if row["answer_release_date"]}
    rows = [age_row(model, scores, dates) for model, scores in skills.items()]
    rows.extend(cutoff_row(model, skills[model], dates, row["stated_cutoff"])
                for model, row in models.items() if row["stated_cutoff"])
    for line, members in LINES.items():
        rows.extend(line_rows(line, members, skills, dates, models))
    formatted = [
        {key: format(value, ".8g") if isinstance(value, (float, np.floating)) else value
         for key, value in row.items()}
        for row in rows
    ]
    path = ROOT / "results.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(formatted)
    (ROOT / "SUMMARY.md").write_text(
        summarize(read_csv(path), len(dates), len(benchmark_rows)), encoding="utf-8"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
