"""Adapters for the frozen scoring API and the manuscript's analysis functions."""

from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys
from functools import cache

HERE = Path(__file__).resolve().parent
IN_ARCHIVE = HERE.name == "rawbench_eval" and HERE.parent.name == "code"
CHECKOUT = HERE.parent
DEFAULT_DATA = HERE.parents[1] if IN_ARCHIVE else CHECKOUT / "data_archive"
DATA = Path(os.environ.get("RAWSCI_DATA", DEFAULT_DATA)).expanduser().resolve()
CODE = DATA / "code"
FROZEN = DATA / "experiment/exp1"
SOURCE = DATA if IN_ARCHIVE else CHECKOUT
ANALYSIS_DIR = (CODE if IN_ARCHIVE else CHECKOUT / "scripts") / "analysis"
TOOL_DIR = CODE / "tool" if IN_ARCHIVE else HERE
FIGURES_DIR = (CODE if IN_ARCHIVE else CHECKOUT) / "figures/code"
FIGURE_UTILS = (CODE if IN_ARCHIVE else CHECKOUT / "scripts") / "vendor"


@contextmanager
def module_paths(*directories):
    # The existing modules read these locations at import time.
    paths = {
        "RAWSCI_ROOT": SOURCE,
        "RAWSCI_EXPERIMENT": FROZEN,
        "RAWSCI_TOOL": TOOL_DIR,
        "RAWSCI_FIGURE_UTILS": FIGURE_UTILS,
        "RAWBENCH_WORK": FROZEN.parent,
    }
    previous = {key: os.environ.get(key) for key in paths}
    search_path = sys.path[:]
    try:
        os.environ.update({key: str(path) for key, path in paths.items()})
        sys.path[:0] = [str(path) for path in directories]
        yield
    finally:
        sys.path[:] = search_path
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


with module_paths(ANALYSIS_DIR):
    import paper_suite
    from paper_parser import install
    from round_supplements import standing as standing_tier

WATER = "w4-neon-prospective"
CONTACTS = "w7-protein-post-contacts"
NOWCAST = paper_suite.NOWCAST


def require_data():
    if not FROZEN.is_dir():
        raise FileNotFoundError(
            f"Cannot proceed - required data folder not found: {FROZEN}. "
            "Set RAWSCI_DATA to the extracted archive root containing code/ and experiment/."
        )


def required(path):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
    return path


def load_module(name, path, *directories):
    spec = importlib.util.spec_from_file_location(name, required(path))
    module = importlib.util.module_from_spec(spec)
    with module_paths(*directories):
        spec.loader.exec_module(module)
    return module


@cache
def tool():
    rb = load_module("u1_frozen_rawbench", TOOL_DIR / "rawbench.py")
    install(vars(rb))
    return rb


@cache
def analysis():
    required(FROZEN / "specialists_strongest.json")
    return load_module("u1_paper_analyze", CODE / "experiment/analyze.py")


@cache
def pairs():
    cp = load_module("u1_paper_pairs", CODE / "experiment/compare_pairs.py")
    cp.rb = tool()
    return cp


def bars(card, folder):
    return analysis().bars(card, folder)


def measure(view, card, references):
    if not analysis().answered(view):
        return None
    metric = card["metric"]
    return analysis().measures(view, *references, metric_name=metric.get("name", metric["id"]))


def accepted(card, units, rows, view):
    group = {item: row for (kind, item), row in rows.items() if kind == view}
    if set(group) != set(units):
        return {}
    parsed, accepted = tool().scoring_answers(card, units, group)
    if ("scorer" in card["metric"] and not any(value is not None for value in parsed.values())
            and not any(row.get("rejected") for row in group.values())):
        return {}
    # The pair uses answers from both arms. Single-arm scores can impute declines.
    return {item: value for item, value in accepted.items() if not group[item].get("rejected")}


def difference(conv, record, removed):
    if not (record.keys() & removed.keys()):
        return None
    return pairs().difference(conv, removed, record)


def nowcast_views(conv, rows, views):
    path = CODE / "workers/round_2026-12-03/w3/score_nowcast.py"
    module = load_module("u1_paper_nowcast", path, path.parent, TOOL_DIR)
    rb = module.rb = tool()
    card = conv["card"]
    units, items, keys, baseline, _ = module.reference(conv["folder"], card, conv["grading"])
    answers, estimates = {}, {}
    for view in views:
        group = {item: row for (kind, item), row in rows.items() if kind == view}
        answers[view], imputed = module.complete_view(card, units, items, baseline, group)
        estimates[view] = {
            **rb.builtin_estimate(card, units, keys, items, answers[view]),
            "fallback_to_frozen_count": imputed,
        }
    return answers, estimates


@cache
def prospective_module(name):
    folder = CODE / "experiment"
    module = load_module(f"u1_paper_{name}", folder / f"{name}.py", folder)
    module.rb = tool()
    return module


def prospective_views(conv, answers, result):
    rb, card, units, folder = tool(), conv["card"], conv["units"], conv["folder"]
    gold = rb.stored_keys(card, units)
    if card["id"] == WATER:
        module = prospective_module("prospective")
        scores = {}
        for view, values in answers.items():
            if not values:
                continue
            _, per_unit = rb.native_result(folder, card["metric"], units, gold, list(units), values)
            scores[view] = per_unit
            value, lo, hi = module.boot_mean([per_unit[unit] for unit in units])
            result["views"][view].update(value=value, interval=[lo, hi])
        paired = module.paired(scores["metadata"], scores["record"], list(units)) if len(scores) == 2 else None
        return paired
    module = prospective_module("post_contacts")
    _, records = read_csv(folder / "records.csv")
    lengths = {row["id"]: len(row["sequence"]) for row in records}
    seq_lens = {item: lengths[units[item]["source_id"]] for item in units}
    for view, values in answers.items():
        if not values:
            continue
        value, lo, hi = module.eval_predictions(units, gold, values, seq_lens)["f1"]
        result["views"][view].update(value=value, interval=[lo, hi])
    return difference(conv, answers["record"], answers["metadata"])


def read_csv(path):
    import csv

    with required(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def specialist_lists():
    # This reader applies the published inclusion flag and protocol exclusions.
    common = load_module("u1_paper_common", FIGURES_DIR / "rawsci_common.py")
    published = common.published()
    return {test: rows["score"].tolist() for test, rows in published.groupby("test")}


def standing(score, limits, values, direction):
    count, tier = standing_tier(score, values, direction)
    output = {"n_outranked": count, "n_published": len(values),
              "standing": None, "share": None, "share_lo": None, "share_hi": None}
    if count is None:
        return output
    ends = limits if direction == "higher" else limits[::-1]
    lo, hi = (standing_tier(end, values, direction)[0] for end in ends)
    return {
        **output,
        "standing": {"upper half": "at least half", "lower half": "at least one"}.get(tier, tier),
        "share": count / len(values),
        "share_lo": lo / len(values) if lo is not None else None,
        "share_hi": hi / len(values) if hi is not None else None,
    }
