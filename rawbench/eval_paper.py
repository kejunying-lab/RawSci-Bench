"""Adapters for the frozen scoring API and the manuscript's analysis functions."""

from contextlib import contextmanager
import importlib.util
import json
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
# Honor an explicit archive even when the path is wrong. A checkout without
# one uses the bundled analysis code and reference tables for local tasks.
CHECKOUT_ONLY = not IN_ARCHIVE and "RAWSCI_DATA" not in os.environ and not FROZEN.is_dir()
REFERENCE_DIR = CHECKOUT / "benchmarks" if CHECKOUT_ONLY else FROZEN
EXPERIMENT_SCRIPTS = CHECKOUT / "scripts" if CHECKOUT_ONLY else CODE / "experiment"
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
        "RAWSCI_EXPERIMENT": REFERENCE_DIR,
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

# Files read by the frozen scorer or its imports. Other card sources document
# conversion provenance and are only needed to rebuild or verify a conversion.
SCORER_INPUTS = {
    "w3-massspecgym": ("source/utils.py", "source/de_novo_base.py"),
    "w3-pathmnist": ("source/official_evaluator.py",),
    "w3-stargazer-easy": (
        "source/benchmark.jsonl",
        *(f"stargazer/{name}.py" for name in (
            "bank", "config", "engine_rebound", "env", "evaluator", "forward_keplerian",
            "matching", "noise", "priors", "schedule", "task_factory", "utils_time", "utils_units",
        )),
    ),
    "w6-completerxn": tuple(
        f"source/official/src/completerxn/{name}.py"
        for name in ("__init__", "balance", "equivalence", "io", "scoring")
    ),
    "w6-flusight": ("score-flusight.R", "../../../downloads/wave4-h5/flu-r/lib/R/bin/exec/R"),
    "w6-moleculeace-ar": ("source/official_utils.py",),
    "w6-nmrarena": ("source/data_analysis.ipynb",),
    "w6-peer": ("source/official-metric.py",),
    "w6-ptb-xl": ("selection.json", "source/benchmarking-utils.py"),
    "w6-tdc-caco2": ("source/tdc-evaluator.py",),
    "w8-cafa3-mfo-nk": (
        "source/mfo-ancestors.txt", "source/upstream/precrec/precRec.py",
        *(f"source/upstream/Ontology/{name}.py" for name in (
            "__init__", "Data", "Graph", "IdResolver", "Stats", "IO/__init__",
            "IO/EnrichmentIO", "IO/GoaIO", "IO/GraphIO", "IO/Interfaces", "IO/NexoIO",
            "IO/OboIO", "IO/PrettyIO",
        )),
    ),
    "w8-nine-species-yeast": ("source/instanovo-code-metrics.py", "source/instanovo-base.yaml"),
    **dict.fromkeys(
        ("w8-archiveii-full", "w8-bprna-new", "w8-bprna-ts0-macro"),
        ("source/loss_and_metric.py",),
    ),
    **dict.fromkeys(
        ("w8-uspto-50k", "w8-uspto-mit", "w8-uspto-mit-rand"),
        ("source/g2s-data-utils.py", "source/g2s-predict.py"),
    ),
}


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


def scoring_inputs(folder, verify_sources):
    rb = tool()
    card = rb.load_json(required(folder / "card.json"))
    checks = rb.load_json(required(folder / "checks.json"))
    rb.require(isinstance(checks, dict), f"{folder / 'checks.json'}: expected a JSON object")
    rb.validate_card(card)

    def checked_bytes(name, field):
        path = required(folder / name)
        raw = path.read_bytes()
        rb.require(rb.sha_bytes(raw) == checks.get(field), f"SHA-256 mismatch: {path}")
        return raw

    prompts_raw = checked_bytes("prompts.jsonl", "prompts_sha256")
    grading_raw = checked_bytes("grading.json", "grading_sha256")
    prompts = [json.loads(line, object_pairs_hook=rb.unique_object)
               for line in prompts_raw.split(b"\n") if line]
    grading = json.loads(grading_raw, object_pairs_hook=rb.unique_object)
    attachments = {}
    for row in prompts:
        for entry in row.get("attachments", ()):
            path = rb.attachment_path(folder, entry["path"])
            if path not in attachments:
                attachments[path] = path.stat().st_size, rb.sha_file(path)
            size, digest = attachments[path]
            rb.require("bytes" not in entry or entry["bytes"] == size, f"Size mismatch: {path}")
            rb.require("sha256" not in entry or entry["sha256"] == digest, f"SHA-256 mismatch: {path}")

    sources = {item["path"]: item for item in checks.get("source_files", ())}
    sources.update({item["path"]: item for item in card["source"]["files"]})
    rb.check_sources(folder, {"files": [
        item for name, item in sources.items()
        if verify_sources or (path := folder / name).exists() or path.is_symlink()
    ]})
    return card, prompts, grading, checks


def scoring_card(card, folder):
    metric = card["metric"]
    if "scorer" not in metric:
        return card
    scorer = metric["scorer"]
    command, *args = scorer["argv"]
    if args and args[-1] == "scorer.py":
        required(folder / args[-1])
        for name in SCORER_INPUTS.get(card["id"].removesuffix("-k8"), ()):
            required((folder / name).resolve())
    if command == ".venv/bin/python" and not (folder / command).is_file():
        # The archive carries the scorer and its requirements, without a
        # machine-specific environment. Use the evaluator's interpreter.
        return {**card, "metric": {**metric, "scorer": {**scorer, "argv": [sys.executable, *args]}}}
    return card


@cache
def analysis():
    required(REFERENCE_DIR / "specialists_strongest.json")
    return load_module("u1_paper_analyze", EXPERIMENT_SCRIPTS / "analyze.py")


@cache
def pairs():
    cp = load_module("u1_paper_pairs", EXPERIMENT_SCRIPTS / "compare_pairs.py")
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
    for name in ("records.csv", "source/kit-national.csv"):
        required(conv["folder"] / name)
    path = (EXPERIMENT_SCRIPTS if CHECKOUT_ONLY else CODE) / "workers/round_2026-12-03/w3/score_nowcast.py"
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
    folder = EXPERIMENT_SCRIPTS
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
