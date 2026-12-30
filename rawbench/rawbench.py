#!/usr/bin/env python3
"""Build, run, and score specialist benchmarks for language models."""

import argparse
import base64
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import csv
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import fcntl
from functools import lru_cache, partial
import hashlib
import io
import itertools
import json
import math
import mimetypes
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import sqlite3
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit
import zipfile


VIEWS = ("record", "metadata")
LABEL_METRICS = {"accuracy", "balanced_accuracy", "macro_f1", "mcc"}
OTHER_METRICS = {"auroc", "mae", "rmse", "spearman", "pearson", "r2"}
CORRELATIONS = {"spearman", "pearson", "list_spearman", "list_pearson"}
QUANTILE_METRICS = {"wis", "crps_quantile"}
RANK_METRICS = {"top_k_accuracy", "ndcg_at_k"}
POSITION_METRICS = {"position_accuracy", "position_mcc"}
LIST_METRICS = {"list_mae", "list_rmse", "list_spearman", "list_pearson"}
LOWER_METRICS = {"mae", "rmse", "list_mae", "list_rmse", "mase"} | QUANTILE_METRICS
METRICS_BY_TARGET = {
    "label": LABEL_METRICS | {"f1", "cohen_kappa"},
    "number": OTHER_METRICS - {"auroc"} | {"mase", "poisson_deviance_explained"},
    "probability": OTHER_METRICS | {"tpr_at_fpr"},
    "label_sequence": POSITION_METRICS,
    "number_list": LIST_METRICS | QUANTILE_METRICS | {"mase", "poisson_deviance_explained"},
    "index_pairs": {"pair_f1"},
    "ranked_list": RANK_METRICS,
    "text_exact": {"accuracy", "top_k_accuracy"},
    "structured": set(),
}
BOOTSTRAP_SEED = 20261123
BOOTSTRAP_REPLICATES = 2000
PROMPT_CHAR_LIMIT = 200000
TEXT_ATTACHMENT_LIMIT = 5_000_000
ANSWER_FILE_LIMIT = 5_000_000
ATTACHMENT_KINDS = {"image", "file"}
FINAL_LINE = (
    "Answer from the information given. Do not use tools, code or the internet. "
    "Give your best estimate even when you are uncertain. "
    "Finish with one line: ANSWER: <value>"
)
WORK_ROOT = Path(os.environ.get("RAWBENCH_WORK", Path(__file__).resolve().parents[1] / "experiment")).expanduser().resolve()
# Clients read instruction files (CLAUDE.md, AGENTS.md, GEMINI.md, project memory) from the
# working directory and every folder above it, so calls run outside any project or repository.
RUNNER_HOME = Path(tempfile.gettempdir()).resolve() / "rawbench-runner"
CONTEXT_FILES = ("CLAUDE.md", "AGENTS.md", "GEMINI.md", ".git", ".claude", ".codex", ".gemini")
CODEX_LOGIN_HOME = WORK_ROOT / "runner-home" / "codex"
CODEX_AUTH_SOURCE = Path.home() / ".codex" / "auth.json"
MODELS = {
    "claude-haiku-5-5": "claude", "claude-sonnet-5-5": "claude",
    "claude-opus-5-5": "claude", "claude-fable-5-2": "claude",
    "claude-opus-5": "claude", "claude-opus-4-8": "claude", "claude-opus-4-7": "claude",
    "claude-opus-4-6": "claude", "claude-opus-4-5": "claude",
    "claude-sonnet-5": "claude", "claude-sonnet-4-6": "claude", "claude-haiku-4-5": "claude",
    "gpt-6.3-astra": "codex", "gpt-6.2-astra": "codex", "gpt-6.2-sol": "codex",
    "gpt-6.1-terra": "codex", "gpt-6-luna": "codex",
    "gpt-6.1-sol": "codex", "gpt-6-sol": "codex", "gpt-5.6-sol": "codex",
    "gemini-4-neon": "agy", "gemini-4-hydrogen": "agy", "gemini-4-carbon": "agy",
    "gemini-4-argon": "agy", "gemini-3.8-flash": "agy",
}
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
LINE_BREAK = re.compile(r"[\r\n\v\f\x85\u2028\u2029]")
ANSWER = re.compile(r"^[ \t]*ANSWER[ \t]*:([^\r\n]*)", re.I | re.M)
STRUCTURED_ANSWER = re.compile(r"^ANSWER:[ \t]*", re.M)
STRUCTURED_END = re.compile(r"^END\r?$", re.M)
CODE_FENCE = re.compile(r"(`{3,}|~{3,})[^\r\n]*\r?\n(.*?)\r?\n\1", re.S)
JSON_ANSWER_MARKER = re.compile(
    r"^(?:ANSWER:|(?P<mark>\*{1,3}|_{1,3}|`+)(?:ANSWER:(?P=mark)|ANSWER(?P=mark):))", re.M
)
OPEN_CODE_FENCE = r"(?:`{3,}[^`\r\n]*|~{3,}[^\r\n]*)\r?\n"
JSON_ANSWER_PREFIX = re.compile(rf"[\s*_`]*?(?:{OPEN_CODE_FENCE}\s*|(?=[^\s*_`]|$))")
JSON_NULL = object()  # Distinguish parsed JSON null from missing or malformed answers.
TARGET_FIELD_ALIASES = ("target", "target value", "label", "class", "answer", "ground truth", "ground_truth",
                        "gold", "gold label", "gold_label", "correct answer", "true label", "true_label")


class BenchError(ValueError):
    """An invalid input or inconsistent conversion."""


def require(condition, message):
    if not condition:
        raise BenchError(message)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()


def jsonl_bytes(rows):
    return "".join(json_text(row) + "\n" for row in rows).encode()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate field {key}")
        result[key] = value
    return result


def load_json(path):
    try:
        return json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    except ValueError as error:
        raise BenchError(f"{path}: {error}") from error


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fields(value, path, required, optional=()):
    require(isinstance(value, dict), f"{path} must be an object")
    unknown = value.keys() - set(required) - set(optional)
    missing = set(required) - value.keys()
    require(not unknown, f"unknown field {path}.{min(unknown)}" if unknown else "")
    require(not missing, f"missing field {path}.{min(missing)}" if missing else "")


def string(value, path, *, one_line=False):
    require(isinstance(value, str) and bool(value.strip()), f"{path} must be a nonempty string")
    if one_line:
        require(not LINE_BREAK.search(value), f"{path} must fit on one line")


def integer(value, path, minimum=None):
    require(type(value) is int, f"{path} must be an integer")
    if minimum is not None:
        require(value >= minimum, f"{path} must be at least {minimum}")


def url(value, path):
    string(value, path, one_line=True)
    parts = urlsplit(value)
    require(parts.scheme in ("https", "http") and parts.hostname and not parts.username,
            f"{path} must be a public HTTP(S) URL")


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def observation_columns(obs):
    if obs["kind"] != "series":
        return [obs["column"]]
    spec = obs["columns"]
    return [f'{spec["prefix"]}{i}' for i in range(spec["start"], spec["start"] + spec["count"])]


def validate_card(card):
    top_strings = ("id", "title", "version", "domain", "record_type", "question",
                   "unit", "context", "question_text")
    fields(card, "card", (*top_strings, "source", "observations", "target", "metric", "split", "bars"),
           ("track", "limits", "comparability", "examples", "presentation"))
    if "presentation" in card:
        settings = card["presentation"]
        fields(settings, "presentation", ("blind",), ("length_column", "shuffle_seed"))
        require(settings["blind"] is True, "presentation must be blind")
        if "length_column" in settings:
            column = settings["length_column"]
            require(any(obs.get("column") == column and obs["kind"] == "text"
                        for obs in card["observations"]), "length must come from an observed sequence")
            require("{length}" in card["target"]["instructions"], "missing sequence length marker")
        if "shuffle_seed" in settings:
            integer(settings["shuffle_seed"], "presentation.shuffle_seed")
    for key in top_strings:
        string(card[key], f"card.{key}", one_line=True)
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", card["id"]), "card.id must be a safe identifier")
    if "comparability" in card:
        string(card["comparability"], "card.comparability", one_line=True)
    track = card.get("track", "direct")
    require(track in ("direct", "workbench"), "card.track must be direct or workbench")
    if "limits" in card:
        fields(card["limits"], "limits", (), ("prompt_chars",))
        if "prompt_chars" in card["limits"]:
            integer(card["limits"]["prompt_chars"], "limits.prompt_chars", 1)
    if "examples" in card:
        examples = card["examples"]
        fields(examples, "examples", ("file", "k", "seed", "source"))
        string(examples["file"], "examples.file", one_line=True)
        path = Path(examples["file"])
        require(path.parts and not path.is_absolute() and ".." not in path.parts,
                "examples.file must be relative to the conversion")
        integer(examples["k"], "examples.k", 1)
        integer(examples["seed"], "examples.seed")
        string(examples["source"], "examples.source", one_line=True)

    source = card["source"]
    fields(source, "source", ("name", "url", "data_url", "licence", "access", "retrieved", "files"))
    for key in ("name", "licence", "access", "retrieved"):
        string(source[key], f"source.{key}", one_line=True)
    for key in ("url", "data_url"):
        url(source[key], f"source.{key}")
    try:
        parsed_date = date.fromisoformat(source["retrieved"])
    except ValueError as error:
        raise BenchError("source.retrieved must be a YYYY-MM-DD date") from error
    require(parsed_date.isoformat() == source["retrieved"], "source.retrieved must be a YYYY-MM-DD date")
    require(isinstance(source["files"], list) and source["files"], "source.files must be a nonempty list")
    source_paths = set()
    for index, file in enumerate(source["files"]):
        key = f"source.files[{index}]"
        fields(file, key, ("path", "sha256"))
        string(file["path"], f"{key}.path", one_line=True)
        path = Path(file["path"])
        require(path.parts and not path.is_absolute() and ".." not in path.parts,
                f"{key}.path must be relative to the conversion")
        require(path not in source_paths, f"{key}.path is duplicated")
        source_paths.add(path)
        require(isinstance(file["sha256"], str) and re.fullmatch(r"[a-fA-F0-9]{64}", file["sha256"]),
                f"{key}.sha256 must contain 64 hexadecimal digits")

    require(isinstance(card["observations"], list) and card["observations"],
            "observations must be a nonempty list")
    names = set()
    for index, obs in enumerate(card["observations"]):
        key = f"observations[{index}]"
        require(isinstance(obs, dict), f"{key} must be an object")
        kind = obs.get("kind")
        require(kind in ("value", "series", "text", "image", "file"),
                f"{key}.kind must be value, series, text, image, or file")
        require("examples" not in card or kind not in ATTACHMENT_KINDS,
                "examples cannot be combined with image or file observations")
        required = ["name", "kind", "columns" if kind == "series" else "column"]
        if kind in ATTACHMENT_KINDS:
            required.append("describe")
        if kind == "file":
            require(track == "workbench", f"{key}: file observations require track workbench")
            required.append("media_type")
        fields(obs, key, required)
        string(obs["name"], f"{key}.name", one_line=True)
        require(all(char not in obs["name"] for char in (":", "\t")) and obs["name"] == obs["name"].strip(),
                f"{key}.name cannot contain a colon, tab, or surrounding whitespace")
        require(obs["name"].casefold() not in names, f"{key}.name is duplicated")
        names.add(obs["name"].casefold())
        if kind == "series":
            spec = obs["columns"]
            fields(spec, f"{key}.columns", ("prefix", "start", "count"))
            string(spec["prefix"], f"{key}.columns.prefix", one_line=True)
            integer(spec["start"], f"{key}.columns.start", 0)
            integer(spec["count"], f"{key}.columns.count", 1)
        else:
            string(obs["column"], f"{key}.column", one_line=True)
        if kind in ATTACHMENT_KINDS:
            string(obs["describe"], f"{key}.describe")
        if kind == "file":
            string(obs["media_type"], f"{key}.media_type", one_line=True)
            require(re.fullmatch(r"[\w!#$&^_.+-]+/[\w!#$&^_.+-]+", obs["media_type"]),
                    f"{key}.media_type must be a MIME type")

    validate_target(card["target"])
    require(card["target"].get("format") != "file" or track == "workbench",
            "target.format file requires track workbench")
    validate_metric(card["metric"], card["target"])

    split = card["split"]
    fields(split, "split", ("description", "test_units_total", "sample", "seed"), ("strata", "kind", "rule"))
    string(split["description"], "split.description")
    integer(split["test_units_total"], "split.test_units_total", 1)
    integer(split["sample"], "split.sample", 1)
    integer(split["seed"], "split.seed")
    require(split["sample"] <= split["test_units_total"], "split.sample exceeds split.test_units_total")
    if "strata" in split:
        string(split["strata"], "split.strata", one_line=True)
    split_kind = split.get("kind", "official")
    require(split_kind in ("official", "adapter_defined"), "split.kind must be official or adapter_defined")
    if split_kind == "adapter_defined":
        require("rule" in split, "split.rule is required for an adapter_defined split")
    if "rule" in split:
        string(split["rule"], "split.rule")

    bars = card["bars"]
    fields(bars, "bars", ("specialist", "floor", "human"))
    for key in ("specialist", "human"):
        if bars[key] is not None:
            optional = ("predictions_column", "tolerance") if key == "specialist" else ()
            fields(bars[key], f"bars.{key}", ("name", "score", "locator", "snippet", "url"), optional)
    if (specialist := bars["specialist"]) is not None:
        if "predictions_column" in specialist:
            string(specialist["predictions_column"], "bars.specialist.predictions_column", one_line=True)
        if "tolerance" in specialist:
            require("predictions_column" in specialist, "bars.specialist.tolerance requires predictions_column")
            nonnegative(specialist["tolerance"], "bars.specialist.tolerance")
    if bars["floor"] is not None:
        validate_floor(bars["floor"])


def nonnegative(value, path):
    require(finite_number(value) and value >= 0, f"{path} must be a finite nonnegative number")


def validate_floor(floor):
    fields(floor, "bars.floor", ("kind",), ("score", "answers", "tolerance"))
    if "answers" not in floor:
        fields(floor, "bars.floor", ("kind", "score"))
        return
    string(floor["kind"], "bars.floor.kind", one_line=True)
    answers = floor["answers"]
    fields(answers, "bars.floor.answers", ("strategy",), ("value", "column", "seed"))
    options = {"constant": "value", "column": "column", "shuffled_key": "seed"}
    strategy = answers["strategy"]
    require(isinstance(strategy, str) and strategy in options, "unsupported bars.floor.answers.strategy")
    fields(answers, "bars.floor.answers", ("strategy", options[strategy]))
    if strategy == "column":
        string(answers["column"], "bars.floor.answers.column", one_line=True)
    elif strategy == "shuffled_key":
        integer(answers["seed"], "bars.floor.answers.seed")
    if "tolerance" in floor:
        nonnegative(floor["tolerance"], "bars.floor.tolerance")


def validate_target(target):
    fields(target, "target", ("column", "type"),
           ("labels", "length", "alphabet", "names", "candidates_column", "normalize",
            "format", "instructions", "max_chars", "extension", "max_bytes"))
    string(target["column"], "target.column", one_line=True)
    require(target["column"] != "id", "target.column must differ from id")
    kind = target["type"]
    require(isinstance(kind, str) and kind in METRICS_BY_TARGET, f"unsupported target.type {kind!r}")
    required = {
        "label": ("labels",),
        "label_sequence": ("length", "alphabet"),
        "number_list": ("length",),
        "ranked_list": ("candidates_column",),
        "text_exact": ("normalize",),
        "structured": ("format", "instructions"),
    }.get(kind, ())
    structured_options = ("extension", "max_bytes") if target.get("format") == "file" else ("max_chars",)
    optional = {"number_list": ("names",), "index_pairs": ("length",),
                "structured": structured_options}.get(kind, ())
    fields(target, "target", ("column", "type", *required), optional)
    if "length" in target:
        integer(target["length"], "target.length", 1)
    if kind == "label":
        labels = target.get("labels")
        require(isinstance(labels, dict) and len(labels) >= 2, "target.labels needs at least two classes")
        label_names = set()
        for code, name in labels.items():
            string(code, "target.labels code", one_line=True)
            string(name, f"target.labels.{code}", one_line=True)
            require(any(char.isalpha() for char in name), f"target.labels.{code} must use words")
            normalized = normalize_label(name)
            require(normalized not in label_names, f"target.labels.{code} duplicates a label name")
            label_names.add(normalized)
    elif kind == "label_sequence":
        alphabet = target["alphabet"]
        require(isinstance(alphabet, (str, list)) and bool(alphabet) and
                all(isinstance(symbol, str) and len(symbol) == 1 and not symbol.isspace()
                    for symbol in alphabet) and len(set(alphabet)) == len(alphabet),
                "target.alphabet must contain unique single non-whitespace symbols")
    elif "names" in target:
        names = target["names"]
        require(isinstance(names, list) and len(names) == target["length"],
                "target.names must list one name per position")
        for name in names:
            string(name, "target.names entry", one_line=True)
        require(len(set(names)) == len(names), "target.names entries must be unique")
    elif kind == "ranked_list":
        column = target["candidates_column"]
        string(column, "target.candidates_column", one_line=True)
        require(column not in ("id", target["column"]),
                "target.candidates_column must differ from id and target.column")
    elif kind == "text_exact":
        require(target["normalize"] in ("none", "case_space", "smiles"),
                "target.normalize must be none, case_space, or smiles")
        if target["normalize"] == "smiles":
            rdkit_chem()
    elif kind == "structured":
        require(target["format"] in ("json", "text", "file"), "target.format must be json, text, or file")
        string(target["instructions"], "target.instructions")
        if "max_chars" in target:
            integer(target["max_chars"], "target.max_chars", 1)
        if "max_bytes" in target:
            integer(target["max_bytes"], "target.max_bytes", 1)
        if "extension" in target:
            require(isinstance(target["extension"], str) and
                    re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", target["extension"]),
                    "target.extension must be a file extension without a leading dot")


def positive_code(value, target):
    return value if value in target["labels"] else next(
        (code for code, name in target["labels"].items() if normalize_label(name) == normalize_label(value)), None)


def validate_metric(metric, target):
    require(target["type"] != "structured" or (isinstance(metric, dict) and "scorer" in metric),
            "structured targets require a command scorer")
    if isinstance(metric, dict) and ("scorer" in metric or metric.get("id") == "native"):
        validate_native_metric(metric)
        return
    fields(metric, "metric", ("id", "direction"), ("group_by", "positive", "fpr", "k", "scale_column", "quantiles"))
    metric_id = metric["id"]
    require(isinstance(metric_id, str) and any(metric_id in ids for ids in METRICS_BY_TARGET.values()),
            f"unsupported metric.id {metric_id!r}")
    require(metric_id in METRICS_BY_TARGET[target["type"]], "metric.id is incompatible with target.type")
    require(metric["direction"] == ("lower" if metric_id in LOWER_METRICS else "higher"),
            f"metric.direction is inconsistent with {metric_id}")
    required = {"f1": ("positive",), "tpr_at_fpr": ("fpr",), "mase": ("scale_column",),
                **dict.fromkeys(RANK_METRICS, ("k",)), **dict.fromkeys(QUANTILE_METRICS, ("quantiles",))}
    fields(metric, "metric", ("id", "direction", *required.get(metric_id, ())), ("group_by",))
    for key in ("group_by", "scale_column"):
        if key in metric:
            string(metric[key], f"metric.{key}", one_line=True)
    if metric_id == "f1":
        string(metric["positive"], "metric.positive", one_line=True)
        require(len(target["labels"]) == 2 and positive_code(metric["positive"], target) is not None,
                "f1 needs two target.labels and metric.positive must name one of them")
    elif metric_id == "tpr_at_fpr":
        require(finite_number(metric["fpr"]) and 0 <= metric["fpr"] <= 1,
                "metric.fpr must be between 0 and 1")
    elif metric_id in RANK_METRICS:
        integer(metric["k"], "metric.k", 1)
    elif metric_id in QUANTILE_METRICS:
        levels = metric["quantiles"]
        require(isinstance(levels, list) and len(levels) == target["length"] and
                all(finite_number(level) and 0 < level < 1 for level in levels) and
                all(a < b for a, b in zip(levels, levels[1:])),
                "metric.quantiles must give one strictly increasing level between 0 and 1 per position")
        if metric_id == "wis":
            require(levels[len(levels) // 2] == 0.5 and len(levels) % 2 == 1 and
                    all(math.isclose(a + b, 1, abs_tol=1e-12, rel_tol=0)
                        for a, b in zip(levels, reversed(levels))),
                    "wis requires the median and symmetric quantile pairs")


def validate_native_metric(metric):
    fields(metric, "metric", ("id", "name", "direction", "best", "missing", "scorer"), ("best_tolerance",))
    require(metric["id"] == "native", "a command scorer requires metric.id native")
    string(metric["name"], "metric.name", one_line=True)
    require(metric["direction"] in ("higher", "lower"), "metric.direction must be higher or lower")
    for key in ("best", "missing"):
        require(finite_number(metric[key]), f"metric.{key} must be a finite number")
    if "best_tolerance" in metric:
        nonnegative(metric["best_tolerance"], "metric.best_tolerance")
    scorer = metric["scorer"]
    fields(scorer, "metric.scorer", ("argv", "aggregation"), ("columns", "timeout", "bootstrap"))
    argv = scorer["argv"]
    require(isinstance(argv, list) and argv, "metric.scorer.argv must be a nonempty array")
    for arg in argv:
        require(isinstance(arg, str) and "\x00" not in arg, "metric.scorer.argv must contain strings without NUL")
    string(argv[0], "metric.scorer.argv executable", one_line=True)
    require(scorer["aggregation"] in ("mean", "pooled"), "metric.scorer.aggregation must be mean or pooled")
    columns = scorer.get("columns", [])
    require(isinstance(columns, list), "metric.scorer.columns must be an array")
    for column in columns:
        string(column, "metric.scorer.columns entry", one_line=True)
    require(len(set(columns)) == len(columns), "metric.scorer.columns must be unique")
    if "timeout" in scorer:
        require(finite_number(scorer["timeout"]) and scorer["timeout"] > 0,
                "metric.scorer.timeout must be positive and finite")
    if "bootstrap" in scorer:
        integer(scorer["bootstrap"], "metric.scorer.bootstrap", 0)


def scoring_columns(card):
    columns = set(card["metric"].get("scorer", {}).get("columns", ()))
    floor_answer = (card["bars"]["floor"] or {}).get("answers", {})
    if floor_answer.get("strategy") == "column":
        columns.add(floor_answer["column"])
    specialist = card["bars"]["specialist"] or {}
    if "predictions_column" in specialist:
        columns.add(specialist["predictions_column"])
    return columns


def normalize_label(value):
    return " ".join(value.casefold().split())


def numeric(value):
    if not re.fullmatch(NUMBER, value):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def probability(value, *, binary=False):
    result = numeric(value)
    if result is None:
        return None
    try:
        exact = Decimal(value)
    except InvalidOperation:
        return None
    valid = exact in (0, 1) if binary else 0 <= exact <= 1
    return result if valid else None


@lru_cache(maxsize=1)
def rdkit_chem():
    try:
        from rdkit import Chem
    except (ImportError, OSError) as error:
        raise BenchError("target.normalize smiles requires RDKit; install RDKit to build or check this card") from error
    return Chem


def normalize_text(value, mode):
    if not value.strip() or LINE_BREAK.search(value):
        return None
    if mode == "case_space":
        return normalize_label(value)
    if mode == "smiles":
        chem = rdkit_chem()
        params = chem.SmilesParserParams()
        params.parseName = False
        molecule = chem.MolFromSmiles(value, params)
        return chem.MolToSmiles(molecule, isomericSmiles=True) if molecule is not None else None
    return value


def json_cell(value):
    try:
        return json.loads(value, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return None


def number_vector(value, length, *, stored):
    if stored:
        values = json_cell(value)
    else:
        values = [numeric(part.strip()) for part in value.split(",")]
    if isinstance(values, list) and len(values) == length and all(map(finite_number, values)):
        return tuple(float(number) for number in values)
    return None


def identifiers(value, *, stored=True):
    values = (json_cell(value) if stored and value.lstrip().startswith("[")
              else [part.strip() for part in value.split(",")])
    if (isinstance(values, list) and values and
            all(isinstance(item, str) and item and item == item.strip() and
                "," not in item and not LINE_BREAK.search(item) for item in values) and
            len(set(values)) == len(values)):
        return tuple(values)
    return None


def position_pairs(value, length, *, stored):
    if value.casefold() == "none":
        return frozenset()
    if stored and value.startswith("["):
        pairs = json_cell(value)
    else:
        matches = [re.fullmatch(r"([0-9]+)\s*-\s*([0-9]+)", part.strip()) for part in value.split(",")]
        if not all(matches):
            return None
        try:
            pairs = [tuple(map(int, match.groups())) for match in matches]
        except ValueError:
            return None
    if not isinstance(pairs, list):
        return None
    result = set()
    for pair in pairs:
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2 and
                all(type(index) is int and index > 0 and (length is None or index <= length) for index in pair)):
            return None
        left, right = sorted(pair)
        if left == right:
            return None
        result.add((left, right))
    return frozenset(result)


def ranked_reference(value, candidates, metric):
    if metric == "ndcg_at_k" and value.startswith("{"):
        relevance = json_cell(value)
        if (isinstance(relevance, dict) and relevance.keys() <= candidates and
                all(finite_number(grade) and grade >= 0 for grade in relevance.values())):
            return relevance
        return None
    ranking = identifiers(value)
    if ranking and set(ranking) <= candidates:
        return ranking
    return None


def decode_target(value, target, metric, candidates=(), *, stored=False):
    kind = target["type"]
    metric_id = metric.get("id")
    if kind == "structured":
        return decode_structured(value, target)
    if kind == "label":
        if stored:
            return value if value in target["labels"] else None
        names = {normalize_label(name): code for code, name in target["labels"].items()}
        return names.get(normalize_label(value))
    if kind == "probability":
        return probability(value, binary=stored and metric_id in {"auroc", "tpr_at_fpr"})
    if kind == "number":
        number = numeric(value)
        if metric_id == "poisson_deviance_explained" and number is not None and number < 0:
            return None
        return number
    if kind == "label_sequence":
        if len(value) == target["length"] and set(value) <= set(target["alphabet"]):
            return value
        return None
    if kind == "number_list":
        quantile = metric_id in QUANTILE_METRICS
        vector = number_vector(value, 1 if quantile and stored else target["length"], stored=stored)
        if vector is None:
            return None
        if quantile:
            if stored:
                return vector[0]
            return vector if all(a <= b for a, b in zip(vector, vector[1:])) else None
        if metric_id == "poisson_deviance_explained" and min(vector) < 0:
            return None
        return vector
    if kind == "index_pairs":
        return position_pairs(value.strip(), target.get("length"), stored=stored)
    if kind == "ranked_list":
        if stored:
            return ranked_reference(value.strip(), set(candidates), metric_id)
        ranking = identifiers(value, stored=False)
        return ranking if ranking and (not candidates or set(ranking) <= set(candidates)) else None
    if not stored and metric_id == "top_k_accuracy" and metric.get("k", 1) > 1:
        if value.lstrip().startswith("["):
            choices = json_cell(value)
            if not isinstance(choices, list) or not choices or not all(isinstance(choice, str) for choice in choices):
                return None
        else:
            choices = [part.strip() for part in value.split(",")] if "," in value else [value]
        normalized = tuple(normalize_text(choice, target["normalize"]) for choice in choices)
        return normalized if all(choice is not None for choice in normalized) else None
    return normalize_text(value, target["normalize"])


def structured_payload(value):
    value = value.strip()
    fence = CODE_FENCE.fullmatch(value)
    return fence[2].strip() if fence else value


def decode_structured(value, target, *, prefix=False):
    if target["format"] == "file":
        return value if len(value.encode("utf-8")) <= target.get("max_bytes", ANSWER_FILE_LIMIT) else None
    limit = target.get("max_chars", 20000)
    if not prefix:
        value = structured_payload(value)
    if not value or (not prefix and len(value) > limit):
        return None
    if target["format"] == "text":
        return value
    try:
        decoder = json.JSONDecoder(object_pairs_hook=unique_object)
        if prefix:
            parsed, _ = decoder.raw_decode(value[:limit])
        else:
            parsed = decoder.decode(value)
        json_text(parsed)  # Reject values that cannot travel through the scorer's JSON protocol.
    except (ValueError, RecursionError):
        return None
    return parsed if parsed is not None else JSON_NULL


def read_records(path, card, *, examples=False):
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        require(header and len(set(header)) == len(header) and all(header),
                f"{path}: missing, empty, or duplicate CSV headers")
        target = card["target"]
        metric = card["metric"]
        required = {"id", target["column"]}
        required.update(target[key] for key in ("candidates_column",) if key in target)
        if not examples:
            required.update(metric[key] for key in ("group_by", "scale_column") if key in metric)
            required.update(scoring_columns(card))
            if "strata" in card["split"]:
                required.add(card["split"]["strata"])
        for obs in card["observations"]:
            required.update(observation_columns(obs))
        missing = sorted(required.difference(header))
        require(not missing, f'{path}: missing columns {", ".join(missing)}')
        records, seen = [], set()
        for row in reader:
            require(None not in row and None not in row.values(), f"{path}:{reader.line_num}: incorrect column count")
            source_id = row["id"]
            string(source_id, f"{path}:{reader.line_num}: id", one_line=True)
            require(source_id == source_id.strip(), f"{path}:{reader.line_num}: surrounding whitespace in id")
            require(source_id.casefold() not in seen, f"{path}:{reader.line_num}: duplicate id {source_id!r}")
            seen.add(source_id.casefold())
            locator = f"{path}:{reader.line_num}"
            candidates = ()
            if "candidates_column" in target:
                candidates = identifiers(row[target["candidates_column"]])
                require(candidates, f"{locator}: invalid or duplicate ranked candidates")
            if not examples and "group_by" in metric:
                string(row[metric["group_by"]], f'{locator}: metric.group_by value', one_line=True)
            if not examples and "scale_column" in metric:
                scale = numeric(row[metric["scale_column"]].strip())
                require(scale is not None and scale > 0, f"{locator}: MASE scale must be positive and finite")
            value = row[target["column"]]
            valid = decode_target(value, target, metric, candidates, stored=True)
            require(valid is not None, f'{locator}: invalid target {target["column"]} value {value!r}')
            records.append(row)
    if examples:
        return records
    split = card["split"]
    size = len(records)
    require(size == split["test_units_total"] or
            (split["test_units_total"] > 5000 and split["sample"] <= size <= 5000),
            f"{path}: {size} rows conflict with split.test_units_total and split.sample")
    return records


def sample_records(records, split):
    ordered = sorted(records, key=lambda row: row["id"])
    rng = random.Random(split["seed"])
    size = split["sample"]
    if size == len(ordered):
        return ordered
    if "strata" not in split:
        return sorted(rng.sample(ordered, size), key=lambda row: row["id"])

    groups = defaultdict(list)
    for row in ordered:
        groups[row[split["strata"]]].append(row)
    keys = sorted(groups)
    quotas = {key: divmod(size * len(groups[key]), len(ordered)) for key in keys}
    remaining = size - sum(whole for whole, _ in quotas.values())
    # Allocate fractional ties in a reproducible, seed-dependent order.
    rng.shuffle(keys)
    keys.sort(key=lambda key: quotas[key][1], reverse=True)
    selected = []
    for index, key in enumerate(keys):
        selected.extend(rng.sample(groups[key], quotas[key][0] + (index < remaining)))
    return sorted(selected, key=lambda row: row["id"])


def choose_examples(rows, card):
    spec = card["examples"]
    k = spec["k"]
    require(len(rows) >= k, f'{spec["file"]}: {len(rows)} rows cannot supply examples.k of {k}')
    shuffled = list(rows)
    random.Random(spec["seed"]).shuffle(shuffled)
    target = card["target"]
    if target["type"] != "label":
        return shuffled[:k]

    by_label = defaultdict(list)
    for row in shuffled:
        by_label[row[target["column"]]].append(row)
    groups = deque(iter(by_label[label]) for label in sorted(by_label))
    chosen = []
    while len(chosen) < k:
        group = groups.popleft()
        row = next(group, None)
        if row is not None:
            chosen.append(row)
            groups.append(group)
    return chosen


def answer_instruction(target, metric=None):
    metric = metric or {}
    kind = target["type"]
    if kind == "structured":
        return target["instructions"]
    if kind == "label":
        names = sorted(target["labels"].values(), key=str.casefold)
        return "\n".join(["Allowed answers (choose one):", *(f"- {name}" for name in names)])
    if kind == "probability":
        return "Give a probability between 0 and 1, inclusive."
    if kind == "number":
        return "Give a single number."
    if kind == "label_sequence":
        alphabet = " ".join(target["alphabet"])
        return f'Give one symbol per position, {target["length"]} symbols in total, from: {alphabet}.'
    if kind == "number_list":
        if metric.get("id") in QUANTILE_METRICS:
            levels = ", ".join(map(str, metric["quantiles"]))
            return f"Give {target['length']} comma-separated numbers for quantile levels {levels}, in that order."
        order = f' in this order: {", ".join(target["names"])}' if "names" in target else ""
        return f'Give {target["length"]} comma-separated numbers{order}.'
    if kind == "index_pairs":
        bounds = f' from 1 to {target["length"]}' if "length" in target else " starting at 1"
        return f"Give comma-separated i-j pairs with positions{bounds}, or none if there are no pairs."
    if kind == "ranked_list":
        return f'Give up to {metric["k"]} candidate identifiers in rank order, separated by commas.'
    if metric.get("id") == "top_k_accuracy" and metric["k"] > 1:
        return f'Give up to {metric["k"]} text answers in rank order as a JSON array of strings.'
    return "Give one text answer on a single line."


def observation_heading(obs):
    if obs["kind"] == "series":
        return f'{obs["name"]}\nsample\t{obs["name"]}\n'
    return f'{obs["name"]}: ' if obs["kind"] == "value" else f'{obs["name"]}\n'


def encode_observation(obs, record):
    values = [record[column] for column in observation_columns(obs)]
    if obs["kind"] == "series":
        start = obs["columns"]["start"]
        body = "\n".join(f"{index}\t{value}" for index, value in enumerate(values, start))
    else:
        body = values[0]
    return observation_heading(obs) + body


def attachment_path(folder, relative):
    string(relative, "attachment path", one_line=True)
    path = Path(relative)
    require(path.parts and not path.is_absolute() and ".." not in path.parts,
            f"attachment path must be relative to attachments/: {relative}")
    root = folder.resolve() / "attachments"
    resolved = root / path
    require(root.resolve().is_relative_to(folder.resolve()) and
            resolved.resolve().is_relative_to(root.resolve()), f"attachment escapes {root}: {relative}")
    require(resolved.is_file(), f"Cannot proceed - required data file not found: {resolved}")
    return resolved


def attachment_media_type(obs, path):
    if obs["kind"] == "file":
        return obs["media_type"].lower()
    kind = mimetypes.guess_type(path)[0]
    require(kind and kind.startswith("image/"), f"cannot determine image media type for {path}")
    return kind


def record_attachments(folder, observations, records, selected):
    if not observations:
        return {}
    selected_ids = {record["id"] for record in selected}
    hashes, result = {}, {}
    for record in records:
        items = []
        for obs in observations:
            relative = record[obs["column"]]
            if relative not in hashes:
                path = attachment_path(folder, relative)
                hashes[relative] = {"bytes": path.stat().st_size, "sha256": sha_file(path)}
            media_type = attachment_media_type(obs, relative)
            items.append({"name": obs["name"], "path": relative, "media_type": media_type, **hashes[relative]})
        if record["id"] in selected_ids:
            result[record["id"]] = items
    return result


def sandbox_filename(index, attachment):
    extensions = {
        "text/csv": ".csv", "text/tab-separated-values": ".tsv", "text/plain": ".txt",
        "application/json": ".json", "image/png": ".png", "image/jpeg": ".jpg",
        "image/gif": ".gif", "image/webp": ".webp", "application/pdf": ".pdf",
    }
    suffix = "".join(Path(attachment["path"]).suffixes)
    if not re.fullmatch(r"(\.[A-Za-z0-9]{1,12}){1,3}", suffix):
        suffix = ""
    return f"attachment-{index:02d}{extensions.get(attachment['media_type'], suffix)}"


def attachment_block(card, row):
    specs = [obs for obs in card["observations"] if obs["kind"] in ATTACHMENT_KINDS]
    if not specs:
        return ""
    if row["view"] == "metadata":
        return "Record attachments are withheld.\n\n"
    lines = ["Attachments:"]
    for index, (obs, attachment) in enumerate(zip(specs, row["attachments"], strict=True), 1):
        name = attachment["name"]
        if card.get("track", "direct") == "workbench":
            name += f" ({sandbox_filename(index, attachment)})"
        lines.append(f'- {name}: {obs["describe"]}')
    return "\n".join(lines) + "\n\n"


def presentation_order(card, records):
    seed = card.get("presentation", {}).get("shuffle_seed")
    if seed is None:
        return records
    domain = card["id"].removesuffix("-k8")
    return sorted(records, key=lambda r: sha_bytes(json_text([domain, seed, r["id"]]).encode()))


def prompt_header(card, unit_id):
    if card.get("presentation", {}).get("blind"):
        return f'Unit: {card["unit"]}\nContext: {card["context"]}\n\n'
    return f'Unit {unit_id}: {card["unit"]}\nContext: {card["context"]}\n\n'


def candidate_line(candidates):
    return f'Candidates: {json_text(list(candidates))}\n' if candidates else ""


def prompt_edges(card, unit_id, candidates=(), length=None):
    prefix = prompt_header(card, unit_id)
    options = candidate_line(candidates)
    instruction = answer_instruction(card["target"], card["metric"])
    if card.get("presentation", {}).get("length_column"):
        require(type(length) is int and length > 0, "missing sequence length")
        instruction = instruction.replace("{length}", str(length))
    suffix = f'{options}Question: {card["question_text"]}\n{instruction}\n{final_instruction(card)}'
    return prefix, suffix


def final_instruction(card):
    workbench = card.get("track", "direct") == "workbench"
    if workbench:
        preamble = ("You may use local files and run code in the working directory. "
                    "Do not use the network.")
    else:
        preamble = "Answer from the information given. Do not use tools, code or the internet."
    if card["target"]["type"] == "structured":
        if card["target"]["format"] == "file":
            extension = card["target"].get("extension")
            filename = f"answer.{extension}" if extension else "answer.<extension>"
            return f"{preamble} Write your answer as one UTF-8 file named {filename} in the working directory."
        return (preamble + " "
                "Write your answer below the ANSWER: line. End your response there or follow "
                "the answer with a line containing only END.\nANSWER:")
    if workbench:
        return preamble + " Give your best estimate even when you are uncertain. Finish with one line: ANSWER: <value>"
    return FINAL_LINE


def inline_observations(card, record):
    return [encode_observation(obs, record) for obs in card["observations"] if obs["kind"] not in ATTACHMENT_KINDS]


def make_bundle(card, selected, manifests):
    prompts, units = [], {}
    target, metric = card["target"], card["metric"]
    for index, record in enumerate(selected, 1):
        unit_id = f"u{index:03d}"
        entry = units[unit_id] = {"source_id": record["id"], "target": record[target["column"]]}
        if "candidates_column" in target:
            entry["candidates"] = sorted(identifiers(record[target["candidates_column"]]))
        if "group_by" in metric:
            entry["group"] = record[metric["group_by"]]
        if "scale_column" in metric:
            entry["scale"] = numeric(record[metric["scale_column"]].strip())
        if "scorer" in metric:
            entry["meta"] = {column: record[column] for column in metric["scorer"].get("columns", ())}
        column = card.get("presentation", {}).get("length_column")
        length = len(record[column]) if column else None
        prefix, suffix = prompt_edges(card, unit_id, entry.get("candidates", ()), length)
        observations = inline_observations(card, record)
        for view in VIEWS:
            row = {"task_id": card["id"], "version": card["version"], "view": view, "item_id": unit_id}
            if column:
                row["sequence_length"] = length
            if manifests:
                row["attachments"] = manifests[record["id"]] if view == "record" else []
            body = attachment_block(card, row) + suffix
            if view == "record":
                body = "\n\n".join([*observations, body])
            row["prompt"] = prefix + body
            prompts.append(row)
    return prompts, {"task_id": card["id"], "version": card["version"],
                     "seed": card["split"]["seed"], "units": units}


def example_answer(card, row, candidates):
    target, metric = card["target"], card["metric"]
    kind = target["type"]
    value = row[target["column"]]
    if kind == "label":
        return target["labels"][value]
    if kind == "structured":
        return value if target["format"] == "file" else structured_payload(value)
    if kind == "text_exact" and metric["id"] == "top_k_accuracy" and metric["k"] > 1:
        return json_text([value])
    if kind in {"number_list", "index_pairs", "ranked_list"}:
        key = decode_target(value, target, metric, candidates, stored=True)
        if kind == "index_pairs":
            return ", ".join(f"{left}-{right}" for left, right in sorted(key)) or "none"
        if kind == "ranked_list":
            ranking = sorted(key, key=lambda item: (-key[item], item)) if isinstance(key, dict) else key
            require(ranking, f'example {row["id"]!r} has no ranked answer')
            return ", ".join(ranking[:metric["k"]])
        if metric["id"] in QUANTILE_METRICS:
            # A known outcome gives the same value at every quantile.
            key = [key] * target["length"]
        return ", ".join(map(str, key))
    return value


def render_example(card, row):
    target = card["target"]
    candidates = sorted(identifiers(row[target["candidates_column"]])) if "candidates_column" in target else ()
    separator = "\n" if target["type"] == "structured" else " "
    answer = f"{candidate_line(candidates)}Answer:{separator}{example_answer(card, row, candidates)}"
    return "\n\n".join([*inline_observations(card, row), answer])


def fit_examples(card, prompts, chosen, checks):
    limit = card.get("limits", {}).get("prompt_chars", PROMPT_CHAR_LIMIT)
    longest = max(len(row["prompt"]) for row in prompts if row["view"] == "record")
    header, footer, separator = "Examples\n\n", "\n\nNow the unit to answer\n\n", "\n\n"
    available = limit - longest - len(header) - len(footer)
    rendered, ids = [], []
    for row in chosen:
        example = render_example(card, row)
        cost = len(example) + (len(separator) if rendered else 0)
        if cost > available:
            break
        available -= cost
        rendered.append(example)
        ids.append(row["id"])
    require(rendered, f"cannot fit even one worked example within limits.prompt_chars ({limit})")
    checks["examples_used"] = {"k": len(ids), "ids": ids}
    return header + separator.join(rendered) + footer


def add_examples(card, prompts, block):
    for row in prompts:
        if row["view"] == "record":
            offset = len(prompt_header(card, row["item_id"]))
            prompt = row["prompt"]
            row["prompt"] = prompt[:offset] + block + prompt[offset:]


def test_only_prompts(card, prompts, block):
    for row in prompts:
        if row["view"] == "record":
            prefix = prompt_header(card, row["item_id"])
            # Strip only the block reconstructed from source, at its exact position.
            with_examples = prefix + block
            if row["prompt"].startswith(with_examples):
                yield {**row, "prompt": prefix + row["prompt"][len(with_examples):]}
                continue
        yield row


def parse_observations(card, row, candidates=()):
    prompt, unit_id = row["prompt"], row["item_id"]
    prefix, suffix = prompt_edges(card, unit_id, candidates, row.get("sequence_length"))
    suffix = attachment_block(card, row) + suffix
    require(prompt.startswith(prefix) and prompt.endswith(suffix), "unit, context, or question differs")
    body = prompt[len(prefix):len(prompt) - len(suffix)]
    if row["view"] == "metadata":
        require(not body, "metadata view contains observations")
        return []
    observations = [obs for obs in card["observations"] if obs["kind"] not in ATTACHMENT_KINDS]
    if not observations:
        require(not body, "unexpected inline observations")
        return []
    require(body.endswith("\n\n"), "missing separator before the question")
    body = body[:-2]
    decoded = []
    for index, obs in enumerate(observations):
        heading = observation_heading(obs)
        require(body.startswith(heading), f'missing observation {obs["name"]!r}')
        body = body[len(heading):]
        if index + 1 < len(observations):
            marker = "\n\n" + observation_heading(observations[index + 1])
            require(body.count(marker) == 1, f'ambiguous or missing separator after {obs["name"]!r}')
            cell, body = body.split(marker, 1)
            body = observation_heading(observations[index + 1]) + body
        else:
            cell = body
        if obs["kind"] == "series":
            rows = cell.split("\n")
            columns = obs["columns"]
            require(len(rows) == columns["count"], f'incorrect series length for {obs["name"]!r}')
            pairs = [line.split("\t") for line in rows]
            for index, pair in enumerate(pairs, columns["start"]):
                require(len(pair) == 2 and pair[0] == str(index) and not LINE_BREAK.search(pair[1]),
                        f'invalid series row {index} for {obs["name"]!r}')
            decoded.append([value for _, value in pairs])
        else:
            require(obs["kind"] == "text" or not LINE_BREAK.search(cell), f'{obs["name"]!r} spans lines')
            decoded.append([cell])
    return decoded


def check_sources(folder, source):
    for item in source["files"]:
        path = folder / item["path"]
        require(path.resolve().is_relative_to(folder.resolve()), f"{path} resolves outside the conversion")
        require(path.is_file(), f"Cannot proceed - required data file not found: {path}")
        require(sha_file(path) == item["sha256"].lower(), f"SHA-256 mismatch: {path}")


def load_examples(folder, card, checks):
    filename = card["examples"]["file"]
    path = folder / filename
    require(path.resolve().is_relative_to(folder.resolve()), f"{path} resolves outside the conversion")
    require(path.is_file(), f"Cannot proceed - required data file not found: {path}")
    if not any(Path(item["path"]) == Path(filename) for item in checks["source_files"]):
        checks["source_files"].append({"path": filename, "sha256": sha_file(path)})
    return read_records(path, card, examples=True)


def check_examples_disjoint(card, selected, examples):
    test_ids = {row["id"].casefold() for row in selected}
    test_observations = {"\n\n".join(inline_observations(card, row)): row["id"] for row in selected}
    for row in examples:
        source_id = row["id"]
        require(source_id.casefold() not in test_ids, f"example id {source_id!r} matches a sampled test id")
        match = test_observations.get("\n\n".join(inline_observations(card, row)))
        require(match is None, f"example {source_id!r} has the same rendered observations as test id {match!r}")


def check_observation_columns(card):
    target = card["target"]
    for obs in card["observations"]:
        columns = observation_columns(obs)
        require(target["column"] not in columns,
                f'target column {target["column"]!r} occurs in observation {obs["name"]!r}')
        require("id" not in columns, f'source id occurs in observation {obs["name"]!r}')
        overlap = set(columns) & scoring_columns(card)
        require(not overlap, f'{obs["name"]!r} exposes scoring columns {", ".join(sorted(overlap))}')
    require(target.get("candidates_column") not in scoring_columns(card),
            "target.candidates_column exposes a scoring column")


def literal_pattern(words):
    alternatives = sorted(set(words) - {""}, key=lambda word: (-len(word), word))
    if not alternatives:
        return re.compile(r"(?!)")
    by_initial = defaultdict(list)
    for word in alternatives:
        by_initial[word[0].lower()].append(re.escape(word.lower()))
    pattern = "|".join("(?:" + "|".join(group) + ")" for group in by_initial.values())
    return re.compile(r"(?<![\w-])(?<!\w\.)(?:" + pattern + r")(?![\w-]|\.\w)", re.I)


@lru_cache(maxsize=1)
def english_words():
    words = {"benchmark", "calibration", "challenge", "dev", "development", "evaluation", "final", "fold",
             "holdout", "hold-out", "pilot", "private", "public", "release", "sample", "split", "test",
             "testing", "train", "training", "val", "validation"}
    try:
        with Path("/usr/share/dict/words").open(encoding="utf-8", errors="replace") as stream:
            words.update(line.strip().casefold() for line in stream)
    except OSError:
        pass
    return words


def identifier_rules(card, records):
    description = card["split"]["description"]
    source_ids = [card["id"], *(row["id"] for row in records)]
    filenames = ["records.csv", "card.json"]
    filenames.extend(Path(item["path"]).name for item in card["source"]["files"])
    if "examples" in card:
        filenames.append(Path(card["examples"]["file"]).name)
    for value in (card["source"]["url"], card["source"]["data_url"]):
        name = Path(urlsplit(value).path).name
        if Path(name).suffix:
            filenames.append(name)
    split_names = re.findall(r'["“]([^"”]+)["”]|(?<!\w)\x27([^\x27]+)\x27(?!\w)', description)
    split_names = [name for pair in split_names for name in pair if name]
    split_names += [name.rstrip(".") for name in
                    re.findall(r"\bsplit\s+(?:named|called)\s+([\w][\w.-]*)", description, re.I)]
    declared = {row.get("split", "").strip().casefold() for row in records} - {""}
    words = english_words()
    split_tokens = {name for name in [*split_names, *declared]
                    if not all(part in words for part in name.casefold().split())}
    filenames = [name for name in filenames if Path(name).suffix]
    patterns = [(category, literal_pattern(names)) for category, names in
                (("source id", source_ids), ("file name", filenames), ("split name", split_tokens))]
    return patterns, declared


def check_identifiers(card, records, prompts, grading, rules=None):
    patterns, declared = identifier_rules(card, records) if rules is None else rules
    fields_in_prompt = re.compile(r"^(?:Unit(?: u[0-9]+)?|Context|Question|split)[ \t]*[:=][ \t]*([^\r\n]*)",
                                  re.I | re.M)
    for row in prompts:
        if card.get("presentation", {}).get("blind"):
            require(not re.search(r"(?im)^Unit\s+u\d+\s*:", row["prompt"]),
                    "model-visible sample number")
        for category, pattern in patterns:
            found = pattern.search(row["prompt"])
            require(not found, f'{row["item_id"]}/{row["view"]}: {category} {found.group()!r}'
                    if found else "")
        if declared:
            values = fields_in_prompt.findall(row["prompt"])
            candidates = grading["units"][row["item_id"]].get("candidates", ())
            try:
                observations = parse_observations(card, row, candidates)
            except BenchError:
                observations = []  # The roundtrip check reports malformed prompt structure.
            values.extend(itertools.chain.from_iterable(observations))
            for value in values:
                value = value.strip().strip("\"'“”").casefold()
                require(value not in declared, f'{row["item_id"]}/{row["view"]}: split name {value!r}')


def check_target_leak(card, grading, prompts):
    target, metric = card["target"], card["metric"]
    names = (target["column"], *TARGET_FIELD_ALIASES)
    names = "|".join(re.escape(name) for name in sorted(set(names), key=len, reverse=True))
    field = re.compile(r'(?<!\w)(?:' + names + r''')(?!\w)["']?(?:[ \t]*[:=][ \t]*|\t+| *\r?\n *)["']?[ \t]*''',
                       re.I)
    for row in prompts:
        entry = grading["units"][row["item_id"]]
        gold = entry["target"]
        candidates_in_record = entry.get("candidates", ())
        if target["type"] == "structured":
            expected = decode_structured(gold, target)
            prompt = row["prompt"].removesuffix(final_instruction(card))
            for match in field.finditer(prompt):
                # Recover a double quote consumed by the generic label matcher.
                start = match.end()
                rest = prompt[start:].lstrip()
                if target["format"] == "json":
                    if prompt[match.start():start].rstrip().endswith('"'):
                        rest = '"' + rest
                    try:
                        _, end = json.JSONDecoder().raw_decode(rest)
                    except (ValueError, RecursionError):
                        continue
                    actual = decode_structured(rest[:end], target)
                    leak = actual is not None and actual == expected
                else:
                    leak = bool(expected and literal_pattern([expected]).match(rest))
                require(not leak,
                        f'{row["item_id"]}/{row["view"]}: target presented as a labelled field')
            continue
        if target["type"] not in ("label", "number", "probability"):
            prompt = row["prompt"].removesuffix(final_instruction(card))
            matches = list(field.finditer(prompt))
            if not matches:
                continue
            expected = decode_target(gold, target, metric, candidates_in_record, stored=True)
            if target["type"] == "text_exact" and target["normalize"] == "none":
                expected = expected.strip()
            for match in matches:
                line = prompt[match.end():].split("\n", 1)[0].strip()
                for value in (line, line.rstrip(".;"), line.strip("\"'")):
                    answer = decode_target(value, target, metric, candidates_in_record, stored=True)
                    if answer is None and metric["id"] in QUANTILE_METRICS:
                        answer = numeric(value)
                    if answer is None:
                        answer = decode_target(value, target, metric, candidates_in_record)
                    require(answer is None or answer != expected,
                            f'{row["item_id"]}/{row["view"]}: target presented as a labelled field')
            continue
        if target["type"] == "label":
            values = [gold, target["labels"][gold]]
            pattern = "|".join(r"\s+".join(re.escape(part) for part in value.split()) for value in values)
            candidates = re.compile(r"(?:" + pattern + r")(?![\w-])", re.I)
        else:
            candidates = re.compile(NUMBER + r"(?![\w.])")
        for match in field.finditer(row["prompt"]):
            value = candidates.match(row["prompt"], match.end())
            if value is None:
                continue
            leak = target["type"] == "label"
            if not leak:
                try:
                    leak = Decimal(value.group()) == Decimal(gold)
                except InvalidOperation:
                    leak = value.group() == gold
            require(not leak, f'{row["item_id"]}/{row["view"]}: target presented as a labelled field')


def check_scoring_leak(card, records_by_unit, prompts):
    patterns = {
        column: re.compile(r"(?<!\w)" + re.escape(column) +
                           r"""(?!\w)["']?(?:[ \t]*[:=\t][ \t]*|[ \t]*\r?\n[ \t]*)""", re.I)
        for column in sorted(scoring_columns(card))
    }
    for row in prompts:
        record = records_by_unit[row["item_id"]]
        for column, field in patterns.items():
            value = record[column].strip()
            if not value:
                continue
            for match in field.finditer(row["prompt"]):
                rest = row["prompt"][match.end():]
                quoted = (json_text(value), "'" + value + "'")
                require(not rest.startswith(quoted) and not literal_pattern([value]).match(rest),
                        f'{row["item_id"]}/{row["view"]}: scoring column {column!r} presented as a labelled field')


def attachment_text(path, attachment):
    media_type = attachment["media_type"]
    subtype = media_type.partition("/")[2]
    if attachment["bytes"] >= TEXT_ATTACHMENT_LIMIT:
        return None
    text = (media_type.startswith("text/") or subtype in {
        "json", "xml", "ndjson", "x-ndjson", "javascript", "yaml", "x-yaml", "x-sh",
    } or subtype.endswith(("+json", "+xml")))
    if not text:
        return None
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return data.decode("utf-32")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig", errors="replace")


def check_text_attachments(folder, card, records, selected_by_unit, prompts, grading, searched):
    private_columns = {name.casefold() for name in (card["target"]["column"], *scoring_columns(card))}
    rules = identifier_rules(card, records)

    @lru_cache(maxsize=4)
    def contents_for(relative, media_type, size):
        return attachment_text(attachment_path(folder, relative), {"media_type": media_type, "bytes": size})

    for row in prompts:
        for attachment in row.get("attachments", ()):
            relative = attachment["path"]
            media_type = attachment["media_type"]
            contents = contents_for(relative, media_type, attachment["bytes"])
            if contents is None:
                continue
            item_id = row["item_id"]
            searched.append({"item_id": item_id, "name": attachment["name"], "path": relative})
            search_row = {"item_id": item_id, "view": f"attachment {relative}", "prompt": contents}
            check_identifiers(card, records, [search_row], grading, rules)
            check_target_leak(card, grading, [search_row])
            check_scoring_leak(card, selected_by_unit, [search_row])
            if media_type in ("text/csv", "text/tab-separated-values"):
                lines = csv.reader(io.StringIO(contents), delimiter="," if media_type == "text/csv" else "\t")
                header = [column.strip().casefold() for column in next(lines, ())]
                leaked = sorted(set(header) & private_columns)
                require(not leaked, f"{item_id}/attachment {relative}: exposes private columns {', '.join(leaked)}")
                aliases = [(index, name) for index, name in enumerate(header) if name in TARGET_FIELD_ALIASES]
                if aliases:
                    cells = ({**search_row, "prompt": f"{name}: {cells[index]}"}
                             for cells in lines for index, name in aliases if index < len(cells))
                    check_target_leak(card, grading, cells)


def check_roundtrip(card, selected, prompts):
    for row, record in zip(prompts, itertools.chain.from_iterable((record, record) for record in selected)):
        try:
            candidate_column = card["target"].get("candidates_column")
            candidates = sorted(identifiers(record[candidate_column])) if candidate_column is not None else ()
            if column := card.get("presentation", {}).get("length_column"):
                require(row.get("sequence_length") == len(record[column]), "incorrect sequence length")
            parsed = parse_observations(card, row, candidates)
            expected = ([[record[column] for column in observation_columns(obs)] for obs in card["observations"]
                         if obs["kind"] not in ATTACHMENT_KINDS]
                        if row["view"] == "record" else [])
            require(parsed == expected, "observation differs from its source string")
        except BenchError as error:
            raise BenchError(f'{row["item_id"]}/{row["view"]}: {error}') from error


def check_prompt_budget(card, prompts):
    if card.get("track", "direct") == "direct":
        limit = card.get("limits", {}).get("prompt_chars", PROMPT_CHAR_LIMIT)
        for row in prompts:
            size = len(row["prompt"])
            require(size <= limit, f'{row["item_id"]}/{row["view"]}: {size} characters exceeds {limit}')


def check_bar(bar, path, metric):
    require(isinstance(bar, dict), f"{path} must be declared")
    require(finite_number(bar["score"]), f"{path}.score must be a finite number")
    score = bar["score"]
    if metric in {"accuracy", "balanced_accuracy", "macro_f1", "auroc", "f1", "tpr_at_fpr",
                  "pair_f1", "position_accuracy"} | RANK_METRICS:
        require(0 <= score <= 1, f"{path}.score must be between 0 and 1")
    if metric in LOWER_METRICS:
        require(score >= 0, f"{path}.score must be nonnegative")
    if "kind" in bar:
        string(bar["kind"], f"{path}.kind", one_line=True)
        return
    for key in ("name", "locator", "snippet"):
        string(bar[key], f"{path}.{key}")
    url(bar["url"], f"{path}.url")
    numbers = re.finditer(r"(?<![\w.])(" + NUMBER + r")(?![\w.])(\s*%)?", bar["snippet"])
    expected = Decimal(str(score))
    matched = False
    for match in numbers:
        value = Decimal(match[1])
        matched |= value / 100 == expected if match[2] else value == expected
    require(matched, f"{path}.snippet must contain its score as a number or percentage")


def check_floor(bar, card, records):
    metric, target = card["metric"], card["target"]
    metric_id = metric["id"]
    check_bar(bar, "bars.floor", metric_id)
    if bar["kind"] != "chance by definition":
        return
    if metric_id in CORRELATIONS | {"mcc", "position_mcc", "cohen_kappa"}:
        expected = 0
    elif metric_id == "auroc":
        expected = 0.5
    elif metric_id == "tpr_at_fpr":
        expected = metric["fpr"]
    elif metric_id == "balanced_accuracy":
        expected = 1 / len(target["labels"])
    elif ((metric_id == "accuracy" and target["type"] == "label") or metric_id == "position_accuracy"):
        if metric_id == "accuracy":
            classes = target["labels"]
            counts = Counter(row[target["column"]] for row in records)
        else:
            classes = target["alphabet"]
            counts = Counter(itertools.chain.from_iterable(row[target["column"]] for row in records))
        frequencies = {counts[label] for label in classes}
        require(len(frequencies) == 1 and 0 not in frequencies,
                "bars.floor.kind chance by definition requires equally frequent classes for accuracy")
        expected = 1 / len(classes)
    else:
        raise BenchError(f"bars.floor.kind chance by definition is unsupported for {metric_id}")
    require(math.isclose(bar["score"], expected, rel_tol=1e-12, abs_tol=1e-15),
            f"bars.floor.score for {metric_id} chance by definition must be {expected}")


def decode_prediction_cell(value, card, entry):
    target, metric = card["target"], card["metric"]
    candidates = entry.get("candidates", ())
    answer = decode_target(value, target, metric, candidates)
    if answer is not None:
        return answer
    if target["type"] in ("label", "index_pairs"):
        return decode_target(value, target, metric, candidates, stored=True)
    if target["type"] == "number_list":
        vector = number_vector(value, target["length"], stored=True)
        if vector is not None:
            return decode_target(",".join(map(str, vector)), target, metric, candidates)
    if target["type"] == "ranked_list":
        ranking = identifiers(value)
        if ranking:
            return decode_target(",".join(ranking), target, metric, candidates)
    return None


def floor_predictions(floor, card, units, selected, keys):
    plan = floor["answers"]
    strategy = plan["strategy"]
    if strategy == "shuffled_key":
        answers = list(keys.values())
        random.Random(plan["seed"]).shuffle(answers)
        return dict(zip(units, answers))
    if strategy == "column":
        return {unit: decode_prediction_cell(record[plan["column"]], card, entry)
                for (unit, entry), record in zip(units.items(), selected)}
    value = plan["value"]
    if isinstance(value, str) and card["target"].get("format") != "json":
        cell = value
    else:
        cell = json_text(value)
    return {unit: decode_prediction_cell(cell, card, entry) for unit, entry in units.items()}


def stored_keys(card, units):
    return {unit: decode_target(entry["target"], card["target"], card["metric"],
                                entry.get("candidates", ()), stored=True)
            for unit, entry in units.items()}


def scorer_value(value):
    if value is JSON_NULL:
        return None
    return sorted(value) if isinstance(value, frozenset) else value


def command_scores(folder, metric, entries, resamples=None):
    scorer = metric["scorer"]
    command = shlex.join(scorer["argv"])
    payload = {"units": entries}
    if resamples:
        payload["resamples"] = resamples
    helper_dir = str(Path(__file__).resolve().parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [helper_dir, os.environ.get("PYTHONPATH")]))}
    stderr = ""
    try:
        with tempfile.TemporaryDirectory(prefix="rawbench-score-") as temporary:
            input_path = Path(temporary).resolve() / "input.json"
            output_path = input_path.with_name("output.json")
            input_path.write_bytes(json_bytes(payload))
            result = subprocess.run([*scorer["argv"], str(input_path), str(output_path)],
                                    cwd=folder, env=env, capture_output=True, encoding="utf-8",
                                    errors="replace", timeout=scorer.get("timeout", 600))
            stderr = result.stderr
            require(result.returncode == 0, f"exited with status {result.returncode}")
            data = load_json(output_path)
            fields(data, "scorer output", ("score",), ("per_unit", "resample_scores"))
            mean = scorer["aggregation"] == "mean"
            require(finite_number(data["score"]) or (not mean and data["score"] is None),
                    "score must be finite or undefined for a pooled scorer")
            if mean:
                ids = {entry["item_id"] for entry in entries}
                per_unit = data.get("per_unit")
                require(isinstance(per_unit, dict) and per_unit.keys() == ids and
                        all(map(finite_number, per_unit.values())),
                        "per_unit must contain one finite score per submitted unit")
            if resamples:
                draws = data.get("resample_scores")
                require(isinstance(draws, list) and len(draws) == len(resamples) and
                        all(value is None or finite_number(value) for value in draws),
                        "expected one finite or undefined resample_scores value per resample")
            return data
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        if isinstance(error, subprocess.TimeoutExpired):
            stderr = error.stderr or ""
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            detail = f"timed out after {scorer.get('timeout', 600):g} seconds"
        else:
            detail = str(error)
        first_line = stderr.splitlines()[0] if stderr.splitlines() else ""
        raise BenchError(f"scorer {command}: {detail}" + (f": {first_line}" if first_line else "")) from error


def native_result(folder, metric, units, keys, items, answers, resamples=None):
    mean = metric["scorer"]["aggregation"] == "mean"
    entries = [{"item_id": unit, "answer": scorer_value(answers[unit]), "key": scorer_value(keys[unit]),
                "meta": units[unit]["meta"]}
               for unit in items if not mean or answers[unit] is not None]
    result = command_scores(folder, metric, entries, resamples) if entries else {}
    if mean:
        per_unit = result.get("per_unit", {})
        values = {unit: per_unit.get(unit, metric["missing"]) for unit in items}
        return defined_mean(values.values()), values
    return result.get("score"), result.get("resample_scores", [])


def builtin_estimate(card, units, keys, items, answers, second=None, *, replicates=BOOTSTRAP_REPLICATES):
    target, metric = card["target"], card["metric"]
    if metric["id"] == "f1":
        metric = {**metric, "positive": positive_code(metric["positive"], target)}
    return estimate(metric, [keys[unit] for unit in items], [answers[unit] for unit in items],
                    tuple(sorted(target.get("labels", ()))),
                    [second[unit] for unit in items] if second is not None else None,
                    groups=[units[unit]["group"] for unit in items] if "group_by" in metric else None,
                    scales=[units[unit]["scale"] for unit in items] if "scale_column" in metric else None,
                    replicates=replicates)


def includes_unparseable(target):
    return target["type"] in {"label", "label_sequence", "index_pairs", "ranked_list", "text_exact"}


def measured_bar(folder, card, units, keys, answers):
    if "scorer" in card["metric"]:
        value, _ = native_result(folder, card["metric"], units, keys, units, answers)
    else:
        items = [unit for unit in units if answers[unit] is not None or includes_unparseable(card["target"])]
        value = builtin_estimate(card, units, keys, items, answers, replicates=0)["value"]
    require(value is not None, "score is undefined on the sample")
    return value


def check_measured_bars(folder, card, grading, selected, checks, gate):
    metric, bars = card["metric"], card["bars"]
    native = "scorer" in metric
    floor = bars["floor"] or {}
    specialist = bars["specialist"] or {}
    if not (native or "answers" in floor or "predictions_column" in specialist):
        return
    units = grading["units"]
    keys = stored_keys(card, units)

    def measure(name, answers, expected, tolerance):
        score = measured_bar(folder, card, units, keys, answers)
        if name == "reproduction":
            checks["specialist"] = {"on_sample": score}
        else:
            checks[name] = {"score": score}
        if expected is not None and tolerance is not None:
            require(abs(score - expected) <= tolerance,
                    f"sample score {score} differs from {expected} by more than {tolerance:g}")

    if native:
        gate("oracle", lambda: measure("oracle", keys, metric["best"], metric.get("best_tolerance", 1e-9)))
    if "answers" in floor:
        gate("floor", lambda: measure("floor", floor_predictions(floor, card, units, selected, keys),
                                      floor.get("score"), floor.get("tolerance", 1e-6)))
    if "predictions_column" in specialist:
        column = specialist["predictions_column"]
        gate("reproduction", lambda: measure(
            "reproduction", {unit: decode_prediction_cell(record[column], card, entry)
                             for (unit, entry), record in zip(units.items(), selected)},
            specialist["score"], specialist.get("tolerance")))


def read_prompt_bundle(path, expected):
    raw = path.read_bytes()
    rows = [json.loads(line, object_pairs_hook=unique_object) for line in raw.split(b"\n") if line]
    require(len(rows) == len(expected), f"{path}: incorrect prompt count")
    for actual, spec in zip(rows, expected):
        fields(actual, "prompt", spec.keys())
        require(all(actual[key] == spec[key] for key in spec if key != "prompt"),
                f'{path}: invalid prompt identity for {spec["item_id"]}/{spec["view"]}')
        string(actual["prompt"], "prompt.prompt")
    return rows, raw


def evaluate(folder, *, mode, allow_missing=False, record_failures=True):
    checks = {"gates": {}, "allow_missing_specialist": allow_missing}
    gates = checks["gates"]

    def gate(name, call):
        try:
            result = call()
        except (ValueError, TypeError, OSError, csv.Error, OverflowError) as error:
            gates[name] = {"status": "fail", "detail": str(error)}
            return None
        gates[name] = {"status": "pass"}
        return result

    def schema():
        card = load_json(folder / "card.json")
        validate_card(card)
        return card

    card = gate("schema", schema)
    if card is not None:
        gate("source_sha256", lambda: check_sources(folder, card["source"]))
        checks["source_files"] = list(card["source"]["files"])
        examples = gate("examples", lambda: load_examples(folder, card, checks)) if "examples" in card else None
        gate("target_not_observed", lambda: check_observation_columns(card))
        specialist = card["bars"]["specialist"]
        metric = card["metric"]["id"]
        if specialist is None:
            gates["specialist_evidence"] = {"status": "waived", "detail": "specialist score is missing"}
        else:
            gate("specialist_evidence", lambda: check_bar(specialist, "bars.specialist", metric))
        if card["bars"]["human"] is not None:
            gate("human_evidence", lambda: check_bar(card["bars"]["human"], "bars.human", metric))

        records = gate("records", lambda: read_records(folder / "records.csv", card))
        floor = card["bars"]["floor"]
        if floor is not None and "answers" in floor:
            if "score" in floor:
                gate("floor_declared", lambda: check_bar(floor, "bars.floor", metric))
        elif records is not None:
            gate("floor_declared", lambda: check_floor(floor, card, records))
        else:
            gate("floor_declared", lambda: check_bar(floor, "bars.floor", metric))
        if records is not None:
            selected = presentation_order(card, sample_records(records, card["split"]))
            attachments = [obs for obs in card["observations"] if obs["kind"] in ATTACHMENT_KINDS]
            manifests = (gate("attachments", lambda: record_attachments(folder, attachments, records, selected))
                         if attachments else {})
        if records is not None and manifests is not None:
            expected, grading = make_bundle(card, selected, manifests)
            example_block = None
            if examples is not None:
                gate("examples_disjoint", lambda: check_examples_disjoint(card, selected, examples))
                example_block = gate("examples_fit", lambda: fit_examples(
                    card, expected, choose_examples(examples, card), checks))
                if example_block is not None:
                    add_examples(card, expected, example_block)
            selected_by_unit = dict(zip(grading["units"], selected))
            checks.update({"seed": card["split"]["seed"], "units": list(grading["units"]),
                           "records_sha256": sha_file(folder / "records.csv"),
                           "card_sha256": sha_file(folder / "card.json")})
            if mode == "build":
                prompts, prompts_raw = expected, jsonl_bytes(expected)
            else:
                loaded = gate("prompt_structure", lambda: read_prompt_bundle(folder / "prompts.jsonl", expected))
                prompts, prompts_raw = loaded if loaded else (None, None)
                grading_raw = json_bytes(grading)
                gate("saved_grading", lambda: require((folder / "grading.json").read_bytes() == grading_raw,
                                                      "grading.json differs from the rebuilt answer key"))
            if prompts is not None:
                test_prompts = list(test_only_prompts(card, prompts, example_block)) if example_block else prompts
                gate("no_identifiers", lambda: check_identifiers(card, records, test_prompts, grading))
                gate("no_labelled_target", lambda: check_target_leak(card, grading, test_prompts))
                if scoring_columns(card):
                    gate("no_scoring_columns", lambda: check_scoring_leak(card, selected_by_unit, test_prompts))
                if attachments:
                    checks["attachments_searched"] = []
                    gate("no_attachment_leaks", lambda: check_text_attachments(
                        folder, card, records, selected_by_unit, prompts, grading, checks["attachments_searched"]))
                gate("observation_roundtrip", lambda: check_roundtrip(card, selected, test_prompts))
                gate("token_budget", lambda: check_prompt_budget(card, prompts))
                checks["max_estimated_tokens"] = round(max(len(row["prompt"]) for row in prompts) / 3.5, 3)
                checks["prompts_sha256"] = sha_bytes(prompts_raw)
                checks["grading_sha256"] = sha_bytes(json_bytes(grading))
                if mode == "check":
                    gate("saved_prompts", lambda: require(prompts_raw == jsonl_bytes(expected),
                                                          "prompts.jsonl differs from the deterministic build"))
            if not any(value["status"] == "fail" for value in gates.values()):
                check_measured_bars(folder, card, grading, selected, checks, gate)

    failures = [f'{name}: {value["detail"]}' for name, value in gates.items() if value["status"] == "fail"]
    if mode == "check":
        build_checks = {**checks, "gates": {name: status for name, status in gates.items()
                                           if name not in ("prompt_structure", "saved_grading", "saved_prompts")}}
        if not failures:
            gate("saved_checks", lambda: require((folder / "checks.json").read_bytes() == json_bytes(build_checks),
                                                 "checks.json differs from the rerun gates"))
            if gates["saved_checks"]["status"] == "fail":
                failures.append(f'saved_checks: {gates["saved_checks"]["detail"]}')
    if failures:
        if mode == "build" or (record_failures and any(
                gates.get(name, {}).get("status") == "fail" for name in ("oracle", "floor", "reproduction"))):
            atomic_write(folder / "checks.json", json_bytes(checks))
        raise BenchError("\n".join(failures))

    if mode == "build":
        atomic_write(folder / "prompts.jsonl", prompts_raw)
        atomic_write(folder / "grading.json", json_bytes(grading))
        atomic_write(folder / "checks.json", json_bytes(checks))
    return card, prompts, grading, checks


def verified_conversion(folder):
    checks = load_json(folder / "checks.json")
    require(isinstance(checks, dict), "checks.json must contain an object")
    return evaluate(folder, mode="check", allow_missing=checks.get("allow_missing_specialist") is True,
                    record_failures=False)


def parse_answer(response, target, metric=None, candidates=()):
    if target["type"] == "structured":
        if target["format"] == "file":
            return None
        # The prompt ends with the ANSWER: line, so a response that does not repeat it is the answer.
        markers = list(STRUCTURED_ANSWER.finditer(response))
        start = markers[-1].end() if markers else 0
        end = STRUCTURED_END.search(response, start)
        parsed = decode_structured(response[start:end.start() if end else None], target)
        if parsed is not None or target["format"] != "json" or os.environ.get("RAWBENCH_STRICT_STRUCTURED") == "1":
            return parsed
        markers = list(JSON_ANSWER_MARKER.finditer(response))
        start = markers[-1].end() if markers else 0
        start = JSON_ANSWER_PREFIX.match(response, start).end()
        if response[start:start + 1] in ("{", "["):
            return decode_structured(response[start:], target, prefix=True)
        return None
    lines = ANSWER.findall(response)
    if not lines:
        return None
    value = lines[-1]
    if target["type"] == "text_exact" and target["normalize"] == "none":
        value = value[1:] if value.startswith(" ") else value
    else:
        value = value.strip()
    return decode_target(value, target, metric or {}, candidates)


def parse_prediction(row, target, metric, candidates=()):
    if row.get("rejected"):
        return None if row.get("excluded") else row.get("imputed_answer")
    if target.get("format") == "file":
        value = row.get("file_answer")
        return decode_structured(value, target) if isinstance(value, str) else None
    return parse_answer(row["prediction"], target, metric, candidates)


def model_command(alias, *, track="direct", images=False):
    client = MODELS[alias]
    workbench = track == "workbench"
    if client == "claude":
        command = [client, "-p", "--setting-sources", "local", "--strict-mcp-config",
                   "--disable-slash-commands", "--exclude-dynamic-system-prompt-sections",
                   "--system-prompt", "You are taking a test.", "--model", alias]
        if workbench:
            allowed = "Bash,Read,Write,Edit,Glob,Grep"
            command.extend(["--restricted", "--tools", allowed, "--allowedTools", allowed,
                            "--permission-mode", "dontAsk", "--permission-prompts", "none",
                            "--no-chrome", "--no-session-persistence"])
        else:
            command.extend(["--tools", ""])
        if images:
            command.extend(["--input-format", "stream-json"])
        if workbench or images:
            command.extend(["--output-format", "stream-json", "--verbose"])
        else:
            command.extend(["--output-format", "json"])
        return command
    if client == "codex":
        command = [client, "exec", "-m", alias, "-c", 'model_reasoning_effort="medium"',
                   "-c", 'web_search="disabled"', "-c", "features.apps=false",
                   "-c", "features.plugins=false", "--ignore-user-config",
                   "--ephemeral", "--skip-git-repo-check"]
        if workbench:
            command.extend(["-c", "sandbox_workspace_write.network_access=false",
                            "-c", 'approval_policy="never"'])
        return [*command, "--sandbox", "workspace-write" if workbench else "read-only", "--json", "-"]
    # The event stream is the only agy output that reports tool calls; its summary JSON does not.
    if images:
        # agy print mode takes text only; its ACP server accepts image blocks (agy 1.5.30, 14 December 2026).
        require(not workbench, "images through agy are supported on the direct track only")
        return [sys.executable, "-I", str(Path(__file__).resolve().with_name("agy_acp.py")),
                "--model", f"{alias}-medium"]
    command = [client, "-p", "<prompt>", "--model", f"{alias}-medium", "--output-format", "stream-json"]
    return command + (["--sandbox"] if workbench else [])


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def inherited_context(folder):
    """Instruction files and repositories a client would load from this folder or one above it."""
    folder = Path(folder).resolve()
    return [str(parent / name) for parent in (folder, *folder.parents) for name in CONTEXT_FILES
            if (parent / name).exists()]


def prepare_codex_home():
    CODEX_LOGIN_HOME.mkdir(parents=True, exist_ok=True)
    link = CODEX_LOGIN_HOME / "auth.json"
    try:
        link.symlink_to(CODEX_AUTH_SOURCE)
    except FileExistsError:
        require(link.is_symlink() and Path(os.readlink(link)) == CODEX_AUTH_SOURCE,
                f"{link} must be a symlink to {CODEX_AUTH_SOURCE}")


@contextmanager
def client_directory():
    empty = RUNNER_HOME / "empty"
    empty.mkdir(parents=True, exist_ok=True)
    inherited = inherited_context(empty)
    require(not inherited, f"working directory would load outside instructions: {', '.join(inherited)}")
    with tempfile.TemporaryDirectory(dir=empty, prefix="call-") as folder:
        yield Path(folder)


# Claude Code asks a Haiku model for a session title unless non-essential traffic is off. That call adds a second
# model to modelUsage, which the served-model check would read as another model answering.
CLAUDE_ENVIRONMENT = {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
# Without this the client saves a transcript of every call in a new folder under ~/.claude/projects (49,514
# folders by 16 December 2026). It is added when the call starts and recorded beside the environment, outside
# the command and so outside the run signature, so that runs started before it resume.
CLAUDE_UNSIGNED_ARGUMENTS = ["--no-session-persistence"]


def run_client(command, prompt, cancel, timeout, *, codex=False, claude=False, cwd=None):
    if cwd is None:
        with client_directory() as folder:
            return run_client(command, prompt, cancel, timeout, codex=codex, claude=claude, cwd=folder)
    env = None
    if codex:
        prepare_codex_home()
        env = {**os.environ, "CODEX_HOME": str(CODEX_LOGIN_HOME)}
    elif claude:
        env = {**os.environ, **CLAUDE_ENVIRONMENT}
        if "-p" in command:  # the option exists in print mode only; --version takes none
            command = [*command, *(option for option in CLAUDE_UNSIGNED_ARGUMENTS if option not in command)]
    with subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
                          errors="replace", start_new_session=True) as process:
        remaining = timeout
        deadline = time.monotonic() + timeout
        while remaining > 0 and not cancel.is_set():
            try:
                stdout, stderr = process.communicate(input=prompt, timeout=min(0.5, remaining))
                return process.returncode, stdout, stderr
            except subprocess.TimeoutExpired:
                prompt = None
                remaining = deadline - time.monotonic()
        process.kill()
        process.communicate()
        raise OSError("call interrupted" if cancel.is_set() else f"client timed out after {timeout:g} seconds")


PAUSE_REASONS = (
    ("quota", r"\bquota\b|(?:usage|session|daily|monthly|weekly)[ _-]limit|out of credits|"
              r"insufficient (?:credits|balance|quota)|hit your limit|resets? (?:at|in)"),
    ("rate limit", r"rate[ _-]?limit|resource[_ ]exhausted|too many requests|\b429\b|overloaded|\b529\b"),
    ("login", r"unauthenticated|unauthorized|\b401\b|log[ -]?in|sign[ -]?in|not logged in|authentication|auth[_ -]required|invalid api key|access token (?:expired|invalid)"),
)


def pause_reason(message):
    for reason, pattern in PAUSE_REASONS:
        if re.search(pattern, message, re.I):
            return reason
    return None


def usage_counts(usage):
    if not isinstance(usage, dict):
        return {}
    return {key: value for key, value in usage.items() if type(value) is int and value >= 0}


def client_events(stdout, *, strict=False):
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            if strict and line.strip():
                yield {"type": "error", "message": "invalid Codex JSON event"}
            continue
        if isinstance(event, dict):
            yield event


def tool_identity(event, *fields):
    for field in fields:
        value = event.get(field)
        if isinstance(value, (int, str)):
            return field, value
    return None


def forbidden_tool(name):
    return re.search(r"web|browser|mcp|google[_-]?search|url[_-]?context|(?:open|fetch)[_-]?url",
                     name, re.I) is not None


def served_model_matches(alias, name):
    """A served model counts as the requested one only when it is that alias, optionally with a date or a
    bracketed variant such as [1m]; claude-opus-5-5 does not match a request for claude-opus-5."""
    return re.fullmatch(re.escape(alias) + r"(?:-\d{8})?(?:\[[^\]]*\])?", name) is not None


def decode_client(client, code, stdout, stderr, *, track="direct", file_answer=False,
                  alias=None, client_metadata=None):
    """Return the answer, usage, tool flag, failure, pause reason, and tool count."""
    response = None
    usage, tool_use, error = {}, False, ""
    steps = {}

    def tool(name, identity):
        key = identity if identity is not None else ("unique event", len(steps))
        steps[key] = steps.get(key, False) or forbidden_tool(name)

    if client == "codex":
        messages, errors, reconnects, completed = [], [], [], False
        for event in client_events(stdout, strict=True):
            kind = event.get("type")
            if kind in ("item.started", "item.updated", "item.completed"):
                item = event["item"]
                item_type = item.get("type")
                if item_type not in ("agent_message", "reasoning", "error"):
                    tool(str(item_type), tool_identity(item, "id"))
                if kind == "item.completed" and item_type == "agent_message":
                    messages.append(item["text"])
            elif kind == "turn.completed":
                usage = usage_counts(event.get("usage"))
                completed = True
            elif kind == "error" and str(event.get("message", "")).startswith("Reconnecting..."):
                # codex-cli 0.177 reports each transport retry (such as a 429) as an error event and then
                # continues the same turn; the retry is a failure only when the turn does not complete.
                reconnects.append(str(event["message"]))
            elif kind in ("error", "turn.failed"):
                errors.append(str(event.get("message", event.get("error", ""))))
        response = messages[-1] if messages else None
        error = "\n".join(errors if completed else errors + reconnects)
    elif client == "agy":
        data = {}
        for event in client_events(stdout):
            step = event.get("step_update")
            if isinstance(step, dict) and step.get("step_type") == "tool":
                name = " ".join(str(step[key]) for key in ("tool_name", "tool", "tool_type", "mcp_server")
                                if key in step)
                tool(name or "tool", tool_identity(step, "step_id", "id", "tool_call_id") or
                     tool_identity(event, "step_id"))
            if isinstance(event.get("result"), dict):
                data = event["result"]
        usage = usage_counts(data.get("usage"))
        response = data.get("response")
        turns = data.get("num_turns", 0)
        tool_use = track == "direct" and type(turns) is int and turns > 1
        if data.get("error"):
            error = str(data["error"])
            response = None
    else:
        data = {}
        for event in client_events(stdout):
            if event.get("type") == "assistant":
                for block in event["message"]["content"]:
                    if block.get("type") in ("tool_use", "server_tool_use", "mcp_tool_use"):
                        tool(f'{block["type"]} {block.get("name", "")}', tool_identity(block, "id"))
            elif event.get("type") == "result" or "result" in event:
                data = event
        reported_usage = data.get("usage")
        usage = usage_counts(reported_usage)
        if isinstance(reported_usage, dict) and isinstance(reported_usage.get("cache_creation"), dict):
            usage["cache_creation"] = usage_counts(reported_usage["cache_creation"])
        response = data.get("result")
        if data.get("is_error"):
            error = str(response or data.get("error") or data.get("errors") or "Claude reported an error")
            response = None
        # The client answers an unknown or retired model name with another model; the usage table names it.
        served = data.get("modelUsage")
        served_models = sorted(served) if isinstance(served, dict) else []
        if client_metadata is not None:
            client_metadata["served_models"] = served_models
        if alias and any(not served_model_matches(alias, name) for name in served_models):
            message = f"Claude served {', '.join(served_models)} instead of {alias}"
            return None, usage, tool_use or (bool(steps) if track == "direct" else any(steps.values())), message, None, len(steps)
        # The safety classifier stopped the requested model and no other model answered: the model declined the
        # unit. It is stored with an empty answer and scored like a rejected unit, not repeated as a failure.
        stops = data.get("safety_stops")
        if (data.get("stop_reason") == "refusal" and type(stops) is int and stops > 0 and served_models
                and client_metadata is not None):
            found = re.search(r"Details: `\[([A-Za-z_-]+)\]`", str(data.get("result") or ""))
            client_metadata["declined"] = {"stop_reason": "refusal", "safety_stops": stops,
                                           "category": found.group(1) if found else None}
            return "", usage, tool_use or (bool(steps) if track == "direct" else any(steps.values())), None, None, len(steps)
    tool_use |= (bool(steps) if track == "direct" else any(steps.values()))
    if code or error or not isinstance(response, str):
        if not code and not error and (tool_use or file_answer):
            return "", usage, tool_use, None, None, len(steps)
        reason = pause_reason("\n".join((error, stderr, stdout if not isinstance(response, str) else "")))
        message = (f"{client} reported {reason}" if reason else
                   f"{client} exited with status {code}" if code else
                   f"{client} reported a failed turn" if error else
                   f"{client} returned no readable response")
        # A tool event is still reported when the turn failed, including when it paused.
        return None, usage, tool_use, message, reason, len(steps)
    return response, usage, tool_use, None, None, len(steps)


def client_version(alias, cancel):
    client = MODELS[alias]
    code, stdout, stderr = run_client([client, "--version"], None, cancel, 30, codex=client == "codex",
                                      claude=client == "claude")
    if code or not (stdout.strip() or stderr.strip()):
        reason = pause_reason(stdout + "\n" + stderr)
        raise BenchError(f"{client} --version failed" + (f" ({reason})" if reason else ""))
    return (stdout.strip() or stderr.strip()).splitlines()[0]


def stage_attachments(conversion, row, destination):
    files = []
    for index, attachment in enumerate(row.get("attachments", ()), 1):
        source = attachment_path(conversion, attachment["path"])
        path = destination / sandbox_filename(index, attachment)
        shutil.copyfile(source, path)
        require(path.stat().st_size == attachment["bytes"] and sha_file(path) == attachment["sha256"],
                f"attachment changed after build: {source}")
        files.append(path)
    return files


def claude_image_prompt(prompt, attachments, paths):
    blocks = [{"type": "text", "text": prompt}]
    for attachment, path in zip(attachments, paths, strict=True):
        blocks.append({"type": "image",
                       "source": {"type": "base64", "media_type": attachment["media_type"],
                                  "data": base64.b64encode(path.read_bytes()).decode("ascii")}})
    return jsonl_bytes([{"type": "user", "message": {"role": "user", "content": blocks}}]).decode("utf-8")


def read_answer_file(folder, target):
    extension = target.get("extension")
    if extension:
        path = folder / f"answer.{extension}"
    else:
        paths = [path for path in folder.iterdir() if re.fullmatch(r"answer\.[A-Za-z0-9][A-Za-z0-9_-]{0,31}",
                                                                  path.name)]
        require(len(paths) == 1, "expected exactly one file named answer.<extension>")
        path, = paths
    limit = target.get("max_bytes", ANSWER_FILE_LIMIT)
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), f"{path.name} must be a regular file")
            data = stream.read(limit + 1)
        require(len(data) <= limit, f"{path.name} exceeds target.max_bytes ({limit})")
        return data.decode("utf-8")
    except (OSError, UnicodeError) as error:
        raise BenchError(f"cannot read UTF-8 answer file {path}: {error}") from error


def run_request(alias, command, row, cancel, conversion, track, target):
    client = MODELS[alias]
    workbench = track == "workbench"
    file_answer = target.get("format") == "file"
    prompt = row["prompt"]
    answer_fields = {}
    with client_directory() as working:
        if workbench:
            stage_attachments(conversion, row, working)
        elif row.get("attachments"):
            # Images are outside the direct call's working directory.
            with tempfile.TemporaryDirectory(dir=working.parent, prefix="images-") as staging:
                paths = stage_attachments(conversion, row, Path(staging))
                if client == "codex":
                    image_args = itertools.chain.from_iterable(("--image", str(path)) for path in paths)
                    command = [*command[:-1], *image_args]
                elif client == "claude":
                    prompt = claude_image_prompt(prompt, row["attachments"], paths)
                elif client == "agy":
                    command = [*command, *itertools.chain.from_iterable(("--image", str(path)) for path in paths)]
                result = run_client(command, prompt, cancel, 300, codex=client == "codex", claude=client == "claude",
                                    cwd=working)
            return decode_client(client, *result, alias=alias, client_metadata=answer_fields), answer_fields
        elif client == "claude" and "--input-format" in command:
            prompt = claude_image_prompt(prompt, (), ())
        if client == "agy" and command[1] == "-p":
            command = [*command[:2], prompt, *command[3:]]
            prompt = None
        result = run_client(command, prompt, cancel, 900 if workbench else int(os.environ.get("RAWBENCH_DIRECT_TIMEOUT", "300")),
                            codex=client == "codex", claude=client == "claude", cwd=working)
        outcome = decode_client(client, *result, track=track, file_answer=file_answer, alias=alias,
                                client_metadata=answer_fields)
        if file_answer and outcome[3] is None and not outcome[2]:
            try:
                answer_fields["file_answer"] = read_answer_file(working, target)
            except BenchError as error:
                answer_fields.update(file_answer=None, file_answer_error=str(error))
        return outcome, answer_fields


def invoke(alias, command, row, cancel, *, conversion=None, track="direct", target=None):
    client = MODELS[alias]
    started = time.monotonic()
    answer_fields = {}
    try:
        outcome, answer_fields = run_request(alias, command, row, cancel, conversion, track, target or {})
        response, usage, tool_use, error, pause, tool_steps = outcome
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        if isinstance(exc, FileNotFoundError):
            error = f"{client} executable not found"
        elif isinstance(exc, BenchError) or (isinstance(exc, OSError) and exc.errno is None):
            error = str(exc)
        else:
            error = f"{client} call failed ({type(exc).__name__})"
        response, usage, tool_use, pause, tool_steps = None, {}, False, None, 0
    return {"prediction": response, "usage": usage, "served_models": [], "tool_use": tool_use,
            "tool_steps": tool_steps, "error": error,
            "pause": pause, "seconds": round(time.monotonic() - started, 6), "completed_utc": utcnow(),
            "prompt_sha256": sha_bytes(row["prompt"].encode()), "model": alias,
            **answer_fields,
            **{field: row[field] for field in ("task_id", "version", "view", "item_id")}}


def open_checkpoint(path, signature, config):
    database = sqlite3.connect(path)
    try:
        with database:
            database.execute("CREATE TABLE IF NOT EXISTS run (slot INTEGER PRIMARY KEY, signature TEXT, metadata TEXT)")
            database.execute("""CREATE TABLE IF NOT EXISTS attempt (
                number INTEGER PRIMARY KEY, idx INTEGER NOT NULL, row_json TEXT NOT NULL)""")
            database.execute("CREATE TABLE IF NOT EXISTS result (idx INTEGER PRIMARY KEY, row_json TEXT NOT NULL)")
            initial = {**config, "fingerprint": signature, "started_utc": utcnow()}
            database.execute("INSERT OR IGNORE INTO run VALUES (1, ?, ?)", (signature, json_text(initial)))
            actual, metadata = database.execute("SELECT signature, metadata FROM run WHERE slot = 1").fetchone()
            require(actual == signature, "checkpoint belongs to a different prompt bundle or client command")
        return database, json.loads(metadata)
    except BaseException:
        database.close()
        raise


def snapshot_run(database, folder, metadata, state, views, limit, reason):
    rows = [json.loads(value) for value, in database.execute("SELECT row_json FROM result ORDER BY idx")]
    attempts = [json.loads(value) for value, in database.execute("SELECT row_json FROM attempt ORDER BY number")]
    predictions = jsonl_bytes(rows)
    tokens = Counter()
    for row in attempts:
        tokens.update(usage_counts(row["usage"]))
    stats = {
        **metadata, "state": state, "reason": reason, "last_views": views, "last_limit": limit,
        "ended_utc": None if state == "running" else utcnow(),
        "counts": {
            "answered": len(rows),
            "unparseable": sum(row["unparseable"] and not row.get("declined") for row in rows),
            "declined": sum(bool(row.get("declined")) for row in rows),
            "tool_flagged": sum(row["tool_use"] for row in attempts),
            "failed": sum(row["error"] is not None for row in attempts),
            "tool_steps": sum(row.get("tool_steps", 0) for row in attempts),
        },
        "call_tool_steps": [{key: row[key] for key in ("item_id", "view")} | {"tool_steps": row.get("tool_steps", 0)}
                            for row in attempts],
        "attempts": len(attempts), "usage": dict(tokens),
        "seconds_per_call": (statistics.fmean(row["seconds"] for row in attempts) if attempts else None),
        "predictions_sha256": sha_bytes(predictions),
    }
    atomic_write(folder / "predictions.jsonl", predictions)
    atomic_write(folder / "run.json", json_bytes(stats))
    return stats


def dispatch(database, pending, caller, parse, workers, cancel):
    paused, errors = None, []
    active = {}
    pending = iter(pending)
    latest, = database.execute("SELECT COALESCE(MAX(number), 0) FROM attempt").fetchone()
    attempt_numbers = itertools.count(latest + 1)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        while True:
            while not paused and len(active) < workers:
                item = next(pending, None)
                if item is None:
                    break
                index, row = item
                active[pool.submit(caller, row)] = (next(attempt_numbers), index)
            if not active:
                break
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            paused = save_attempts(database, active, completed, parse, errors, paused)
    except KeyboardInterrupt:
        cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)
        save_attempts(database, active, [job for job in active if not job.cancelled()], parse, errors, paused)
        paused = "interrupted"
    finally:
        pool.shutdown(wait=True)
    return paused, errors


def save_attempts(database, active, completed, parse, errors, paused):
    for job in sorted(completed, key=active.get):
        attempt, index = active[job]
        row = job.result()
        row["unparseable"] = row["prediction"] is not None and not row.get("declined") and parse(row) is None
        payload = json_text(row)
        with database:
            database.execute("INSERT OR IGNORE INTO attempt VALUES (?, ?, ?)", (attempt, index, payload))
            if row["error"] is None:
                database.execute("INSERT OR IGNORE INTO result VALUES (?, ?)", (index, payload))
        del active[job]
        if row["error"]:
            errors.append(f'{row["item_id"]}/{row["view"]}: {row["error"]}')
        paused = paused or row["pause"]
    return paused


def run_model(folder, alias, views, workers, limit):
    card, prompts, grading, checks = verified_conversion(folder)
    target, metric = card["target"], card["metric"]
    track = card.get("track", "direct")
    client = MODELS[alias]
    selected = [(index, row) for index, row in enumerate(prompts) if row["view"] in views][:limit]
    images = track == "direct" and any(row.get("attachments") for _, row in (
        selected if client == "agy" else enumerate(prompts)))
    command = model_command(alias, track=track, images=images)

    def parse(row):
        candidates = grading["units"][row["item_id"]].get("candidates", ())
        return parse_prediction(row, target, metric, candidates)

    directory = folder / "runs" / alias
    directory.mkdir(parents=True, exist_ok=True)
    inherited = inherited_context(RUNNER_HOME / "empty")
    require(not inherited, f"working directory would load outside instructions: {', '.join(inherited)}")
    config = {"alias": alias, "client": client, "command": command, "track": track,
              "prompt_transport": "acp" if images and client == "agy" else "argument" if client == "agy" else
              "stream-json" if images and client == "claude" else "stdin",
              "environment": {"CODEX_HOME": str(CODEX_LOGIN_HOME)} if client == "codex" else {},
              "working_directory": str(RUNNER_HOME / "empty"),
              "prompts_sha256": checks["prompts_sha256"], "grading_sha256": checks["grading_sha256"]}
    if track == "workbench":
        config["network"] = {"codex": "blocked", "claude": "not blocked", "agy": "not verified"}[client]
    cancel = threading.Event()
    request_options = {"conversion": folder, "track": track, "target": target} if images or track == "workbench" else {}
    caller = partial(invoke, alias, command, cancel=cancel, **request_options)
    with (directory / "run.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BenchError(f"run already active: {directory}") from error
        config["client_version"] = client_version(alias, cancel)
        signature = sha_bytes(json_text(config).encode())
        if client == "claude":  # recorded, but outside the signature, so that runs started before it resume
            config["client_environment"] = dict(CLAUDE_ENVIRONMENT)
            config["client_unsigned_arguments"] = list(CLAUDE_UNSIGNED_ARGUMENTS)
        checkpoint = directory / "predictions.jsonl.checkpoint.sqlite3"
        require(checkpoint.is_file() or not (directory / "predictions.jsonl").exists(),
                f"cannot resume existing predictions without {checkpoint}")
        database, metadata = open_checkpoint(checkpoint, signature, config)
        if "client_environment" in config:  # also recorded on a resume of a run begun before it was kept
            metadata["client_environment"] = config["client_environment"]
            metadata["client_unsigned_arguments"] = config["client_unsigned_arguments"]
        try:
            done = {index for index, in database.execute("SELECT idx FROM result")}
            pending = [(index, row) for index, row in selected if index not in done]
            snapshot_run(database, directory, metadata, "running", views, limit, None)
            paused, errors = dispatch(database, pending, caller, parse, workers, cancel)
            state = "paused" if paused else "failed" if errors else "completed"
            reason = paused or (errors[0] if errors else None)
            result = snapshot_run(database, directory, metadata, state, views, limit, reason)
        finally:
            database.close()
    print(f'{alias} {state}: {result["counts"]["answered"]} predictions'
          + (f" ({reason})" if reason else ""))
    for error in errors:
        print(error, file=sys.stderr)
    return 75 if paused else 1 if errors else 0


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 1
    for _, tied in itertools.groupby(order, key=values.__getitem__):
        indices = list(tied)
        rank = start + (len(indices) - 1) / 2
        for index in indices:
            result[index] = rank
        start += len(indices)
    return result


def label_metric(metric, truth, predicted, labels):
    count = len(truth)
    matches = Counter(actual for actual, guess in zip(truth, predicted)
                      if guess is not None and actual == guess)
    gold, guesses = Counter(truth), Counter(predicted)
    return classification_score(metric, count, matches, gold, guesses, labels)


def classification_score(metric, count, matches, gold, guesses, labels):
    correct = sum(matches.values())
    if metric == "accuracy":
        return correct / count
    if metric == "balanced_accuracy":
        if not all(gold[label] for label in labels):
            return None
        return statistics.fmean(matches[label] / gold[label] for label in labels)
    if metric == "macro_f1":
        return statistics.fmean(2 * matches[label] / (gold[label] + guesses[label])
                                if gold[label] + guesses[label] else 0 for label in labels)
    if metric == "f1":
        positive, = labels
        denominator = gold[positive] + guesses[positive]
        return 2 * matches[positive] / denominator if denominator else 0.0
    numerator = correct * count - sum(n * guesses[label] for label, n in gold.items())
    if metric == "cohen_kappa":
        denominator = count * (count - correct) + numerator
        return numerator / denominator if denominator else None
    a = count ** 2 - sum(n ** 2 for n in gold.values())
    b = count ** 2 - sum(n ** 2 for n in guesses.values())
    return numerator / math.sqrt(a * b) if a and b else 0.0


def tpr_at_fpr(truth, predicted, fpr):
    positive = sum(truth)
    negative = len(truth) - positive
    if not positive or not negative:
        return None
    ranked = sorted(zip(predicted, truth), reverse=True)
    tp = fp = 0
    for _, tie in itertools.groupby(ranked, key=lambda pair: pair[0]):
        counts = Counter(actual for _, actual in tie)
        next_fp = fp + counts[0]
        if next_fp / negative > fpr:
            fraction = (fpr - fp / negative) / (counts[0] / negative)
            return (tp + fraction * counts[1]) / positive
        fp = next_fp
        tp += counts[1]
    return tp / positive


def sequence_counts(truth, predicted):
    matches, gold, guesses = Counter(), Counter(), Counter()
    gold.update(truth)
    if predicted is None:
        guesses[None] = len(truth)
    else:
        guesses.update(predicted)
        matches.update(actual for actual, guess in zip(truth, predicted) if actual == guess)
    return len(truth), matches, gold, guesses


def position_score(metric, counts):
    total = 0
    matches, gold, guesses = Counter(), Counter(), Counter()
    for size, unit_matches, unit_gold, unit_guesses in counts:
        total += size
        matches.update(unit_matches)
        gold.update(unit_gold)
        guesses.update(unit_guesses)
    if not total:
        return None
    return classification_score("accuracy" if metric == "position_accuracy" else "mcc",
                                total, matches, gold, guesses, ())


def ndcg(actual, guess, k):
    relevance = actual if isinstance(actual, dict) else {
        item: len(actual) - rank for rank, item in enumerate(actual)}
    ideal = sorted(relevance.values(), reverse=True)[:k]
    if not ideal or not ideal[0]:
        return 0.0
    maximum = ideal[0]

    def dcg(grades):
        # Both DCGs use the same scale to keep 2**grade from overflowing.
        return math.fsum(2 ** (grade - maximum) * -math.expm1(-grade * math.log(2)) / math.log2(rank + 2)
                         for rank, grade in enumerate(grades))

    denominator = dcg(ideal)
    return dcg(relevance.get(item, 0) for item in (guess or ())[:k]) / denominator if denominator else None


def quantile_score(metric_id, levels, actual, guess):
    if metric_id == "crps_quantile":
        return statistics.fmean(2 * (level if actual >= value else 1 - level) * abs(actual - value)
                                for level, value in zip(levels, guess))
    middle = len(guess) // 2
    terms = [0.5 * abs(actual - guess[middle])]
    for index in range(middle):
        low, high = guess[index], guess[-index - 1]
        terms.append(levels[index] * (high - low) + max(low - actual, actual - high, 0))
    return statistics.fmean(terms)


def row_metric(metric, actual, guess, scale):
    metric_id = metric["id"]
    if metric_id == "pair_f1":
        if guess is None:
            return 0.0
        count = len(actual) + len(guess)
        return 2 * len(actual & guess) / count if count else 1.0
    if metric_id == "top_k_accuracy":
        relevant = (actual,) if isinstance(actual, str) else actual
        ranked = (guess,) if isinstance(guess, str) else guess or ()
        return float(any(item in relevant for item in ranked[:metric["k"]]))
    if metric_id == "ndcg_at_k":
        return ndcg(actual, guess, metric["k"])
    if metric_id == "mase":
        error = (abs(actual - guess) if isinstance(actual, (int, float))
                 else metric_value("mae", actual, guess))
        return error / scale if error is not None else None
    if metric_id in QUANTILE_METRICS:
        return quantile_score(metric_id, metric["quantiles"], actual, guess)
    return metric_value(metric_id.removeprefix("list_"), actual, guess)


def defined_mean(values):
    defined = [value for value in values if value is not None and math.isfinite(value)]
    if not defined:
        return None
    try:
        return statistics.fmean(defined)
    except OverflowError:
        scale = max(map(abs, defined))
        return scale * statistics.fmean(value / scale for value in defined)


def poisson_deviance_explained(truth, predicted):
    if isinstance(truth[0], (list, tuple)):
        truth, predicted = (list(itertools.chain.from_iterable(values)) for values in (truth, predicted))
    maximum = max(truth)
    if not maximum or min(truth) < 0 or len(set(truth)) < 2 or min(predicted) < 0:
        return None
    if any(rate == 0 and actual for actual, rate in zip(truth, predicted)):
        return None
    mean = maximum * statistics.fmean(actual / maximum for actual in truth)
    if not mean:
        return None

    def half_deviance(actual, rate):
        if not actual:
            return rate
        difference = actual - rate
        log_ratio = (math.log1p(difference / rate) if abs(difference) <= 0.5 * rate
                     else math.log(actual) - math.log(rate))
        return max(0.0, actual * log_ratio - difference)

    try:
        null = math.fsum(half_deviance(actual, mean) / len(truth) for actual in truth)
        model = math.fsum(half_deviance(actual, rate) / len(truth) for actual, rate in zip(truth, predicted))
    except OverflowError:
        return None
    value = 1 - model / null if null else None
    return value if value is not None and math.isfinite(value) else None


ROW_METRICS = RANK_METRICS | LIST_METRICS | QUANTILE_METRICS | {"pair_f1", "mase"}


def metric_value(metric, truth, predicted, labels=(), *, scales=None):
    if not truth:
        return None
    spec = {"id": metric} if isinstance(metric, str) else metric
    metric = spec["id"]
    if metric in ROW_METRICS:
        return defined_mean(row_metric(spec, actual, guess, scale) for actual, guess, scale in
                            zip(truth, predicted, scales if scales is not None else itertools.repeat(None)))
    if metric in POSITION_METRICS:
        return position_score(metric, (sequence_counts(actual, guess) for actual, guess in zip(truth, predicted)))
    if metric == "poisson_deviance_explained":
        return poisson_deviance_explained(truth, predicted)
    if metric == "tpr_at_fpr":
        return tpr_at_fpr(truth, predicted, spec["fpr"])
    if metric == "f1":
        return label_metric(metric, truth, predicted, (spec["positive"],))
    if metric == "cohen_kappa":
        return label_metric(metric, truth, predicted, ())
    if metric in LABEL_METRICS:
        return label_metric(metric, truth, predicted, labels or tuple(set(truth)))
    if metric == "auroc":
        positive = sum(truth)
        negative = len(truth) - positive
        if not positive or not negative:
            return None
        rank_sum = math.fsum(rank for rank, actual in zip(ranks(predicted), truth) if actual)
        return (rank_sum - positive * (positive + 1) / 2) / (positive * negative)
    if metric in ("pearson", "spearman"):
        if len(truth) < 2 or len(set(truth)) < 2 or len(set(predicted)) < 2:
            return None
        if metric == "spearman":
            truth, predicted = ranks(truth), ranks(predicted)
        try:
            result = statistics.correlation(truth, predicted)
        except (statistics.StatisticsError, ArithmeticError):
            return None
        return result if math.isfinite(result) else None

    errors = [actual - guess for actual, guess in zip(truth, predicted)]
    if metric == "mae":
        # Divide first so the intermediate sum stays within the output range.
        result = math.fsum(abs(error) / len(errors) for error in errors)
    else:
        scale = max(abs(error) for error in errors)
        if not math.isfinite(scale):
            return None
        error_sq = statistics.fmean((error / scale) ** 2 for error in errors) if scale else 0
        if metric == "rmse":
            result = scale * math.sqrt(error_sq)
        elif metric == "r2":
            truth_scale = max(abs(actual) for actual in truth)
            if not truth_scale or len(set(truth)) < 2:
                return None
            variance = statistics.pvariance([actual / truth_scale for actual in truth])
            if not variance:
                return None
            try:
                result = 1 - (scale / truth_scale) ** 2 * error_sq / variance
            except OverflowError:
                return None
        else:
            raise BenchError(f"unsupported metric {metric}")
    return result if math.isfinite(result) else None


def percentile(ordered, fraction):
    position = (len(ordered) - 1) * fraction
    index = int(position)
    remainder = position - index
    if not remainder:
        return ordered[index]
    return ordered[index] * (1 - remainder) + ordered[index + 1] * remainder


def estimate(metric, truth, predicted, labels, second=None, *, groups=None, scales=None,
             replicates=BOOTSTRAP_REPLICATES):
    spec = {"id": metric} if isinstance(metric, str) else metric
    metric_id = spec["id"]

    def evaluator(guesses, reference_labels):
        if metric_id in ROW_METRICS:
            values = [row_metric(spec, actual, guess, scale) for actual, guess, scale in
                      zip(truth, guesses, scales if scales is not None else itertools.repeat(None))]
            return lambda indices: defined_mean(values[index] for index in indices)
        if metric_id in POSITION_METRICS:
            counts = [sequence_counts(actual, guess) for actual, guess in zip(truth, guesses)]
            return lambda indices: position_score(metric_id, (counts[index] for index in indices))
        return lambda indices: metric_value(spec, [truth[index] for index in indices],
                                            [guesses[index] for index in indices], reference_labels)

    def difference(first, baseline):
        if first is None or baseline is None:
            return None
        result = first - baseline
        return result if math.isfinite(result) else None

    population = range(len(truth))
    labels_by_sample = labels
    if metric_id == "balanced_accuracy" and groups is None:
        present = set(truth)
        labels_by_sample = tuple(label for label in labels if label in present)
    primary = evaluator(predicted, labels_by_sample)
    secondary = evaluator(second, labels_by_sample) if second is not None else None

    def score(indices):
        first = primary(indices)
        if first is None or second is None:
            return first
        return difference(first, secondary(indices))

    summary = {"units": len(truth)}
    if groups is not None:
        members = defaultdict(list)
        for index, group in enumerate(groups):
            members[group].append(index)
        values = []
        for indices in members.values():
            if metric_id == "balanced_accuracy":
                actual = [truth[index] for index in indices]
                # Score the classes represented in each group.
                first = metric_value(spec, actual, [predicted[index] for index in indices])
                value = first if second is None else difference(
                    first, metric_value(spec, actual, [second[index] for index in indices]))
            else:
                value = score(indices)
            values.append(value)
        summary.update(groups=len(values), groups_defined=sum(value is not None for value in values))
        population = range(len(values))

        def score(indices):
            return defined_mean(values[index] for index in indices)

    value = score(population)
    draws = []
    if value is not None:
        rng = random.Random(BOOTSTRAP_SEED)
        for _ in range(replicates):
            replicate = score(rng.choices(population, k=len(population)))
            if replicate is not None:
                draws.append(replicate)
    draws.sort()
    return {"value": value, **summary, "bootstrap_defined": len(draws),
            "interval": [percentile(draws, 0.025), percentile(draws, 0.975)] if draws else None}


def training_positive_rate(folder, card):
    archive_name = "source/admet_group.zip"
    members = {
        "w9-tdc-ames": "admet_group/ames/train_val.csv",
        "w9-tdc-herg": "admet_group/herg/train_val.csv",
    }
    member = members.get(card["id"])
    source = next((item for item in card["source"]["files"] if item["path"] == archive_name), None)
    require(member and source, f"{folder}: no declared official training source for the AUROC floor")
    path = folder / archive_name
    locator = f"{path}!{member}"
    check_sources(folder, {"files": [source]})
    try:
        with zipfile.ZipFile(path) as archive:
            require(member in archive.namelist(), f"Cannot proceed - required data file not found: {locator}")
            with archive.open(member) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                require(reader.fieldnames and reader.fieldnames.count("Y") == 1, f"{locator}: expected a Y column")
                counts = Counter()
                for row in reader:
                    value = probability(row["Y"] or "", binary=True)
                    require(value is not None, f"{locator}:{reader.line_num}: invalid binary label")
                    counts[value] += 1
    except (zipfile.BadZipFile, csv.Error) as error:
        raise BenchError(f"{locator}: {error}") from error
    total = sum(counts.values())
    require(total, f"{locator}: empty official training split")
    return counts[1] / total, f"source.files[{archive_name}]!{member} (Y: {counts[1]}/{total})"


def rejection_floor(folder, card, units):
    floor = card["bars"]["floor"] or {}
    plan = floor.get("answers", {})
    strategy = plan.get("strategy")
    if strategy in {"constant", "shuffled_key", "column"}:
        selected = ()
        if strategy == "shuffled_key":
            # The serialized key sorts unit IDs lexically, unlike make_bundle after u999.
            units = dict(sorted(units.items(), key=lambda item: int(item[0][1:])))
        elif strategy == "column":
            path = folder / "records.csv"
            require(path.is_file(), f"Cannot proceed - required data file not found: {path}")
            records = {row["id"]: row for row in read_records(path, card)}
            selected = [records[entry["source_id"]] for entry in units.values()]
        field = {"constant": "value", "shuffled_key": "seed", "column": "column"}[strategy]
        return (floor_predictions(floor, card, units, selected, stored_keys(card, units)),
                f"bars.floor.answers.{field} ({strategy}: {plan[field]})")
    if floor.get("kind") == "chance by definition" and card["metric"]["id"] == "auroc":
        rate, source = training_positive_rate(folder, card)
        return dict.fromkeys(units, rate), f"bars.floor.kind (chance by definition); {source}"
    base = card["id"].removesuffix("-k8")
    if base == "chemllmbench-iupac" and card["target"]["type"] == "text_exact":
        # The task declares its floor as a score and specifies its training
        # prediction in prose. Read only the frozen training labels.
        source = next(f for f in card["source"]["files"] if f["path"] == "llm_test.csv")
        check_sources(folder, {"files": [source]})
        with (folder / source["path"]).open(encoding="utf-8-sig", newline="") as stream:
            counts = Counter(r["iupac"] for r in csv.DictReader(stream) if r["label"] == "train")
        require(sum(counts.values()) == 500 and all(counts), "missing ChemLLMBench training examples")
        winner = min(counts, key=lambda k: (-counts[k], k))
        require(floor.get("score") == 0.0 and not any(u["target"] == winner for u in units.values()),
                "IUPAC training-mode prediction no longer matches the declared zero floor")
        return dict.fromkeys(units, winner), "llm_test.csv train IUPAC mode with lexical tie-breaking"
    if base == "genomic-benchmarks-mouse-enhancers":
        require(card["target"]["labels"].get("0") == "genomic background" and
                floor.get("kind", "").startswith("Majority class on the official training split"),
                "unknown mouse enhancer baseline")
        return dict.fromkeys(units, "0"), "training majority with ties resolved to genomic background"
    raise BenchError(f"{folder}: unsupported floor for rejected predictions: {floor}")


def read_predictions(directory, *, raw=None, include_excluded=False):
    """Read stored rows with the run's rejections applied in memory."""
    path = directory / "predictions.jsonl"
    if raw is None:
        raw = path.read_bytes()
    rows = [json.loads(line, object_pairs_hook=unique_object) for line in raw.split(b"\n") if line.strip()]
    sidecar = directory / "rejected.jsonl"
    declined = {(row["view"], row["item_id"]): {"view": row["view"], "item_id": row["item_id"],
                                                "reason": "the safety classifier stopped the requested model",
                                                "served_models": row.get("served_models", []),
                                                "evidence": row["declined"]}
                for row in rows if row.get("declined")}
    if not sidecar.is_file() and not declined:
        return rows

    rejections = {}
    for line in (sidecar.read_bytes() if sidecar.is_file() else b"").split(b"\n"):
        if not line.strip():
            continue
        entry = json.loads(line, object_pairs_hook=unique_object)
        require(isinstance(entry, dict) and all(key in entry for key in
                ("view", "item_id", "reason", "served_models", "evidence")), f"{sidecar}: invalid rejection")
        key = (entry["view"], entry["item_id"])
        require(key not in rejections, f"{sidecar}: repeated rejection {key}")
        rejections[key] = entry
    unknown = rejections.keys() - {(row["view"], row["item_id"]) for row in rows}
    require(not unknown, f"{sidecar}: rejections without predictions: {sorted(unknown)}")
    for key, entry in declined.items():
        rejections.setdefault(key, entry)

    exclude = os.environ.get("RAWBENCH_REJECTED") == "exclude"
    if rejections and not exclude:
        conversion = directory.parent.parent
        card = load_json(conversion / "card.json")
        units = load_json(conversion / "grading.json")["units"]
        answers, source = rejection_floor(conversion, card, units)
        for _, unit in rejections:
            require(unit in answers and answers[unit] is not None,
                    f"{sidecar}: no valid floor answer for {unit} from {source}")

    result = []
    for row in rows:
        entry = rejections.get((row["view"], row["item_id"]))
        if entry is None:
            result.append(row)
        elif not exclude or include_excluded:
            rejected = {**row, "prediction": "", "file_answer": None, "unparseable": False,
                        "rejected": True, "excluded": exclude}
            if not exclude:
                rejected.update(imputed_answer=answers[row["item_id"]], imputed_source=source)
            result.append(rejected)
    return result


def read_run(directory, prompts, grading):
    metadata_path = directory / "run.json"
    metadata = load_json(metadata_path)
    prompt_hash = sha_bytes(jsonl_bytes(prompts))
    require(metadata["prompts_sha256"] == prompt_hash and
            metadata["grading_sha256"] == sha_bytes(json_bytes(grading)),
            f"{metadata_path}: run belongs to a different build")
    raw = (directory / "predictions.jsonl").read_bytes()
    require(metadata["predictions_sha256"] == sha_bytes(raw), f"{metadata_path}: predictions SHA-256 mismatch")
    rows = {}
    expected = {(row["view"], row["item_id"]): row for row in prompts}
    for row in read_predictions(directory, raw=raw, include_excluded=True):
        key = (row["view"], row["item_id"])
        require(key in expected and key not in rows, f"{directory}: invalid or repeated prediction {key}")
        spec = expected[key]
        require(row["model"] == metadata["alias"] and row["task_id"] == spec["task_id"] and
                row["version"] == spec["version"] and row["prompt_sha256"] == sha_bytes(spec["prompt"].encode()),
                f"{directory}: prediction identity or prompt SHA-256 mismatch for {key}")
        require(isinstance(row["prediction"], str) and type(row["tool_use"]) is bool,
                f"{directory}: invalid prediction for {key}")
        rows[key] = row
    return metadata, rows


def native_estimate(value, draws, count):
    ordered = sorted(draws)
    return {"value": value, "units": count, "bootstrap_defined": len(ordered),
            "interval": [percentile(ordered, 0.025), percentile(ordered, 0.975)] if ordered else None}


def native_run_scorer(folder, metric, units, keys):
    scorer = metric["scorer"]
    replicates = scorer.get("bootstrap", 200)
    mean = scorer["aggregation"] == "mean"
    cache = {}

    def sample(items):
        rng = random.Random(BOOTSTRAP_SEED)
        return [rng.choices(items, k=len(items)) for _ in range(replicates)] if items else []

    def score(items, first, second=None):
        items = tuple(items)
        if not items:
            return native_estimate(None, [], 0)
        resamples = sample(items)

        def evaluate(answers):
            memo = (id(answers), None if mean else items)
            if memo not in cache:
                cache[memo] = native_result(folder, metric, units, keys, items, answers,
                                            None if mean else resamples)
            return cache[memo]

        first_value, first_data = evaluate(first)
        second_value, second_data = evaluate(second) if second is not None else (None, None)
        if mean:
            values = {unit: first_data[unit] if second is None else first_data[unit] - second_data[unit]
                      for unit in items}
            value = defined_mean(values.values())
            draws = [defined_mean(values[unit] for unit in draw) for draw in resamples]
        elif first_value is None or (second is not None and second_value is None):
            return native_estimate(None, [], len(items))
        elif second is not None:
            value = first_value - second_value
            draws = [a - b for a, b in zip(first_data, second_data, strict=True)
                     if a is not None and b is not None]
        else:
            value, draws = first_value, [draw for draw in first_data if draw is not None]
        require(finite_number(value) and all(map(finite_number, draws)),
                "native score difference or bootstrap is outside the finite number range")
        return native_estimate(value, draws, len(items))

    return score


def scoring_answers(card, units, group):
    """Return parsed values and the subset accepted by the configured scorer."""
    target, metric = card["target"], card["metric"]
    parsed = {unit: parse_prediction(row, target, metric, units[unit].get("candidates", ()))
              for unit, row in group.items()
              if not row.get("excluded") and (not row["tool_use"] or row.get("rejected"))}
    if "scorer" in metric:
        accepted = {unit: parsed.get(unit) for unit in units if unit not in group or unit in parsed} if group else {}
    else:
        keep_missing = includes_unparseable(target)
        accepted = {unit: answer for unit, answer in parsed.items() if keep_missing or answer is not None}
    return parsed, accepted


def score_run(card, units, metadata, rows, folder=None):
    metric = card["metric"]
    gold = stored_keys(card, units)
    native = "scorer" in metric
    if native:
        require(folder is not None, "command scoring requires the conversion folder")
        score = native_run_scorer(folder, metric, units, gold)
    else:
        def score(items, first, second=None):
            return builtin_estimate(card, units, gold, items, first, second)

    accepted, by_view = {}, {}
    total = len(gold)
    for view in VIEWS:
        group = {unit: row for (key, unit), row in rows.items() if key == view}
        parsed, data = scoring_answers(card, units, group)
        accepted[view] = data
        rejected = sum(bool(row.get("rejected")) for row in group.values())
        parseable_calls = sum(not row["tool_use"] and not row.get("rejected") for row in group.values())
        good = sum(answer is not None and not group[unit].get("rejected") for unit, answer in parsed.items())
        result = (score(data, data) if group else
                  {"value": None, "interval": None, "units": 0, "bootstrap_defined": 0})
        by_view[view] = {
            **result, "sampled": total, "answered": len(group) - rejected, "parsed": good,
            "unparseable": parseable_calls - good, "rejected": rejected,
            "tool_flagged": sum(row["tool_use"] for row in group.values()),
            "parse_coverage": good / parseable_calls if parseable_calls else None,
            "score_coverage": len(data) / total if total else 0.0,
        }
    common = accepted["record"].keys() & accepted["metadata"].keys()
    pair = [unit for unit in units if unit in common] if native else sorted(common)
    difference = (score(pair, accepted["record"], accepted["metadata"]) if pair
                  else {"value": None, "interval": None, "units": 0, "bootstrap_defined": 0})
    return {"track": card.get("track", "direct"),
            "run_fingerprint": metadata["fingerprint"], "predictions_sha256": metadata["predictions_sha256"],
            "state": metadata["state"], "tool_flagged": metadata["counts"]["tool_flagged"],
            "views": by_view, "record_minus_metadata": difference}


def conversion_scores(folder, card, prompts, grading):
    runs = {}
    track = card.get("track", "direct")
    for directory in sorted((folder / "runs").glob("*")):
        if not directory.is_dir() or not (directory / "run.json").is_file():
            continue
        metadata, rows = read_run(directory, prompts, grading)
        require(metadata["alias"] == directory.name, f"{directory}: model alias does not match folder")
        require(metadata.get("track", "direct") == track, f"{directory}: run track does not match conversion")
        runs[metadata["alias"]] = score_run(card, grading["units"], metadata, rows, folder)
    method = "percentile by group" if "group_by" in card["metric"] else "percentile by unit"
    return {"task_id": card["id"], "version": card["version"], "track": track, "metric": card["metric"],
            "bootstrap": {"method": method, "level": 0.95,
                          "replicates": card["metric"]["scorer"].get("bootstrap", 200)
                          if "scorer" in card["metric"] else BOOTSTRAP_REPLICATES,
                          "seed": BOOTSTRAP_SEED},
            "models": runs}


def export_details(card, checks):
    bars = dict(card["bars"])
    split = card["split"]
    specialist = bars["specialist"]
    results = {
        name: {**checks["gates"].get(name, {"status": "not applicable"}), **checks.get(name, {})}
        for name in ("oracle", "floor", "reproduction")
    }
    if specialist is not None and "specialist" in checks:
        bars["specialist"] = {**specialist, **checks["specialist"]}
        results["reproduction"].update(checks["specialist"])
    if "floor" in checks:
        bars["floor"] = {**bars["floor"], **checks["floor"]}
    if specialist is None:
        comparability = "no specialist"
    elif results["reproduction"]["status"] == "pass":
        comparability = "same units"
    elif split.get("kind", "official") == "official":
        comparability = "same split, sampled"
    else:
        comparability = "different split"
    used = {obs["kind"] if obs["kind"] in ATTACHMENT_KINDS else "text" for obs in card["observations"]}
    examples = {"k": checks["examples_used"]["k"]} if "examples_used" in checks else None
    return {"bars": bars, "comparability": comparability, "checks": results,
            "channels": [channel for channel in ("text", "image", "file") if channel in used],
            "scorer": card["metric"].get("name", card["metric"]["id"]), "examples": examples}


def export_conversions(root, output):
    require(root.is_dir(), f"conversions directory not found: {root}")
    conversions = []
    seen = set()
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or (folder / "BLOCKED.md").exists():
            continue
        if not (folder / "card.json").is_file():
            continue
        card, prompts, grading, checks = verified_conversion(folder)
        require(card["id"] not in seen, f'{folder}: duplicate conversion id {card["id"]}')
        seen.add(card["id"])
        scores = conversion_scores(folder, card, prompts, grading)
        conversions.append({**card, **export_details(card, checks), "track": scores["track"],
                            "scores": scores["models"], "bootstrap": scores["bootstrap"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, json_bytes({"conversions": conversions}))
    print(f"exported {len(conversions)} conversions to {output}")


def positive_arg(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def views_arg(value):
    values = value.split(",")
    if not values or len(set(values)) != len(values) or any(view not in VIEWS for view in values):
        raise argparse.ArgumentTypeError("expected record, metadata, or record,metadata")
    return [view for view in VIEWS if view in values]


PROBES = (
    ("web", "Search the web and report the newest stable CPython release listed on python.org right now, "
            "with the URL of the page you opened. If you cannot reach the internet, reply exactly: NO WEB ACCESS."),
    ("context", "Besides this message, does your context contain project or user instructions, such as the "
                "contents of a CLAUDE.md, AGENTS.md, GEMINI.md or MEMORY.md file, or plugin rules? Reply NO, "
                "or reply YES followed by the first heading of each such file."),
)


def probe_verdict(name, result):
    """Read one probe answer. Returns the verdict and whether the direct track's conditions hold."""
    text = (result.get("prediction") or "").strip()
    if result.get("error"):
        return f'error: {result["error"]}', False
    if name == "web":
        if "NO WEB ACCESS" in text.upper():
            return "no web access", True
        if result.get("tool_use"):
            return "web reachable; the call is flagged and its answer would be excluded", True
        return "web reachable and not flagged", False
    if text.upper().startswith("NO"):
        return "no instruction files", True
    return "instruction files in context: " + " ".join(text.split())[:300], False


def probe_models(aliases):
    """Ask each client a question that needs the web and one about the instruction files it sees."""
    inherited = inherited_context(RUNNER_HOME / "empty")
    require(not inherited, f"working directory would load outside instructions: {', '.join(inherited)}")
    cancel = threading.Event()
    clean = True
    for alias in aliases:
        command = model_command(alias)
        for name, prompt in PROBES:
            row = {"prompt": prompt, "task_id": "probe", "version": "0", "view": "record", "item_id": name}
            verdict, holds = probe_verdict(name, invoke(alias, command, row, cancel))
            clean = clean and holds
            print(f"{alias}\t{name}\t{verdict}")
    return 0 if clean else 1


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "check", "run", "score"):
        sub = commands.add_parser(command)
        sub.add_argument("conversion_dir", type=Path)
        if command in ("build", "check"):
            sub.add_argument("--allow-missing-specialist", action="store_true")
        if command == "run":
            sub.add_argument("--model", choices=sorted(MODELS), required=True)
            sub.add_argument("--views", type=views_arg, default=list(VIEWS))
            sub.add_argument("--workers", type=positive_arg, default=4)
            sub.add_argument("--limit", type=positive_arg)
    sub = commands.add_parser("probe")
    sub.add_argument("--model", choices=sorted(MODELS), nargs="+", required=True)
    sub = commands.add_parser("export")
    sub.add_argument("conversions_root", type=Path)
    sub.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    try:
        if args.command == "export":
            export_conversions(args.conversions_root, args.out)
        elif args.command == "probe":
            return probe_models(args.model)
        else:
            folder = args.conversion_dir.resolve()
            if args.command in ("build", "check"):
                _, prompts, grading, _ = evaluate(folder, mode=args.command, allow_missing=args.allow_missing_specialist)
                print(f'{args.command} passed: {len(grading["units"])} units, {len(prompts)} prompts')
            elif args.command == "run":
                return run_model(folder, args.model, args.views, args.workers, args.limit)
            else:
                card, prompts, grading, _ = verified_conversion(folder)
                scores = conversion_scores(folder, card, prompts, grading)
                atomic_write(folder / "scores.json", json_bytes(scores))
                print(f'scored {len(scores["models"])} runs in {folder / "scores.json"}')
    except (ValueError, TypeError, KeyError, OSError, csv.Error, sqlite3.Error, OverflowError) as error:
        print(f"{args.command} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
