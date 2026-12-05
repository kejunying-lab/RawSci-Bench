#!/usr/bin/env python3
"""Build, run and score the nested RawSci-Bench extension using frozen rawbench."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import fcntl
import json
import os
from pathlib import Path
import random
import shlex
import sqlite3
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[5])) / "experiment/exp1"))
OUT = Path(os.environ.get("RAWSCI_EXTENDED", EXP / "extended_500"))
os.environ["RAWBENCH_WORK"] = str(OUT)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[5])) / "rawbench"))))
import rawbench as rb

MODELS = ("claude-fable-5-2", "gpt-6.2-sol", "gemini-4-neon")
DROPPED = {"w10-bonn-epilepsy-eeg", "w10-abide-fmri-asd"}
REBUILDS = {"w6-scgpt-hpancreas": "w6-scgpt-hpancreas-allgenes",
            "g4-german-covid-nowcast": "g4-german-covid-nowcast-revisions"}
WRITABLE_SCORERS = {"w8-cafa3-mfo-nk", "w8-uspto-50k", "w8-uspto-mit", "w6-ptb-xl"}
GROUP_B = ("w3-bh-hte-ood", "w6-trialbench", "chemllmbench-iupac",
           "w8-bprna-new", "w8-bprna-ts0-macro", "w6-completerxn",
           "w6-bend", "w8-ogbg-molhiv", "g3-w2-hint-phase-i", "ecg200")
CASMI = "w8-casmi-2016-cat1-resumed"
VIEWS = ("record",)
PINNED_CLAUDE_BIN = EXP / "runner-bin"


def required(path):
    rb.require(path.is_file(), f"Cannot proceed - required data file not found: {path}")
    return path


def roster():
    manifest = rb.load_json(EXP / "kept_v2_manifest.json")
    maintained = dict.fromkeys(manifest["main_51"] + manifest["post_cutoff_2"], "retained")
    for old, new in REBUILDS.items():
        maintained[old] = "superseded by Group A"
        maintained[new] = "Group A replacement"
    maintained.update(dict.fromkeys(DROPPED, "dropped by adjudication"))
    maintained.update(dict.fromkeys(GROUP_B, "Group B pending final inclusion"))
    maintained[CASMI] = "Group E pending final inclusion"
    return maintained


def source_folder(benchmark):
    rb.require(benchmark in roster() and benchmark not in DROPPED | REBUILDS.keys(),
               f"ineligible benchmark: {benchmark}")
    return EXP / "conversions" / benchmark


def digests(folder, names):
    return {name: rb.sha_file(required(folder / name)) for name in names}


def frozen_bundle(folder):
    names = ("card.json", "records.csv", "prompts.jsonl", "grading.json", "checks.json")
    hashes = digests(folder, names)
    checks = rb.load_json(folder / "checks.json")
    for name in names[:-1]:
        rb.require(checks.get(Path(name).stem + "_sha256") == hashes[name],
                   f"{folder}/{name} does not match the frozen build record")
    card = rb.load_json(folder / "card.json")
    rb.validate_card(card)
    rb.require("examples" not in card and card.get("track", "direct") == "direct" and
               card["source"]["access"] == "public", f"{folder}: expected public zero-shot direct conversion")
    rb.require(not any(x["status"] == "fail" for x in checks["gates"].values()),
               f"{folder}/checks.json records a failed conversion")
    with (folder / "prompts.jsonl").open("rb") as stream:
        prompts = [json.loads(line) for line in stream if line.strip()]
    return card, prompts, rb.load_json(folder / "grading.json"), hashes


def allocation(counts, size, rng):
    """Frozen largest-remainder apportionment with seeded tie ordering."""
    keys = sorted(counts)
    total = sum(counts.values())
    base = {key: divmod(size * counts[key], total) for key in keys}
    remaining = size - sum(whole for whole, _ in base.values())
    rng.shuffle(keys)
    keys.sort(key=lambda key: base[key][1], reverse=True)
    return {key: base[key][0] + (index < remaining) for index, key in enumerate(keys)}


def nested_sample(pool, original, split, size):
    ordered = sorted(pool, key=lambda row: row["id"])
    original_ids = {row["id"] for row in original}
    rb.require(len(original_ids) == len(original) <= size <= len(ordered), "invalid nested sample size")
    rb.require(original_ids <= {row["id"] for row in ordered}, "frozen record outside the official source pool")
    remaining = [row for row in ordered if row["id"] not in original_ids]
    needed = size - len(original)
    strata = split.get("strata")
    rng = random.Random(split["seed"])
    if strata is None:
        additions = rng.sample(remaining, needed)
        quotas = {"all": size}
    else:
        goals = allocation(Counter(row[strata] for row in ordered), size, rng)
        pinned = Counter(row[strata] for row in original)
        deficits = {key: max(quota - pinned[key], 0) for key, quota in goals.items()}
        take = deficits if sum(deficits.values()) == needed else allocation(deficits, needed, rng)
        groups = defaultdict(list)
        for row in remaining:
            groups[row[strata]].append(row)
        additions = [row for key, count in take.items() for row in rng.sample(groups[key], count)]
        quotas = {"pool": dict(Counter(row[strata] for row in ordered)), "unconstrained": goals,
                  "frozen": dict(pinned), "effective": dict(pinned + Counter(row[strata] for row in additions))}
    return original + sorted(additions, key=lambda row: row["id"]), quotas


def attachment_manifest(card, selected, original_count, source, recovered):
    observations = [obs for obs in card["observations"] if obs["kind"] in rb.ATTACHMENT_KINDS]
    first = selected[:original_count]
    extra = selected[original_count:]
    result = rb.record_attachments(source, observations, first, first)
    result.update(rb.record_attachments(recovered or source, observations, extra, extra))
    return result


def floor_answers(card, folder, units, selected, keys):
    floor = card["bars"]["floor"] or {}
    if "answers" in floor:
        return rb.floor_predictions(floor, card, units, selected, keys)
    metric = card["metric"]
    if metric["id"] == "auroc":
        # Ranking is identical for any constant score. Use the observed
        # training positive rate where the frozen runner provides it.
        value = (rb.training_positive_rate(folder, card)[0]
                 if card["id"] in {"w9-tdc-ames", "w9-tdc-herg"} else 0.5)
        return dict.fromkeys(units, value)
    return None


def scorer(card, folder, units, keys, *, bootstrap=True, selected=None):
    metric = card["metric"]
    native = metric.get("scorer")
    if native and bootstrap and native.get("bootstrap", 200) == 0:
        strata = card["split"]["strata"]
        groups = defaultdict(list)
        for unit, record in zip(units, selected, strict=True):
            groups[record[strata]].append(unit)

        def stratified(items, answers):
            rng = random.Random(rb.BOOTSTRAP_SEED)
            draws = [[unit for group in groups.values() for unit in rng.choices(group, k=len(group))]
                     for _ in range(200)]
            value, estimates = rb.native_result(folder, metric, units, keys, items, answers, draws)
            return rb.native_estimate(value, [value for value in estimates if value is not None], len(items))
        return stratified
    if native and bootstrap:
        return rb.native_run_scorer(folder, metric, units, keys)
    if "scorer" in card["metric"]:
        def point(items, answers):
            value, _ = rb.native_result(folder, card["metric"], units, keys, items, answers)
            return {"value": value, "units": len(items)}
        return point
    def builtin(items, answers):
        return rb.builtin_estimate(card, units, keys, items, answers,
                                   replicates=rb.BOOTSTRAP_REPLICATES if bootstrap else 0)
    return builtin


def scorer_folder(card, source, selected):
    # These frozen wrappers either create scratch files beside the scorer or
    # consult the sample size stored in selection.json. Mirror only their
    # dependencies and keep every write outside the source conversion.
    if card["id"] not in WRITABLE_SCORERS:
        return source
    folder = OUT / card["id"] / "scorer"
    folder.mkdir(parents=True, exist_ok=True)
    write_once(folder / "scorer.py", required(source / "scorer.py").read_bytes())
    for name in ("source", ".venv"):
        target = source / name
        link = folder / name
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
        rb.require(link.resolve() == target.resolve(), f"{link}: unexpected dependency")
    if card["id"] == "w6-ptb-xl":
        spec = rb.load_json(required(source / "selection.json"))
        spec["selected"] = [row["id"] for row in selected]
        write_once(folder / "selection.json", rb.json_bytes(spec))
    return folder


def score_check(card, source, grading, selected):
    units = grading["units"]
    keys = rb.stored_keys(card, units)
    score = scorer(card, scorer_folder(card, source, selected), units, keys, bootstrap=False)
    metric = card["metric"]
    oracle_answers = ({unit: [key] * len(metric["quantiles"]) for unit, key in keys.items()}
                      if metric["id"] == "crps_quantile" else keys)
    oracle = score(units, oracle_answers)["value"]
    rb.require(oracle is not None, "scorer undefined on the answer key")
    if "scorer" in metric:
        rb.require(abs(oracle - metric["best"]) <= metric.get("best_tolerance", 1e-9),
                   f"oracle score {oracle} differs from {metric['best']}")
    floor = floor_answers(card, source, units, selected, keys)
    return {"oracle": oracle, "floor_on_sample": score(units, floor)["value"] if floor else None}


def write_once(path, data):
    if path.exists():
        rb.require(path.read_bytes() == data, f"{path} differs from existing output")
    else:
        rb.atomic_write(path, data)


def build(benchmark):
    source = source_folder(benchmark)
    card, original_prompts, original_grading, frozen = frozen_bundle(source)
    rb.check_sources(source, card["source"])
    frozen_records = rb.read_records(source / "records.csv", card)
    old_units = original_grading["units"]
    old_by_id = {row["id"]: row for row in frozen_records}
    original = [old_by_id[entry["source_id"]] for entry in old_units.values()]
    split = card["split"]
    size = min(500, split["test_units_total"])
    recovered = (OUT / benchmark / "recovered") if (OUT / benchmark / "recovered/records.csv").is_file() else None
    if recovered:
        receipt = rb.load_json(required(recovered / "provenance.json"))
        rb.require(receipt["records_sha256"] == rb.sha_file(recovered / "records.csv") and
                   receipt["frozen_records_sha256"] == frozen["records.csv"],
                   f"{recovered}: extraction provenance changed")
        count = receipt.get("materialized_units", receipt["source_units"])
        recover_card = {**card, "split": {**split, "test_units_total": count}}
        pool = rb.read_records(recovered / "records.csv", recover_card)
        size = min(500, receipt["source_units"])
    else:
        pool = frozen_records
    rb.require(len(pool) >= size, f"Cannot proceed - required data file not found: "
               f"{OUT / benchmark / 'recovered/records.csv'} (complete eligible records; "
               f"{source / 'records.csv'} has {len(pool)} of {split['test_units_total']})")
    if benchmark == "w10-brain-tumor-mri":
        rb.require(recovered is not None, f"Cannot proceed - required data file not found: "
                   f"{OUT / benchmark / 'recovered/records.csv'} (official fold 1)")
    if recovered:
        pool_by_id = {row["id"]: row for row in pool}
        rb.require(all(pool_by_id.get(row["id"]) == row for row in original),
                   f"{recovered}: original records did not reconcile")
    selected, quotas = nested_sample(pool, original, split, size)
    if recovered and "materialized_units" in receipt:
        rb.require(len(pool) == size == receipt["materialized_units"], "partial materialization must match sample")
        projected = [{key: row[key] for key in ("id", split["strata"])} for row in selected]
        rb.require(rb.sha_bytes(rb.json_bytes(projected)) == receipt["selection_sha256"],
                   f"{recovered}: selected source IDs or labels differ from the verified full-pool draw")
        quotas = receipt["quotas"]
    manifests = attachment_manifest(card, selected, len(original), source, recovered)
    prompts, grading = rb.make_bundle(card, selected, manifests)
    rb.require(rb.jsonl_bytes(prompts[:len(original_prompts)]) == (source / "prompts.jsonl").read_bytes() and
               {unit: grading["units"][unit] for unit in old_units} == old_units,
               f"{source}: extended prompt or key differs on a frozen unit")
    rb.check_observation_columns(card)
    rb.check_identifiers(card, pool, prompts, grading)
    rb.check_target_leak(card, grading, prompts)
    if rb.scoring_columns(card):
        rb.check_scoring_leak(card, dict(zip(grading["units"], selected, strict=True)), prompts)
    rb.check_roundtrip(card, selected, prompts)
    rb.check_prompt_budget(card, prompts)
    if manifests:
        rb.require(all(item["media_type"].startswith("image/") for files in manifests.values() for item in files),
                   f"{source}: unexpected non-image attachment requires text leak check")
    checks = score_check(card, source, grading, selected)
    folder = OUT / benchmark
    folder.mkdir(parents=True, exist_ok=True)
    checks.update({"prompts_sha256": rb.sha_bytes(rb.jsonl_bytes(prompts)),
                   "grading_sha256": rb.sha_bytes(rb.json_bytes(grading)),
                   "frozen": frozen, "tool_sha256": rb.sha_file(EXP / "tool/rawbench.py"),
                   "selected": [row["id"] for row in selected],
                   "original": len(original), "units": size, "source_pool_units": len(pool),
                   "declared_source_units": split["test_units_total"] if not recovered else receipt["source_units"],
                   "recovered": str(recovered) if recovered else None,
                   "recovered_records_sha256": receipt["records_sha256"] if recovered else None,
                   "strata": split.get("strata"), "seed": split["seed"], "quotas": quotas,
                   "max_prompt_chars": max(len(row["prompt"]) for row in prompts)})
    write_once(folder / "card.json", rb.json_bytes(card))
    write_once(folder / "grading.json", rb.json_bytes(grading))
    write_once(folder / "prompts.jsonl", rb.jsonl_bytes(prompts))
    write_once(folder / "checks.json", rb.json_bytes(checks))
    return checks


def load_extension(benchmark):
    folder = OUT / benchmark
    source = source_folder(benchmark)
    card, old_prompts, old_grading, frozen = frozen_bundle(source)
    checks = rb.load_json(required(folder / "checks.json"))
    rb.require(frozen == checks["frozen"] and rb.sha_file(EXP / "tool/rawbench.py") == checks["tool_sha256"],
               f"{folder}: frozen inputs changed since build")
    hashes = digests(folder, ("prompts.jsonl", "grading.json"))
    rb.require(all(checks[Path(key).stem + "_sha256"] == value for key, value in hashes.items()) and
               rb.load_json(folder / "card.json") == card, f"{folder}: extended bundle changed")
    with (folder / "prompts.jsonl").open("rb") as stream:
        prompts = [json.loads(line) for line in stream if line.strip()]
    grading = rb.load_json(folder / "grading.json")
    rb.require(rb.jsonl_bytes(prompts[:len(old_prompts)]) == (source / "prompts.jsonl").read_bytes() and
               all(grading["units"][key] == value for key, value in old_grading["units"].items()),
               f"{folder}: frozen prompt or key prefix changed")
    return folder, source, card, prompts, grading, checks, old_prompts, old_grading


def model_command(card, prompts, model):
    images = any(row.get("attachments") for row in prompts)
    if model == "gemini-4-neon" and images:
        return None
    return rb.model_command(model, track=card.get("track", "direct"), images=images)


def read_rows(directory, prompts, grading, command, *, verify_bundle=True):
    """Validate run identity without decoding rejections or exposing answer text."""
    metadata = rb.load_json(required(directory / "run.json"))
    expected = {(row["view"], row["item_id"]): row for row in prompts}
    if verify_bundle:
        rb.require(metadata["prompts_sha256"] == rb.sha_bytes(rb.jsonl_bytes(prompts)) and
                   metadata["grading_sha256"] == rb.sha_bytes(rb.json_bytes(grading)),
                   f"{directory}: run bundle SHA-256 mismatch")
    rb.require(metadata["command"] == command and metadata["alias"] == directory.name and
               metadata.get("track", "direct") == "direct" and metadata.get("client_version") and
               str(metadata.get("working_directory", "")).endswith("/rawbench-runner/empty"),
               f"{directory}: client command or conditions differ")
    raw = required(directory / "predictions.jsonl").read_bytes()
    rb.require(rb.sha_bytes(raw) == metadata["predictions_sha256"], f"{directory}: stale predictions export")
    rows = {}
    for line in raw.split(b"\n"):
        if not line:
            continue
        row = json.loads(line)
        key = row["view"], row["item_id"]
        spec = expected.get(key)
        rb.require(spec and key not in rows and row["model"] == directory.name and
                   row["task_id"] == spec["task_id"] and row["version"] == spec["version"] and
                   row["prompt_sha256"] == rb.sha_bytes(spec["prompt"].encode()) and
                   isinstance(row["prediction"], str) and type(row["tool_use"]) is bool,
                   f"{directory}: invalid prediction identity {key}")
        rows[key] = row
    sidecar = directory / "rejected.jsonl"
    if sidecar.is_file():
        for line in sidecar.read_text().splitlines():
            entry = json.loads(line)
            key = entry["view"], entry["item_id"]
            rb.require(key in rows, f"{sidecar}: rejection has no stored response {key}")
            rows[key]["rejected"] = True
    return metadata, rows


def reused_rows(source, model, command, old_prompts, old_grading):
    directory = source / "runs" / model
    if not (directory / "run.json").is_file():
        return {}, None
    try:
        metadata, rows = read_rows(directory, old_prompts, old_grading, command)
    except (KeyError, ValueError, OSError) as error:
        return {}, str(error)
    provenance = {"path": str(directory), "client_version": metadata["client_version"],
                  "predictions_sha256": metadata["predictions_sha256"]}
    return {key: {**row, "frozen_run": provenance} for key, row in rows.items() if key[0] in VIEWS}, None


def count_checkpoint(folder, model):
    db = folder / "runs" / model / "predictions.jsonl.checkpoint.sqlite3"
    if not db.is_file():
        return set(), set()
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
        rows = [json.loads(value) for value, in con.execute("SELECT row_json FROM result")]
    return ({(row["view"], row["item_id"]) for row in rows if "frozen_run" in row},
            {(row["view"], row["item_id"]) for row in rows if "frozen_run" not in row})


def dry_run(ids):
    result = []
    for benchmark in ids:
        status = roster()[benchmark]
        folder = OUT / benchmark
        if not (folder / "checks.json").is_file():
            result.append({"benchmark": benchmark, "scope": status, "ready": False})
            continue
        folder, source, card, prompts, grading, checks, old_prompts, old_grading = load_extension(benchmark)
        for model in MODELS:
            command = model_command(card, prompts, model)
            if command is None:
                continue
            old, warning = reused_rows(source, model, command, old_prompts, old_grading)
            reused, new = count_checkpoint(folder, model)
            frozen_keys = reused | old.keys()
            total = len(grading["units"])
            result.append({"benchmark": benchmark, "scope": status, "ready": True, "model": model,
                           "units": total, "original_units": checks["original"],
                           "frozen_reusable": len(frozen_keys - new), "new_calls_done": len(new),
                           "new_calls_total": total - len(frozen_keys - new),
                           "new_calls_remaining": total - len(frozen_keys | new),
                           "command": shlex.join(command), "frozen_run_issue": warning})
    return result


def attachment_stage(source, folder, checks, row, destination, original_stage):
    old = int(row["item_id"][1:]) <= checks["original"]
    recovered = checks["recovered"]
    root = source if old or not recovered else Path(recovered)
    return original_stage(root, row, destination)


@contextmanager
def frozen_runtime(bundle, reused, smoke_unit=None):
    folder, source, card, prompts, grading, checks, *_ = bundle
    original_stage = rb.stage_attachments
    original_open = rb.open_checkpoint
    original_dispatch = rb.dispatch
    indices = {(row["view"], row["item_id"]): index for index, row in enumerate(prompts)}

    def verified(path):
        rb.require(path == folder, f"unexpected run destination {path}")
        return card, prompts, grading, checks

    def open_checkpoint(path, signature, config):
        database, metadata = original_open(path, signature, config)
        with database:
            database.executemany("INSERT OR IGNORE INTO result VALUES (?, ?)",
                                 [(indices[key], rb.json_text(row)) for key, row in reused.items()])
        return database, metadata

    def dispatch(database, pending, *args):
        if smoke_unit:
            pending = [item for item in pending if item[1]["item_id"] == smoke_unit]
            rb.require(len(pending) <= 1, "smoke must make at most one call")
        return original_dispatch(database, pending, *args)

    def stage(_, row, destination):
        return attachment_stage(source, folder, checks, row, destination, original_stage)

    original_verified = rb.verified_conversion
    rb.verified_conversion = verified
    rb.open_checkpoint = open_checkpoint
    rb.dispatch = dispatch
    rb.stage_attachments = stage
    try:
        yield
    finally:
        rb.verified_conversion = original_verified
        rb.open_checkpoint = original_open
        rb.dispatch = original_dispatch
        rb.stage_attachments = original_stage


def run(benchmark, model, workers, smoke, include_pending):
    bundle = load_extension(benchmark)
    folder, source, card, prompts, _, checks, old_prompts, old_grading = bundle
    rb.require(roster()[benchmark] == "retained" or include_pending,
               f"{benchmark}: provisional roster or conversion; pass --include-pending after review")
    command = model_command(card, prompts, model)
    rb.require(command is not None, f"{model} is text-only")
    reused, warning = reused_rows(source, model, command, old_prompts, old_grading)
    if warning:
        print(f"{benchmark}/{model}: frozen answers could not be verified: {warning}", file=sys.stderr)
    if smoke:
        rb.require(checks["units"] > checks["original"], f"{benchmark}: no new smoke unit")
        unit = f"u{checks['original'] + 1:03d}"
    else:
        unit = None
    if model == MODELS[0] and (PINNED_CLAUDE_BIN / "claude").is_file():
        os.environ["PATH"] = str(PINNED_CLAUDE_BIN) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("DISABLE_AUTOUPDATER", "1")
    os.environ.setdefault("RAWBENCH_DIRECT_TIMEOUT", "21600" if not smoke else "180")
    limit = checks["original"] + 1 if smoke else None
    with frozen_runtime(bundle, reused, unit):
        return rb.run_model(folder, model, list(VIEWS), workers, limit)


def selected_records(bundle):
    _, source, card, _, _, checks, *_ = bundle
    records_file = source / "records.csv"
    if checks["recovered"]:
        records_file = required(Path(checks["recovered"]) / "records.csv")
        rb.require(rb.sha_file(records_file) == checks["recovered_records_sha256"],
                   f"{records_file}: recovered records changed")
        card = {**card, "split": {**card["split"], "test_units_total": checks["source_pool_units"]}}
    records = {row["id"]: row for row in rb.read_records(records_file, card)}
    return [records[key] for key in checks["selected"]]


def score_extension(benchmark, models):
    bundle = load_extension(benchmark)
    folder, source, card, prompts, grading, checks, *_ = bundle
    units = grading["units"]
    keys = rb.stored_keys(card, units)
    method = card["metric"]
    selected = selected_records(bundle)
    metric_home = scorer_folder(card, source, selected)
    score = scorer(card, metric_home, units, keys, selected=selected)
    floor = floor_answers(card, source, units, selected, keys)
    results = {}
    # Keep prediction dictionaries alive because the frozen pooled scorer
    # memoizes by object identity.
    predictions_by_model = {}
    for model in models:
        command = model_command(card, prompts, model)
        if command is None:
            continue
        directory = folder / "runs" / model
        if not (directory / "run.json").is_file():
            results[model] = {"status": "missing"}
            continue
        with (directory / "run.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            meta, stored = read_rows(directory, prompts, grading, command)
        expected = {("record", unit) for unit in units}
        if not expected <= stored.keys():
            results[model] = {"status": "incomplete", "answered": len(stored.keys() & expected),
                              "sampled": len(units)}
            continue
        parsed = {}
        unusable = Counter()
        for unit, key in units.items():
            row = stored["record", unit]
            reason = ("abstention" if row.get("declined") or row.get("rejected") else
                      "tool_or_turn_exclusion" if row["tool_use"] or row.get("excluded") else None)
            value = None if reason else rb.parse_prediction(
                row, card["target"], method, key.get("candidates", ()))
            if value is None:
                unusable[reason or "unparseable"] += 1
                if reason == "abstention" and floor is not None:
                    value = floor[unit]
                elif "scorer" not in method and not rb.includes_unparseable(card["target"]):
                    if floor is None:
                        parsed = None
                        break
                    value = floor[unit]
            parsed[unit] = value
        details = {"sampled": len(units), "unusable": dict(unusable),
                   "run_fingerprint": meta["fingerprint"], "predictions_sha256": meta["predictions_sha256"],
                   "reused": sum("frozen_run" in stored[key] for key in expected)}
        if parsed is None:
            results[model] = {**details, "status": "unscorable", "reason": "missing numeric replacement"}
        else:
            predictions_by_model[model] = parsed
            estimate = score(units, parsed)
            results[model] = {**details, **estimate,
                              "status": "scored" if estimate["value"] is not None else "undefined"}
    majority = None
    if card["target"]["type"] == "label":
        # Report the modal class on the sampled units as a descriptive
        # no-information reference. The card comparator stays separate.
        label = Counter(keys.values()).most_common(1)[0][0]
        majority = {"label": label, **score(units, dict.fromkeys(units, label))}
    native = method.get("scorer")
    stratified = native and native.get("bootstrap", 200) == 0
    resampling = "within strata" if stratified else "by group" if "group_by" in method else "by unit"
    replicates = (native.get("bootstrap", 200) or 200) if native else rb.BOOTSTRAP_REPLICATES
    output = {"benchmark": benchmark, "metric": method,
              "bootstrap": {"method": resampling, "seed": rb.BOOTSTRAP_SEED,
                            "replicates": replicates, "level": 0.95},
              "grading_sha256": checks["grading_sha256"], "units": len(units),
              "floor": score(units, floor) if floor else None, "sample_majority": majority,
              "models": results}
    name = "scores.json" if tuple(models) == MODELS else f"scores-{models[0]}.json"
    rb.atomic_write(folder / name, rb.json_bytes(output))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("build", "dry-run"):
        sub = actions.add_parser(name)
        sub.add_argument("benchmarks", nargs="*")
    for name in ("run", "score"):
        sub = actions.add_parser(name)
        sub.add_argument("benchmark")
        sub.add_argument("--model", choices=MODELS, required=name == "run")
    sub = actions.choices["run"]
    sub.add_argument("--workers", type=rb.positive_arg, default=1)
    sub.add_argument("--smoke", action="store_true")
    sub.add_argument("--include-pending", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "build":
            results = {}
            for benchmark in args.benchmarks or roster():
                scope = roster()[benchmark]
                if benchmark in DROPPED:
                    result = {"status": "excluded"}
                elif benchmark in REBUILDS:
                    result = {"status": "superseded", "replacement": REBUILDS[benchmark]}
                else:
                    try:
                        checks = build(benchmark)
                        result = {"status": "built", **checks}
                    except (ValueError, TypeError, KeyError, OSError, csv.Error) as error:
                        result = {"status": "blocked", "error": str(error)}
                results[benchmark] = {**result, "scope": scope}
                print(benchmark, result["status"], result.get("units", result.get("error", "")), flush=True)
            name = "build.json" if not args.benchmarks else "build_selected.json"
            rb.atomic_write(HERE / name, rb.json_bytes(results))
            return 1 if any(row["status"] == "blocked" for row in results.values()) else 0
        if args.action == "dry-run":
            print(json.dumps(dry_run(args.benchmarks or roster()), indent=2))
        elif args.action == "run":
            return run(args.benchmark, args.model, args.workers, args.smoke, args.include_pending)
        else:
            result = score_extension(args.benchmark, [args.model] if args.model else MODELS)
            print(json.dumps(result, indent=2))
    except (ValueError, TypeError, KeyError, OSError, sqlite3.Error) as error:
        print(f"{args.action} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
