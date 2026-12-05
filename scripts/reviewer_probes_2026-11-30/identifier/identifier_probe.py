#!/usr/bin/env python3
"""Build, run, and score the named-entity identifier-only control."""

import os
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from functools import partial
import gzip
import io
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import zipfile

sys.dont_write_bytecode = True
HERE = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[4])) / "experiment/exp1")) / "reviewer_probes_2026-11-30" / "identifier"
sys.path.insert(0, str(HERE.parent))
from completion_probe import (  # noqa: E402
    CONVERSIONS, DATA, EXP, PAPER, SEED, checkpointed, csv_rows, invoke, jsonl,
    live_command, positive, rb, read_json, record_client_events, recorded_filter_units,
    save_json, save_jsonl, version,
)

DATASETS = {
    "w6-scgpt-hpancreas": ("Released cell identifier", "source/demo_test.h5ad", "Celltype"),
    "w8-scgpt-ms": ("Released cell identifier", "source/filtered_ms_adata.h5ad", "celltype"),
    "w8-scgpt-myeloid": ("Released cell identifier", "source/query_adata.h5ad", "cell_type"),
    "w8-physionet-2012-mortality": ("PhysioNet Set C RecordID", "source/set-c.tar.gz", ""),
    "care-enzyme-class": ("UniProtKB accession", "30_protein_test.csv", ""),
    "w5-protein-proteinshake": ("PDB identifier", "source/EnzymeCommissionDataset.residue.avro.gz", ""),
    "w8-cafa3-mfo-nk": ("Released protein identifier", "source/mfo-nk-targets.fasta", ""),
    "w8-bernett-human-ppi": ("UniProtKB accessions in pair order", "source/Intra2_pos_rr.txt", ""),
    "w9-proteingym-clinical": ("RefSeq accession and missense substitution", "source/clinical_substitutions.csv", ""),
    "w8-proteingym-substitutions": ("ProteinGym DMS identifier", "source/assay-metadata.csv", ""),
    "w6-peer": ("", "source/fluorescence.tar.gz", ""),
    "w8-flip-meltome-mixed": ("", "source/mixed_split.csv.gz", ""),
}
MODELS = ("claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon")
CLASS_FILE = PAPER / "site/build_site.py"
FILTER_FILE = DATA / "opus5_fallback_units.csv"
CODEX_HOME = EXP.parent / "runner-home/codex"
VIEW = "identifier"
BUILD = HERE / "built"
MANIFEST = BUILD / "manifest.json"
NO_ID = {
    "w6-peer": "Fluorescence test LMDB has no variant accession or name. Its database key is the row index.",
    "w8-flip-meltome-mixed": "The released mixed split has no identifier column. Conversion IDs use row order.",
}
CONTEXT = {
    "care-enzyme-class": "An Enzyme Commission number specifies the reaction an enzyme catalyzes. "
    "Its four levels progress from the broad reaction class to the specific activity.",
    "w5-protein-proteinshake": "The top-level Enzyme Commission class describes the type of reaction the enzyme catalyzes.",
    "w8-cafa3-mfo-nk": "Use Gene Ontology molecular function terms for biochemical activities of the protein.",
    "w9-proteingym-clinical": "The variant is specified as <wild-type residue><1-based position><mutant residue>. "
    "Positive (1) indicates clinically pathogenic and negative (0) indicates benign.",
    "w8-proteingym-substitutions": "The variant identifiers follow the order of the corresponding sequences. "
    "All variants were measured in the same assay. Higher fitness scores indicate better performance in that assay.",
}
UNIT_NAMES = {
    "care-enzyme-class": "One protein",
    "w8-cafa3-mfo-nk": "One protein",
    "w8-bernett-human-ppi": "One pair of human proteins",
    **dict.fromkeys((key for key in DATASETS if key.startswith(("w6-scgpt", "w8-scgpt"))), "One cell"),
}


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
    return path


def fingerprint(path):
    require_file(path)
    return {"path": str(path), "sha256": rb.sha_file(path),
            "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}


def cohort():
    tree = ast.parse(require_file(CLASS_FILE).read_text())
    regimes = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == "TASK_REGIME")
    tests = {row["test"]: row for row in csv_rows(require_file(DATA / "tests.csv"))}
    named = {bid for bid in tests if regimes.get(bid) == "literature"}
    rb.require(named == DATASETS.keys(), "manuscript named-entity cohort differs from the 12 source rules")
    return tests


def frozen(folder):
    checks = read_json(require_file(folder / "checks.json"))
    for filename in ("card.json", "grading.json", "prompts.jsonl", "records.csv"):
        path = require_file(folder / filename)
        rb.require(rb.sha_file(path) == checks[f"{path.stem}_sha256"], f"{path}: frozen SHA-256 mismatch")
    card = read_json(folder / "card.json")
    grading = read_json(folder / "grading.json")
    prompts = jsonl(folder / "prompts.jsonl")
    indexed = {(r["view"], r["item_id"]): r for r in prompts}
    rb.require(card["id"] == grading["task_id"] == folder.name and len(indexed) == len(prompts)
               and set(indexed) == {(view, unit) for view in rb.VIEWS for unit in grading["units"]},
               f"{folder}: frozen prompt and key identity mismatch")
    rb.require(card.get("track", "direct") == "direct", f"{folder}: identifier calls require direct-track tasks")
    return card, prompts, grading, indexed


def unique_index(pairs, path):
    result = {}
    for key, value in pairs:
        rb.require(key and key not in result, f"{path}: blank or duplicate identifier {key!r}")
        result[key] = value
    return result


def check_join(condition, path, sid):
    rb.require(condition, f"{path}: identifier or key join failed for {sid}")


def cell_ids(path, label, rows):
    import h5py

    with h5py.File(path) as source:
        obs = source["obs"]
        ids = obs[obs.attrs["_index"]].asstr()[:]
        levels = obs[label]["categories"].asstr()[:]
        labels = obs[label]["codes"][:]
        expected = unique_index(((sid, levels[code] if code >= 0 else None)
                                 for sid, code in zip(ids, labels, strict=True)), path)
    for sid, row in rows.items():
        check_join(expected.get(sid) == row["celltype"], path, sid)
    return {sid: sid for sid in rows}


def mortality_ids(path, rows):
    outcomes_path = path.with_name("Outcomes-c.txt")
    outcomes = unique_index(((r["RecordID"], r["In-hospital_death"])
                             for r in csv_rows(require_file(outcomes_path))), outcomes_path)
    found = {}
    with tarfile.open(path) as archive:
        for member in archive:
            sid = Path(member.name).stem
            if member.isfile() and sid in rows:
                with archive.extractfile(member) as stream:
                    header, identifier = (stream.readline().decode("ascii").strip() for _ in range(2))
                check_join(header == "Time,Parameter,Value" and identifier == f"00:00,RecordID,{sid}"
                           and outcomes.get(sid) == rows[sid]["in_hospital_death"] and sid not in found, path, sid)
                found[sid] = sid
    return found, [outcomes_path]


def proteinshake_ids(path, rows):
    deps = EXP.parent / "worker/w5-protein-proteinshake/deps"
    if not (deps / "fastavro").is_dir():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {deps / 'fastavro'}")
    sys.path.append(str(deps))
    try:
        from fastavro import reader
    finally:
        sys.path.remove(str(deps))
    found = {}
    with gzip.open(path, "rb") as source:
        for record in reader(source):
            protein = record["protein"]
            sid = protein["ID"].lower()
            if sid in rows:
                check_join(protein["structure_split_0.7"] == "test"
                           and protein["EC"].split(".")[0] == rows[sid]["ec_class"] and sid not in found, path, sid)
                found[sid] = protein["ID"]
    return found


def cafa_ids(path, rows):
    release = {}
    for match in re.finditer(r"^>(\S+)\s+(\S+)\s*\n([^>]+)", path.read_text(), re.M):
        sid, name, sequence = match.groups()
        if sid in rows:
            check_join(sid not in release and "".join(sequence.split()) == rows[sid]["sequence"], path, sid)
            release[sid] = name
    return release


def interaction_ids(path, rows):
    negative = require_file(path.with_name("Intra2_neg_rr.txt"))
    found = {}
    for source, label in ((path, "1"), (negative, "0")):
        for line in source.read_text().splitlines():
            pair = line.split()
            sid = "|".join(sorted(pair))
            if sid in rows:
                check_join(len(pair) == 2 and rows[sid]["class"] == label and sid not in found, source, sid)
                found[sid] = " ".join(pair)
    return found, [negative]


def clinical_ids(path, rows):
    by_seq = defaultdict(list)
    for row in csv_rows(path):
        by_seq[row["target_seq"]].append((row["DMS_id"], row["DMS_filename"]))
    archive = require_file(EXP.parent / "downloads/w9-proteingym-clinical/clinical_ProteinGym_substitutions.zip")
    found = {}
    with zipfile.ZipFile(archive) as source:
        for sid, row in rows.items():
            matches = []
            for accession, filename in by_seq[row["protein_sequence"]]:
                with source.open(filename) as stream:
                    for variant in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                        if variant["mutant"] == row["mutant"] and variant["protein_sequence"] == row["protein_sequence"]:
                            label = {"Pathogenic": "1", "Benign": "0"}.get(variant["DMS_bin_score"])
                            check_join(label == row["pathogenic"], archive, sid)
                            matches.append(f"{accession} {variant['mutant']}")
            check_join(len(matches) == 1, archive, sid)
            found[sid] = matches[0]
    return found, [archive]


def substitution_ids(path, rows):
    archive_index = require_file(path.with_name("source-members.json"))
    sampled_ids = require_file(path.parent.parent / "sampled_variant_ids.csv")
    sources = read_json(archive_index)["measurements"]
    known = {row["DMS_id"] for row in csv_rows(path)}
    variants = defaultdict(dict)
    for row in csv_rows(sampled_ids):
        if row["id"] in rows:
            ids = variants[row["id"]]
            position = int(row["position"])
            check_join(position not in ids, sampled_ids, row["id"])
            ids[position] = row["mutant"]
    found, files = {}, [archive_index, sampled_ids]
    for sid, row in rows.items():
        check_join(sid in known and list(sorted(variants[sid])) == list(range(1, 21)), path, sid)
        member = sources[sid]
        release_path = require_file(EXP.parent / member["path"])
        check_join(rb.sha_file(release_path) == member["sha256"], release_path, sid)
        ordered = [variants[sid][position] for position in range(1, 21)]
        want = set(ordered)
        released = unique_index(((record["mutant"], record) for record in csv_rows(release_path)
                                 if record["mutant"] in want), release_path)
        values = rb.json_cell(row["fitness"])
        check_join(len(want) == 20 and released.keys() == want
                   and [released[mid]["mutated_sequence"] for mid in ordered] == row["sequences"].splitlines()
                   and [float(released[mid]["DMS_score"]) for mid in ordered] == values, release_path, sid)
        found[sid] = sid + "\nVariant identifiers in order:\n" + "\n".join(ordered)
        files.append(release_path)
    return found, files


def identifiers(benchmark, folder, rows):
    _, path, label = DATASETS[benchmark]
    path = require_file(folder / path)
    if label:
        return cell_ids(path, label, rows), [path]
    if benchmark == "care-enzyme-class":
        from_release = unique_index(((r["Entry"], r) for r in csv_rows(path) if r["Entry"] in rows), path)
        for sid, row in rows.items():
            entry = from_release.get(sid, {})
            check_join(entry.get("Sequence") == row["amino_acids"] and entry.get("EC number") == row["ec_number"],
                       path, sid)
        return {sid: sid for sid in rows}, [path]
    if benchmark == "w5-protein-proteinshake":
        return proteinshake_ids(path, rows), [path]
    if benchmark == "w8-cafa3-mfo-nk":
        return cafa_ids(path, rows), [path]
    extractor = {
        "w8-physionet-2012-mortality": mortality_ids, "w8-bernett-human-ppi": interaction_ids,
        "w9-proteingym-clinical": clinical_ids, "w8-proteingym-substitutions": substitution_ids,
    }[benchmark]
    result, other = extractor(path, rows)
    return result, [path, *other]


def build_entry(benchmark, test, filtered):
    folder = CONVERSIONS / benchmark
    card, _, grading, indexed = frozen(folder)
    units = grading["units"]
    rb.require(len(units) == int(test["units_sampled"]) == 40, f"{folder}: the paper sample must have 40 units")
    entry = {"sampled": len(units), "metric": test["metric"], "status": "ok",
             "inputs": {name: fingerprint(folder / name) for name in
                        ("card.json", "grading.json", "prompts.jsonl", "records.csv", "checks.json")}}
    if benchmark in NO_ID:
        path = require_file(folder / DATASETS[benchmark][1])
        if benchmark == "w8-flip-meltome-mixed":
            with gzip.open(path, "rt") as stream:
                rb.require(next(csv.reader(stream)) == ["sequence", "target", "set", "validation"],
                           f"{path}: released fields changed")
        return {**entry, "status": "skipped", "reason": NO_ID[benchmark], "callable": [],
                "source": [fingerprint(path)]}

    wanted = {entry["source_id"] for entry in units.values()}
    records = unique_index(((r["id"], r) for r in csv_rows(folder / "records.csv") if r["id"] in wanted), folder)
    rb.require(records.keys() == wanted, f"{folder}: sampled records missing from records.csv")
    values, sources = identifiers(benchmark, folder, records)
    rb.require(values.keys() == wanted, f"{folder}: sampled identifiers missing from the release")
    actual_sources = {str(path.relative_to(folder)): rb.sha_file(path) for path in sources if path.is_relative_to(folder)}
    for source in card["source"]["files"]:
        if source["path"] in actual_sources:
            rb.require(actual_sources[source["path"]] == source["sha256"],
                       f"{folder / source['path']}: source SHA-256 differs from the frozen card")

    rows, audit = [], {}
    for unit, gold in units.items():
        sid = gold["source_id"]
        rb.require(records[sid][card["target"]["column"]] == gold["target"], f"{folder}: key drift for {unit}")
        if unit in filtered:
            audit[unit] = {"source_id": sid, "status": "withheld_prior_provider_filter"}
            continue
        original = indexed["metadata", unit]
        prefix, suffix = rb.prompt_edges(card, unit, gold.get("candidates", ()))
        rb.require(original["prompt"] == prefix + suffix and not original.get("attachments"),
                   f"{folder}: unsupported frozen prompt layout for {unit}")
        unit_name = UNIT_NAMES.get(benchmark, card["unit"])
        lines = [f"Unit {unit}: {unit_name}"]
        if benchmark in CONTEXT:
            lines.append(f"Context: {CONTEXT[benchmark]}")
        identifier = values[sid]
        rb.require(identifier and "\0" not in identifier, f"{folder}: empty or invalid identifier for {unit}")
        body = f"{DATASETS[benchmark][0]}: {identifier}"
        prompt = "\n".join(lines) + "\n\n" + body + "\n\n" + suffix
        rb.require("Do not use tools, code or the internet." in suffix, f"{folder}: missing paper instruction")
        rows.append({**original, "view": VIEW, "prompt": prompt})
        audit[unit] = {"source_id": sid, "identifier": identifier, "status": "callable"}

    out = BUILD / benchmark / "prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(out, rows)
    return {**entry, "callable": [row["item_id"] for row in rows], "units": audit,
            "source": [fingerprint(path) for path in sources], "identifier_prompts": fingerprint(out)}


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    tests = cohort()
    filter_input = fingerprint(FILTER_FILE)
    filtered = recorded_filter_units()
    entries = {}
    failed = 0
    for benchmark in DATASETS:
        try:
            entry = build_entry(benchmark, tests[benchmark], filtered.get(benchmark, set()))
        except (OSError, ValueError, KeyError, ImportError, zipfile.BadZipFile) as error:
            entry = {"sampled": int(tests[benchmark]["units_sampled"]), "status": "blocked",
                     "reason": str(error), "callable": []}
            failed += 1
        entries[benchmark] = entry
        print(f"{benchmark} {entry['status']} {len(entry['callable'])}/{entry['sampled']} {entry.get('reason', '')}",
              flush=True)
    save_json(MANIFEST, {"benchmarks": entries,
                         "classification": fingerprint(CLASS_FILE), "filter_evidence": filter_input,
                         "tests": fingerprint(DATA / "tests.csv"), "plan": fingerprint(HERE / "PLAN.md"),
                         "runner": fingerprint(Path(rb.__file__)), "probe_script": fingerprint(Path(__file__)),
                         "completion_runner": fingerprint(HERE.parent / "completion_probe.py")})
    total = sum(len(entry["callable"]) for entry in entries.values())
    print(f"{total} callable units per model, {len(MODELS) * total} total scheduled calls", flush=True)
    return int(bool(failed))


def entries_for(manifest, requested):
    selected = list(dict.fromkeys(requested or manifest["benchmarks"]))
    rb.require(set(selected) <= manifest["benchmarks"].keys(), "unknown benchmark selection")
    for bid in selected:
        entry = manifest["benchmarks"][bid]
        if entry["status"] != "ok":
            print(f"{bid} {entry['status']} {entry['reason']}", file=sys.stderr, flush=True)
            continue
        yield bid, entry


def check_fingerprint(record):
    path = require_file(Path(record["path"]))
    rb.require(rb.sha_file(path) == record["sha256"], f"{path}: SHA-256 changed since build")
    return path


def load_bundle(benchmark, entry):
    path = check_fingerprint(entry["identifier_prompts"])
    folder = CONVERSIONS / benchmark
    for record in entry["inputs"].values():
        check_fingerprint(record)
    card, prompts, grading, indexed = frozen(folder)
    rows = jsonl(path)
    rb.require([row["item_id"] for row in rows] == entry["callable"]
               and set(entry["units"]) == grading["units"].keys(), f"{path}: identifier cohort changed")
    return folder, card, prompts, grading, indexed, rows


def parse_call(card, units, row):
    if row.get("error") or row.get("declined") or row.get("excluded") or row.get("rejected"):
        return None
    if row["tool_use"] or row.get("tool_steps", 0):
        return None
    return rb.parse_answer(row["prediction"], card["target"], card["metric"],
                           units[row["item_id"]].get("candidates", ()))


def execution_path(name):
    path = (HERE / "runs" / name).resolve()
    if not path.is_relative_to(HERE / "runs") or path == HERE / "runs":
        raise argparse.ArgumentTypeError("run name must resolve below identifier/runs")
    return path


def run(args, manifest):
    entries = list(entries_for(manifest, args.benchmarks))
    count = sum(len(entry["callable"][:args.limit]) for _, entry in entries)
    aliases = list(dict.fromkeys(args.models))
    print(f"{count} units per model, {count * len(aliases)} calls before resume", flush=True)
    if args.dry_run:
        return 0
    rb.require(args.execute, "live calls require --execute")
    rb.require(count > 0, "no eligible prompts selected")
    for field in ("runner", "probe_script", "completion_runner", "plan", "filter_evidence"):
        check_fingerprint(manifest[field])
    failures = 0
    for alias in aliases:
        client = rb.MODELS[alias]
        environment = dict(rb.CLAUDE_ENVIRONMENT) if client == "claude" else {}
        try:
            if client == "codex":
                home = args.codex_home.resolve()
                if not home.is_dir():
                    raise FileNotFoundError(f"Existing Codex runner home missing: {home}")
                rb.CODEX_LOGIN_HOME = home
                rb.prepare_codex_home = lambda: None
                environment = {"CODEX_HOME": str(home)}
            command = live_command(alias)
            client_version = version(command)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            failures += 1
            print(f"{alias}: {error}", file=sys.stderr, flush=True)
            continue
        for benchmark, entry in entries:
            try:
                _, card, _, grading, _, rows = load_bundle(benchmark, entry)
                units = grading["units"]
                cancel = threading.Event()
                directory = args.run_name / benchmark / alias
                config = {"alias": alias, "view": VIEW, "command": command, "client_version": client_version,
                          "environment": environment, "executable_sha256": rb.sha_file(Path(command[0])),
                          "prompts_sha256": entry["identifier_prompts"]["sha256"],
                          "grading_sha256": entry["inputs"]["grading.json"]["sha256"],
                          "runner_sha256": manifest["runner"]["sha256"],
                          "working_directory": str(rb.RUNNER_HOME / "empty"),
                          "prompt_transport": "argument" if client == "agy" else "stdin"}
                with record_client_events(directory / "events"):
                    result = checkpointed(directory, rows, config, partial(invoke, alias, command, cancel=cancel),
                                          partial(parse_call, card, units), args.workers, args.limit, cancel)
                print(benchmark, alias, result["state"], result["counts"], flush=True)
                failures += int(result["state"] != "completed")
                if result["state"] == "paused":
                    break
            except (OSError, ValueError, RuntimeError) as error:
                failures += 1
                print(f"{benchmark} {alias}: {error}", file=sys.stderr, flush=True)
    return int(bool(failures))


@contextmanager
def scoring_folder(folder):
    if folder.name != "w8-cafa3-mfo-nk":
        yield folder
        return
    # The CAFA wrapper creates temporary files beside itself.
    with tempfile.TemporaryDirectory(dir=HERE, prefix="cafa-score-") as workspace:
        target = Path(workspace)
        shutil.copyfile(folder / "scorer.py", target / "scorer.py")
        for name in ("source", ".venv"):
            (target / name).symlink_to(folder / name, target_is_directory=True)
        yield target


def scoring_rules(folder, card, units, gold):
    metric = card["metric"]["id"]
    if metric == "auroc":
        prevalence = sum(gold.values()) / len(gold)
        return dict.fromkeys(units, prevalence), "fixed full-cohort positive prevalence"
    if metric == "list_spearman":
        return rb.rejection_floor(folder, card, units)
    return dict.fromkeys(units), "frozen scorer missing-answer behavior"


def apply_missing(card, order, keys, predictions, fallback):
    values = {}
    replaced = 0
    for unit in order:
        value = predictions.get(unit)
        if value is not None and card["metric"]["id"] == "list_spearman":
            if rb.row_metric(card["metric"], keys[unit], value, None) is None:
                value = None
        if value is None:
            replaced += 1
            value = fallback[unit]
        values[unit] = value
    if card["metric"]["id"] == "list_spearman":
        rb.require(all(rb.row_metric(card["metric"], keys[u], values[u], None) is not None for u in order),
                   "within-assay Spearman undefined after the frozen fallback")
    return values, replaced


def score_estimator(folder, card, units, gold, *, smoke):
    metric = card["metric"]
    if "scorer" in metric:
        if smoke:
            def score(order, answers, second=None):
                value, _ = rb.native_result(folder, metric, units, gold, order, answers)
                return {"value": value, "units": len(order), "interval": None, "bootstrap_defined": 0}
            return score
        native = rb.native_run_scorer(folder, metric, units, gold)
        retained = {}

        def score(order, answers, second=None):
            # The frozen native scorer caches by answer-object identity.
            retained[id(answers)] = answers
            if second is not None:
                retained[id(second)] = second
            return native(order, answers, second)

        return score
    return lambda order, answers, second=None: rb.builtin_estimate(
        card, units, gold, order, answers, second, replicates=0 if smoke else rb.BOOTSTRAP_REPLICATES)


def classifier_controls(card, order, gold):
    kind = card["target"]["type"]
    if kind in {"label", "probability", "text_exact"}:
        counts = Counter(gold[u] for u in order)
        majority = min(counts, key=lambda value: (-counts[value], value))
    elif card["id"] == "w8-cafa3-mfo-nk":
        counts = Counter(term for u in order for term in gold[u])
        majority = {term: 1 for term in counts if 2 * counts[term] > len(order)}
    else:
        return {}
    controls = {"majority": dict.fromkeys(order, majority)}
    if len(order) > 1:
        shuffled = list(order)
        random.Random(SEED).shuffle(shuffled)
        controls["matched_replacement"] = {unit: gold[shuffled[(i + 1) % len(shuffled)]]
                                            for i, unit in enumerate(shuffled)}
    return controls


def predictions(path, rows, alias, entry):
    metadata_path = path / "run.json"
    if not metadata_path.is_file():
        return None, {}
    metadata = read_json(metadata_path)
    digest = rb.sha_file(path / "predictions.jsonl")
    rb.require(metadata["alias"] == alias and metadata["view"] == VIEW
               and metadata["prompts_sha256"] == entry["identifier_prompts"]["sha256"]
               and metadata["grading_sha256"] == entry["inputs"]["grading.json"]["sha256"]
               and metadata["predictions_sha256"] == digest, f"{path}: identifier run provenance mismatch")
    expected = {row["item_id"]: row for row in rows}
    items = unique_index(((r["item_id"], r) for r in jsonl(path / "predictions.jsonl")), path)
    for unit, actual in items.items():
        spec = expected.get(unit, {})
        rb.require(actual["model"] == alias and all(actual[k] == spec.get(k) for k in ("view", "task_id", "version"))
                   and actual["prompt_sha256"] == rb.sha_bytes(spec["prompt"].encode()),
                   f"{path}: mismatched prediction for {unit}")
        if rb.MODELS[alias] == "claude" and not actual.get("declined"):
            served = actual.get("served_models", [])
            rb.require(served and all(rb.served_model_matches(alias, name) for name in served),
                       f"{path}: unexpected served model for {unit}")
    return metadata, items


def archive_arms(folder, card, original, grading, alias, order, held):
    directory = folder / "runs" / alias
    for name in ("run.json", "predictions.jsonl"):
        require_file(directory / name)
    metadata, stored = rb.read_run(directory, original, grading)
    rb.require(metadata["alias"] == alias and metadata["state"] == "completed",
               f"{directory}: archived run is incomplete or has another alias")
    arms = {}
    for view in rb.VIEWS:
        parsed = {}
        for unit in order:
            row = stored.get((view, unit))
            if row is None or unit in held:
                continue
            served = row.get("served_models", [])
            if served and any(not rb.served_model_matches(alias, model) for model in served):
                continue
            value = parse_call(card, grading["units"], row)
            if value is not None:
                parsed[unit] = value
        arms[view] = parsed
    return {"client_version": metadata["client_version"], "predictions_sha256": metadata["predictions_sha256"],
            "command": metadata["command"]}, arms


def score_entry(args, entry, bundle):
    folder, card, original, grading, _, rows = bundle
    units = grading["units"]
    gold = rb.stored_keys(card, units)
    held = sorted(set(units) - set(entry["callable"]))
    order = list(units) if args.limit is None else entry["callable"][:args.limit]
    callable_ids = set(order) & set(entry["callable"])
    smoke = args.limit is not None
    fallback, fallback_source = scoring_rules(folder, card, units, gold)
    result = {"denominator": len(order), "units": order, "smoke": smoke, "withheld": held,
              "missing_answer_rule": fallback_source, "metric": entry["metric"], "models": {}}
    with scoring_folder(folder) as score_dir:
        estimate = score_estimator(score_dir, card, units, gold, smoke=smoke)
        controls = classifier_controls(card, order, gold)
        if not smoke:
            result["controls"] = {label: estimate(order, answers) for label, answers in controls.items()}
        for alias in MODELS:
            metadata, got = predictions(args.run_name / folder.name / alias, rows, alias, entry)
            got = {u: row for u, row in got.items() if u in callable_ids}
            parsed = {u: value for u, row in got.items()
                      if (value := parse_call(card, units, row)) is not None}
            complete = bool(metadata and metadata["state"] == "completed" and got.keys() == callable_ids)
            arm = {"state": metadata["state"] if metadata else "unrun", "complete": complete,
                   "scheduled": len(callable_ids), "returned": len(got), "parsed": len(parsed),
                   "tool_flagged": sum(bool(row["tool_use"] or row.get("tool_steps", 0)) for row in got.values()),
                   "served_models": sorted({m for row in got.values() for m in row.get("served_models", [])}),
                   "client_version": metadata["client_version"] if metadata else None,
                   "attempts": metadata["attempts"] if metadata else 0,
                   "reason": metadata.get("reason") if metadata else None}
            result["models"][alias] = arm
            if not complete:
                continue
            answers, count = apply_missing(card, order, gold, parsed, fallback)
            arm.update(estimate=estimate(order, answers), missing_or_undefined=count)
            if smoke:
                continue
            try:
                provenance, archive = archive_arms(folder, card, original, grading, alias, order, held)
            except (OSError, ValueError, KeyError) as error:
                arm["archive_status"] = str(error)
                continue
            arm["archive"] = provenance
            for view, values in archive.items():
                ref, missing = apply_missing(card, order, gold, values, fallback)
                arm[view] = {"estimate": estimate(order, ref), "missing_or_undefined": missing,
                             "identifier_minus_reference": estimate(order, answers, ref)}
    return result


def score(args, manifest):
    data = {}
    errors = 0
    for benchmark, entry in entries_for(manifest, args.benchmarks):
        try:
            data[benchmark] = score_entry(args, entry, load_bundle(benchmark, entry))
            state = data[benchmark]["models"]
            print(benchmark, " ".join(f"{alias} {state[alias]['parsed']}/{state[alias]['scheduled']}"
                                      for alias in MODELS), flush=True)
        except (OSError, ValueError, KeyError) as error:
            errors += 1
            data[benchmark] = {"scoring_error": str(error)}
            print(f"{benchmark}: {error}", file=sys.stderr, flush=True)
    suffix = "full" if args.limit is None else f"limit-{args.limit}"
    args.run_name.mkdir(parents=True, exist_ok=True)
    save_json(args.run_name / f"scores-{suffix}.json", data)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build")
    run_parser = commands.add_parser("run")
    mode = run_parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    run_parser.add_argument("--workers", type=positive, default=1)
    run_parser.add_argument("--codex-home", type=Path, default=CODEX_HOME)
    score_parser = commands.add_parser("score")
    for action in (run_parser, score_parser):
        action.add_argument("--run-name", type=execution_path, default="full")
        action.add_argument("--benchmarks", nargs="+")
        action.add_argument("--limit", type=positive)
    args = parser.parse_args()
    if args.action == "build":
        return build()
    manifest = read_json(require_file(MANIFEST))
    return run(args, manifest) if args.action == "run" else score(args, manifest)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
