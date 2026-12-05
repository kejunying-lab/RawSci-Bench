#!/usr/bin/env python3
"""Prepare a paired Fable effort comparison on the frozen record-only prompts."""

import argparse
from collections import Counter
from functools import partial
import os
import random
import statistics
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
import zipfile

sys.dont_write_bytecode = True
from completion_probe import (
    CONVERSIONS, DATA, EXP, HERE, PAPER, SEED, checkpointed, csv_rows, invoke, jsonl,
    live_command, positive, rb, read_json, recorded_filter_units, save_json, save_jsonl, version,
)

OUTPUT = HERE / "effort"
ALIAS = "claude-fable-5-2"
LEVELS = ("low", "max")
PAPER_VERSION = "2.1.332 (Claude Code)"
SUPPLEMENT = PAPER / "manuscript/v2_2026-11-29/build/RawSci-Bench_supplementary_tables.xlsx"


def supplement_generation():
    if not SUPPLEMENT.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {SUPPLEMENT}")
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(SUPPLEMENT) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = next(s for s in workbook.findall(".//m:sheet", ns) if s.get("name") == "S8 generations")
        xml = ET.fromstring(archive.read(f"xl/worksheets/sheet{sheet.get('sheetId')}.xml"))
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ["".join(n.itertext()) for n in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
    result = set()
    for row in xml.findall(".//m:row", ns):
        values = {}
        for cell in row.findall("m:c", ns):
            text = "".join(cell.itertext())
            if cell.get("t") == "s":
                text = shared[int(text)]
            values[cell.attrib["r"].rstrip("0123456789")] = text
        if values.get("A") == "pairs_strict" and values.get("B") == "generation":
            result.add(values["D"])
    return result


def selection():
    rows = csv_rows(DATA / "standing.csv")
    models = {r["model"] for r in rows if r["condition"] == "record"}
    rb.require(len(models) == 7, "standing.csv does not contain seven record-view models")
    winners = {r["test"] for r in rows if r["condition"] == "record" and r["share"]
               and r["n_published"] and float(r["n_published"]) > 0 and float(r["share"]) == 1}
    pairs = read_json(EXP / "pairs.json")["pairs"]["generation"]
    generated = {name for group in pairs.values() for name in group}
    strict = {r["test"] for r in csv_rows(DATA / "pairs_strict.csv") if r["comparison"] == "generation"}
    rb.require(len(winners) == len(strict) == 14, "source cohort counts are not 14 and 14")
    rb.require(generated == strict == supplement_generation(), "generation evidence disagrees about cohort membership")
    return winners, generated


def source_bundle(benchmark):
    folder = CONVERSIONS / benchmark
    card, prompts, grading, checks = rb.verified_conversion(folder)
    original = read_json(folder / "runs" / ALIAS / "run.json")
    command = rb.model_command(ALIAS, track=card.get("track", "direct"),
                               images=any(row.get("attachments") for row in prompts))
    rb.require(original["command"] == command and original["client_version"] == PAPER_VERSION
               and original.get("client_environment", rb.CLAUDE_ENVIRONMENT) == rb.CLAUDE_ENVIRONMENT
               and original["prompts_sha256"] == checks["prompts_sha256"]
               and original["grading_sha256"] == checks["grading_sha256"],
               f"{folder}: Fable command, client, prompt or grading differs from the paper run")
    return folder, card, prompts, grading["units"], original


def prepare():
    winners, generated = selection()
    affected = recorded_filter_units()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    entries = {}
    for benchmark in sorted(winners | generated):
        sources = [name for name, group in (("standing", winners), ("generation", generated)) if benchmark in group]
        try:
            folder, card, prompts, units, original = source_bundle(benchmark)
            records = [row for row in prompts if row["view"] == "record"]
            rb.require(len(records) == len(units) and {row["item_id"] for row in records} == units.keys(),
                       f"{folder}: record prompts do not cover the sampled units")
            withheld = sorted(affected.get(benchmark, set()) & units.keys())
            selected = [row for row in records if row["item_id"] not in withheld]
            target = OUTPUT / benchmark
            target.mkdir(exist_ok=True)
            path = target / "prompts.jsonl"
            save_jsonl(path, records)
            entries[benchmark] = {
                "selection": sources, "sampled": len(records), "callable": len(selected),
                "withheld_filter_units": withheld, "unit_order": [row["item_id"] for row in selected],
                "paper_metric": card["metric"]["id"], "direction": card["metric"]["direction"],
                "client_command": original["command"], "client_version": original["client_version"],
                "prompt_transport": original["prompt_transport"], "prompts_sha256": rb.sha_file(path),
                "paper_prompts_sha256": original["prompts_sha256"], "grading_sha256": original["grading_sha256"],
            }
        except (OSError, ValueError, KeyError) as exc:
            entries[benchmark] = {"selection": sources, "error": str(exc), "callable": 0}
            print(f"{benchmark}: {exc}", file=sys.stderr)
    total = sum(e["callable"] for e in entries.values())
    result = {"model": ALIAS, "levels": list(LEVELS), "paper_version": PAPER_VERSION,
              "standing_count": len(winners), "generation_count": len(generated),
              "overlap": sorted(winners & generated), "benchmarks": entries, "calls_per_level": total,
              "full_calls": total * len(LEVELS)}
    save_json(OUTPUT / "manifest.json", result)
    print(f"Effort: {len(entries)} benchmarks; {total} calls per level; {result['full_calls']} total calls")
    return result


def load_entry(benchmark, entry):
    folder = CONVERSIONS / benchmark
    path = OUTPUT / benchmark / "prompts.jsonl"
    grade = folder / "grading.json"
    rb.require(rb.sha_file(path) == entry["prompts_sha256"] and
               rb.sha_file(grade) == entry["grading_sha256"], f"{folder}: mismatched source fingerprints")
    allowed = set(entry["unit_order"])
    rows = [row for row in jsonl(path) if row["item_id"] in allowed]
    return folder, read_json(folder / "card.json"), rows, read_json(grade)["units"]


def parse_call(card, units, row):
    if (row.get("error") or row["tool_use"] or row.get("declined") or not row.get("served_models")
            or not isinstance(row["prediction"], str)):
        return None
    return rb.parse_prediction(row, card["target"], card["metric"], units[row["item_id"]].get("candidates", ()))


def enforce_effort_stderr(*args, **kwargs):
    """Use the frozen transport and stop a run if Claude reports an effort override."""
    code, stdout, stderr = _frozen_run_client(*args, **kwargs)
    for line in stderr.splitlines():
        message = line.lower()
        if "effort" in message and any(term in message for term in ("capped", "ignored", "unsupported", "instead", "clamp", "overrid")):
            raise rb.BenchError("Claude Code reported an effort override or limit")
    return code, stdout, stderr


_frozen_run_client = rb.run_client


def execute(args, manifest):
    rb.require(args.execute, "live effort calls require --execute after coordinator review")
    rb.require(not os.environ.get("CLAUDE_CODE_EFFORT_LEVEL"), "CLAUDE_CODE_EFFORT_LEVEL would override the effort comparison")
    rb.require(not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"),
               "credential environment selects an API route; the paper used a subscription")
    os.environ.setdefault("RAWBENCH_DIRECT_TIMEOUT", "21600")
    rb.run_client = enforce_effort_stderr
    try:
        client_version = version(live_command(ALIAS))
        rb.require(client_version == PAPER_VERSION, f"paper used {PAPER_VERSION}; found {client_version}")
        status = 0
        for benchmark, entry in manifest["benchmarks"].items():
            if benchmark not in args.benchmarks or not entry["callable"]:
                continue
            folder, card, rows, units = load_entry(benchmark, entry)
            for level in dict.fromkeys(args.levels):
                command = [*live_command(ALIAS, command=entry["client_command"]), "--effort", level]
                config = {"alias": ALIAS, "view": "record", "level": level, "command": command,
                          "paper_command": entry["client_command"], "client_version": client_version,
                          "client_environment": dict(rb.CLAUDE_ENVIRONMENT),
                          "prompt_transport": entry["prompt_transport"], "eligible_units": entry["unit_order"],
                          "prompts_sha256": entry["prompts_sha256"], "grading_sha256": entry["grading_sha256"]}
                cancel = threading.Event()
                directory = OUTPUT / benchmark / f"{ALIAS}@{level}"
                result = checkpointed(directory, rows, config,
                                      partial(invoke, ALIAS, command, cancel=cancel, conversion=folder,
                                              track=card.get("track", "direct"), target=card["target"]),
                                      partial(parse_call, card, units), args.workers, args.limit, cancel)
                print(benchmark, level, result["state"], result["counts"])
                status |= int(result["state"] != "completed")
        return status
    finally:
        rb.run_client = _frozen_run_client


def scorer(folder, card, units, gold):
    metric = card["metric"]
    if "scorer" in metric:
        return rb.native_run_scorer(folder, metric, units, gold)

    def run(items, first, second=None):
        return rb.builtin_estimate(card, units, gold, items, first, second)

    return run


def scoring_controls(folder, card, units, gold):
    """Use one deterministic fallback and control set for all conditions."""
    metric, target, bars = card["metric"], card["target"], card["bars"]
    kind = target["type"]
    labels = kind in {"label", "probability"} or card["id"] == "care-enzyme-class"
    ordered = list(units)
    mode = None
    if labels:
        counts = Counter(gold.values())
        mode = min(counts, key=lambda x: (-counts[x], str(x)))
    floor = None
    if (bars["floor"] or {}).get("answers"):
        try:
            floor, _ = rb.rejection_floor(folder, card, units)
        except (ValueError, OSError, KeyError):
            # Report the reproducible fallback explicitly if the frozen card cannot produce a per-unit answer.
            floor = None
    majority = dict.fromkeys(units, float(mode) if kind == "probability" else mode) if labels else None
    source = "frozen per-unit floor" if floor and all(v is not None for v in floor.values()) else None
    if source is None:
        records = {row["id"]: row for row in csv_rows(folder / "records.csv")}
        if majority is not None:
            floor, source = majority, "majority key of the fixed evaluation cohort"
            if kind == "probability":
                floor = dict.fromkeys(units, statistics.fmean(gold.values()))
                source = "constant positive prevalence of the fixed evaluation cohort"
        elif card["id"] == "monash-m1-yearly":
            floor = {u: [statistics.fmean(map(float, records[units[u]["source_id"]]["history"].split(",")))]
                        * target["length"] for u in units}
            source = "historical mean of each observed series"
        elif card["id"] == "g4-german-covid-nowcast":
            floor = {u: [float(records[units[u]["source_id"]][f'reported_{records[units[u]["source_id"]]["days_back"]}'])]
                        * target["length"] for u in units}
            source = "observed preliminary count for the target day"
        elif metric["id"] == "mae":
            floor, source = dict.fromkeys(units, statistics.median(gold.values())), "fixed cohort target median"
        else:
            floor, source = dict.fromkeys(units), "frozen scorer missing-answer behavior"
    match = []
    replaced = [gold[u] for u in ordered]
    random.Random(SEED).shuffle(replaced)
    replacement = dict(zip(ordered, replaced, strict=True))
    if labels:
        match = [("majority", majority), ("matched_replacement", replacement)]
    elif card["id"] == "w3-pathmnist":
        counts = Counter(tuple(v) for v in gold.values())
        top = min(counts, key=lambda x: (-counts[x], x.index(1)))
        match = [("majority", dict.fromkeys(units, list(top))), ("matched_replacement", replacement)]
    elif card["id"] == "w3-geo-bench-bigearthnet":
        counts = Counter(label for labels_per_unit in gold.values() for label in labels_per_unit)
        top = sorted(label for label, count in counts.items() if 2 * count > len(units))
        match = [("majority", dict.fromkeys(units, top)), ("matched_replacement", replacement)]
    elif card["id"] == "w8-cafa3-mfo-nk":
        counts = Counter(label for labels_per_unit in gold.values() for label in labels_per_unit)
        top = {label: 1 for label, count in counts.items() if 2 * count > len(units)}
        match = [("majority", dict.fromkeys(units, top)), ("matched_replacement", replacement)]
    return floor, source, match


def checked_predictions(benchmark, level, rows, entry):
    directory = OUTPUT / benchmark / f"{ALIAS}@{level}"
    path = directory / "run.json"
    if not path.exists():
        return {}, None
    meta = read_json(path)
    path = directory / "predictions.jsonl"
    expected = {row["item_id"]: row for row in rows}
    rb.require(meta["prompts_sha256"] == entry["prompts_sha256"]
               and meta["grading_sha256"] == entry["grading_sha256"]
               and meta["predictions_sha256"] == rb.sha_file(path)
               and meta["level"] == level and meta["alias"] == ALIAS
               and meta["client_version"] == PAPER_VERSION, f"{path}: fingerprint mismatch")
    found = {}
    for row in jsonl(path):
        item_id = row["item_id"]
        rb.require(item_id not in found and row["model"] == ALIAS and row["view"] == "record"
                   and row["prompt_sha256"] == rb.sha_bytes(expected[item_id]["prompt"].encode()),
                   f"{path}: prediction identity mismatch for {item_id}")
        found[item_id] = row
    return found, meta


def score(manifest, selected_benchmarks):
    results = {}
    for benchmark in selected_benchmarks:
        entry = manifest["benchmarks"][benchmark]
        if not entry["callable"]:
            continue
        folder, card, rows, source_units = load_entry(benchmark, entry)
        callable_ids = [row["item_id"] for row in rows]
        units = dict(sorted(source_units.items()))
        ordered = list(units)
        gold = rb.stored_keys(card, units)
        conditions = {level: checked_predictions(benchmark, level, rows, entry) for level in LEVELS}
        if not any(meta for _, meta in conditions.values()):
            continue
        floor, floor_source, controls = scoring_controls(folder, card, units, gold)
        estimate = scorer(folder, card, units, gold)
        result = {"denominator": len(ordered), "benchmark_sampled": entry["sampled"],
                  "scheduled": len(callable_ids), "withheld": entry["withheld_filter_units"],
                  "floor_source": floor_source, "levels": {}}
        answers = {}
        for level, (predictions, meta) in conditions.items():
            parsed = {u: parse_call(card, units, predictions[u]) for u in ordered if u in predictions}
            valid = {u: answer for u, answer in parsed.items() if answer is not None}
            arm = {"state": meta["state"] if meta else "unrun", "submitted": len(predictions),
                   "parsed": len(valid), "abstentions": len(predictions) - len(valid)}
            if len(predictions) == len(callable_ids):
                answers[level] = {unit: valid.get(unit, floor[unit]) for unit in ordered}
                arm["estimate"] = estimate(ordered, answers[level])
            result["levels"][level] = arm
        if answers.keys() == set(LEVELS):
            result["controls"] = {label: estimate(ordered, data) for label, data in [("paper_or_replacement_floor", floor), *controls]}
            paired = estimate(ordered, answers["max"], answers["low"])
            if card["metric"]["direction"] == "lower" and paired["value"] is not None:
                paired["value"] *= -1
                if paired["interval"] is not None:
                    lo, hi = paired["interval"]
                    paired["interval"] = [-hi, -lo]
            result["max_minus_low_positive_is_better"] = paired
        results[benchmark] = result
    save_json(OUTPUT / "scores.json", results)
    print(f"{len(results)} effort benchmarks with stored predictions")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--score", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--benchmarks", nargs="+")
    parser.add_argument("--levels", choices=LEVELS, nargs="+", default=LEVELS)
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--workers", type=positive, default=1)
    args = parser.parse_args()
    manifest = prepare() if args.dry_run else read_json(OUTPUT / "manifest.json")
    args.benchmarks = list(dict.fromkeys(args.benchmarks or manifest["benchmarks"]))
    rb.require(set(args.benchmarks) <= manifest["benchmarks"].keys(), "unknown benchmark")
    if args.dry_run:
        selection_count = sum(min(manifest["benchmarks"][b]["callable"], args.limit or sys.maxsize)
                              for b in args.benchmarks)
        print(f"Effort selection: {selection_count} per level; {selection_count * len(set(args.levels))} total calls before resume")
    elif args.score:
        score(manifest, args.benchmarks)
    else:
        return execute(args, manifest)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
