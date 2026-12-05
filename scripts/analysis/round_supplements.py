"""Build round supplements from verified stored predictions and source tables."""

import csv
import fcntl
import hashlib
import importlib.util
import json
import os
import random
import sqlite3
import statistics
import subprocess
import sys
from argparse import Namespace
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from paper_suite import CASMI, EXPERIMENT, FROZEN, FRONTIER, NOWCAST, REPLACEMENTS, ROOT, ROUND, SPECIALISTS, W9, untested_reason
from replay_paper import load_tool, read, save

DATA = ROOT / "data"
PROBES = FROZEN / "reviewer_probes_2026-11-30"
PAIR_MODELS = ("claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon")
DEFAULT_EXTENDED_SNAPSHOT = W9 / "extended_at_start.json"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows, fields=None):
    path = DATA / name
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.with_suffix(".csv.new").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".csv.new").replace(path)
    print(f"{path.name}: {len(rows)} rows", flush=True)


def estimate_fields(estimate, prefix=""):
    lo, hi = estimate.get("interval") or (None, None)
    return {prefix + key: value for key, value in
            zip(("score", "lo", "hi", "scored_units"), (estimate.get("value"), lo, hi, estimate.get("units")), strict=True)}


def standing(score, values, direction):
    if score is None or not values:
        return None, "no comparison"
    count = sum(score >= v if direction == "higher" else score <= v for v in values)
    return count, ("all" if count == len(values) else "upper half" if 2 * count >= len(values)
                   else "lower half" if count else "none")


def extended(tests, standard, published, snapshot, archive, output):
    previous_work = os.environ.get("RAWBENCH_WORK")
    ext = load_module("w7_extended", Path(os.environ.get("RAWSCI_CODE", ROOT / "scripts")) / "workers/round_2026-12-03/w7/extended.py")
    ext.rb = load_tool(Path(os.environ.get("RAWSCI_TOOL", ROOT / "rawbench")) / "rawbench.py")
    ext.OUT = archive / "extended_500"
    original = ext.load_extension
    workspace = output / "extended_scoring"
    workspace.mkdir(exist_ok=True)
    score_home = ext.scorer_folder

    def work_folder(card, source, selected):
        previous = ext.OUT
        try:
            ext.OUT = workspace
            return score_home(card, EXPERIMENT / "conversions" / source.name, selected)
        finally:
            ext.OUT = previous

    ext.scorer_folder = work_folder
    rows, errors = [], []
    for location, digest in read(snapshot).items():
        path = archive / location
        test, model = path.parents[2].name, path.parent.name
        if test not in tests or (test, model) not in standard:
            continue
        try:
            bundle = original(test)
            _, source, card, prompts, grading, checks, *_ = bundle
            if read(path)["predictions_sha256"] != digest:
                raise ValueError("Archived predictions changed after the startup snapshot")
            command = ext.model_command(card, prompts, model)
            meta, predictions = ext.read_rows(path.parent, prompts, grading, command)
            units = grading["units"]
            group = {unit: row for (view, unit), row in predictions.items() if view == "record"}
            if set(group) != set(units):
                raise ValueError("Completed state does not contain all sampled units")
            selected = ext.selected_records(bundle)
            keys = ext.rb.stored_keys(card, units)
            for unit, row in group.items():
                if row.get("rejected") or row.get("declined"):
                    if (floor := ext.floor_answers(card, source, units, selected, keys)) is None:
                        raise ValueError("Declined call has no documented baseline value")
                    row.update(rejected=True, imputed_answer=floor[unit])
            if test == NOWCAST:
                import score_nowcast
                score_nowcast.rb = ext.rb
                floor = ext.floor_answers(card, source, units, selected, keys)
                accepted, _ = score_nowcast.complete_view(card, units, list(units), floor, group)
            else:
                _, accepted = ext.rb.scoring_answers(card, units, group)
            estimate = ext.scorer(card, work_folder(card, source, selected), units, keys, selected=selected)(accepted, accepted)
            main = standard[test, model]
            points = published.get(test, ())
            n40, level40 = standing(float(main["score"]), points, tests[test]["direction"])
            ne, levele = standing(estimate["value"], points, tests[test]["direction"])
            lo = main["exact_lo"] if main["exact_lo"] and main["lo"] == main["hi"] else main["lo"]
            hi = main["exact_hi"] if main["exact_hi"] and main["lo"] == main["hi"] else main["hi"]
            if estimate.get("interval") and estimate["interval"][0] == estimate["interval"][1]:
                if "accuracy" in tests[test]["metric"].lower() and estimate["value"] in (0, 1):
                    n = estimate["units"]
                    estimate["interval"] = [0, 1 - .025 ** (1 / n)] if estimate["value"] == 0 else [.025 ** (1 / n), 1]
            rows.append(dict(test=test, model=model, original_sampled=tests[test]["units_sampled"], original_scored=main["units"],
                             original_score=main["score"], original_lo=lo, original_hi=hi, extended_sampled=len(units),
                             **estimate_fields(estimate, "extended_"), specialists=len(points), original_matched=n40,
                             extended_matched=ne, original_level=level40, extended_level=levele,
                             level_changed=(level40 != levele), predictions_sha256=meta["predictions_sha256"]))
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            errors.append(dict(test=test, model=model, source=str(path), error=str(error)))
            print(f"{path}: {error}", file=sys.stderr, flush=True)
    if previous_work is None:
        os.environ.pop("RAWBENCH_WORK", None)
    else:
        os.environ["RAWBENCH_WORK"] = previous_work
    write_csv("extended_sample_sensitivity.csv", rows)
    save(output / "extended_errors.json", errors)
    return {"scored_by_model": dict(Counter(r["model"] for r in rows)), "errors": len(errors),
            "standing_changes": sum(r["level_changed"] for r in rows)}


def add_original_intervals(output=ROUND):
    """Use the W7 stratified bootstrap for the five missing original intervals."""
    path = DATA / "extended_sample_sensitivity.csv"
    rows = read_csv(path)
    if all(r.get("original_interval_method") for r in rows):
        return
    previous_work = os.environ.get("RAWBENCH_WORK")
    ext = load_module("w7_reference_interval", Path(os.environ.get("RAWSCI_CODE", ROOT / "scripts")) / "workers/round_2026-12-03/w7/extended.py")
    ext.rb = load_tool(Path(os.environ.get("RAWSCI_TOOL", ROOT / "rawbench")) / "rawbench.py")
    ext.OUT = output / "extended_original_scoring"
    ext.OUT.mkdir(exist_ok=True)
    for r in rows:
        if r["original_lo"]:
            r["original_interval_method"] = r.get("original_interval_method") or "Original analysis"
            continue
        folder = EXPERIMENT / "conversions" / r["test"]
        card, prompts, grading, _ = ext.rb.verified_conversion(folder)
        assert card["metric"]["scorer"]["bootstrap"] == 0 and card["split"]["strata"]
        units = grading["units"]
        source = {row["id"]: row for row in ext.rb.read_records(folder / "records.csv", card)}
        selected = [source[unit["source_id"]] for unit in units.values()]
        home = ext.scorer_folder(card, folder, selected)
        _, output = ext.rb.read_run(folder / "runs" / r["model"], prompts, grading)
        group = {unit: row for (view, unit), row in output.items() if view == "record"}
        _, accepted = ext.rb.scoring_answers(card, units, group)
        keys = ext.rb.stored_keys(card, units)
        estimate = ext.scorer(card, home, units, keys, selected=selected)(accepted, accepted)
        assert abs(estimate["value"] - float(r["original_score"])) < 1e-10, r["test"]
        r["original_lo"], r["original_hi"] = estimate["interval"]
        r["original_interval_method"] = "200 within-stratum replicates for sensitivity"
    write_csv(path.name, rows)
    if previous_work is None:
        os.environ.pop("RAWBENCH_WORK", None)
    else:
        os.environ["RAWBENCH_WORK"] = previous_work


def effort():
    directory = PROBES / "effort"
    manifest = read(directory / "manifest.json")
    counts = Counter()
    declined = Counter()
    both = 0
    for test, entry in manifest["benchmarks"].items():
        complete = []
        for level in manifest["levels"]:
            path = directory / test / f"claude-fable-5-2@{level}" / "run.json"
            if path.is_file() and read(path)["state"] == "completed":
                complete.append(level)
            attempts = path.with_name("predictions.jsonl.checkpoint.sqlite3")
            if attempts.is_file():
                declined[level] += sum(did_stop(row) for row in first_attempts(attempts).values())
        counts.update(complete)
        both += len(complete) == len(manifest["levels"])
    return {"planned": len(manifest["benchmarks"]), "complete_both": both,
            "complete_by_level": {level: counts[level] for level in manifest["levels"]},
            "declined_first_attempts": dict(declined)}


def probe_tables():
    sys.path.insert(0, str(Path(os.environ.get("RAWSCI_CODE", ROOT / "scripts")) / "reviewer_probes_2026-11-30"))
    import completion_probe

    completion_probe.save_json = lambda path, value: save(ROUND / "completion_scores.json", value)
    completion = completion_probe.score()
    rows = []
    for probe, models in completion["probes"].items():
        for model, entry in models.items():
            controls = {key: value for key, value in entry.items() if key in
                        {"matched_replacement", "dominant_prefix_symbol", "last_observation"}}
            for metric, value in entry["metrics"].items():
                rows.append({"probe": probe, "model": model, "metric": metric,
                             "score": value if entry["complete"] else None, "scheduled": entry["denominator"],
                             "submitted": entry["submitted"], "parsed": entry["parsed"], "complete": entry["complete"],
                             **{key: vals.get(metric) if entry["complete"] else None for key, vals in controls.items()}})
    for test, models in completion["paired_series"].items():
        for model, result in models.items():
            rows.append(dict(probe=test, model=model, metric="original minus rescaled exact value share",
                             score=result["original_minus_rescaled"], scheduled=result["units"],
                             submitted=result["units"], complete=True))
    write_csv("completion_probes.csv", rows)
    complete = sum(entry["complete"] for models in completion["probes"].values() for entry in models.values())
    pdb = [r for r in rows if r["probe"] == "sequence--w7-protein-post-contacts"]

    identifier = load_module("identifier_probe", Path(os.environ.get("RAWSCI_CODE", ROOT / "scripts")) / "reviewer_probes_2026-11-30/identifier/identifier_probe.py")
    identifier.HERE = ROUND
    args = Namespace(run_name=PROBES / "identifier/runs/full", limit=None, benchmarks=None)
    manifest = read(identifier.MANIFEST)
    identifier_scores, errors = {}, {}
    for test, entry in identifier.entries_for(manifest, None):
        try:
            identifier_scores[test] = identifier.score_entry(args, entry, identifier.load_bundle(test, entry))
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            errors[test] = str(error)
            print(f"{test}: {error}", file=sys.stderr)
    save(ROUND / "identifier_scores.json", {"benchmarks": identifier_scores, "errors": errors})
    rows = []
    for test, entry in identifier_scores.items():
        for alias, arm in entry["models"].items():
            rows.append(dict(test=test, model=alias, condition="identifier", complete=arm["complete"],
                             scheduled=arm["scheduled"], submitted=arm["returned"], parsed=arm["parsed"],
                             withheld=len(entry["withheld"]), **estimate_fields(arm.get("estimate", {}))))
            for view in ("record", "metadata"):
                if view in arm:
                    rows.append(dict(test=test, model=alias, condition=view, complete=True, scheduled=entry["denominator"],
                                     **estimate_fields(arm[view]["estimate"]),
                                     **estimate_fields(arm[view]["identifier_minus_reference"], "identifier_minus_")))
        for control, estimate in entry.get("controls", {}).items():
            rows.append(dict(test=test, model="", condition=control, complete=True, scheduled=entry["denominator"],
                             **estimate_fields(estimate)))
    write_csv("identifier_only.csv", rows)
    return ({"complete_arms": complete, "probes": len(completion["probes"]), "post_cutoff_pdb": pdb,
             "paired_series_comparisons": sum(len(models) for models in completion["paired_series"].values())},
            {"complete_arms": sum(r["condition"] == "identifier" and r["complete"] for r in rows),
             "benchmarks": len(identifier_scores), "errors": errors})


def recall():
    folder = ROUND.parent / "w5"
    scan = read(folder / "scan_record.json")
    reviewed = read_csv(folder / "precision_review.csv")
    rows = [{"row_type": "automated call scan", **cell} for cell in scan["cells"]]
    labels = Counter(row["review_label"] for row in reviewed)
    rows += [{"row_type": "manual review of sampled flags", "review_label": k, "reviewed_flags": n}
             for k, n in sorted(labels.items())]
    write_csv("recall_cues.csv", rows)
    return {"benchmarks": len({r["benchmark"] for r in scan["cells"]}),
            "archived_calls": sum(r["calls"] for r in scan["cells"]),
            "flagged_calls": sum(r["flagged"] for r in scan["cells"]), "manual_review_labels": dict(labels),
            "manual_reviewed_flags": len(reviewed),
            "confirmed_textual_cues": sum(int(r["confirmed_textual_cue"]) for r in reviewed)}


def missing_runs(tests, standard):
    rows = []
    for test in tests:
        for model in FRONTIER:
            if (test, model) not in standard:
                reason = untested_reason(test, model)
                if not reason and "image" in tests[test]["channel"] and model.startswith("gemini-"):
                    reason = "The Gemini client accepts text only."
                rows.append(dict(test=test, model=model, status="not tested", reason=reason or "No completed record score."))
    write_csv("untested_runs.csv", rows)
    return dict(Counter(r["model"] for r in rows))


def climatology():
    module = ROOT / "checks/review_2026-11-29/workflow/scratch/neon-consequence/d_clim.py"
    proc = subprocess.run([sys.executable, "-B", str(module)], cwd=ROUND, capture_output=True, text=True, check=True)
    (ROUND / "climatology.log").write_text(proc.stdout)
    data = read(ROUND / "clim_w4-neon-prospective_W7.json")
    test = "w4-neon-prospective"
    units = read(FROZEN / "conversions" / test / "grading.json")["units"]
    if data.keys() != units.keys():
        raise ValueError(f"{test}: climatology does not cover the full original cohort")
    rows = read_csv(DATA / "strong_baselines.csv")
    score = statistics.fmean(data.values())
    rows = [r for r in rows if r["baseline"] != "day_of_year_climatology"]
    rows.append(dict(test=test, metric="crps", baseline="day_of_year_climatology", score=score, units=len(data)))
    write_csv("strong_baselines.csv", rows)
    return {"score": score, "units": len(data), "window_days_either_side": 7}


def matched_controls():
    pair = load_module("round_pairs", Path(os.environ.get("RAWSCI_CODE", ROOT / "scripts")) / "compare_pairs.py")
    path = DATA / "channel_controls.csv"
    rows = [r for r in read_csv(path) if r["control"] not in ("pancreas_matched", "casmi_matched")]
    pancreas = REPLACEMENTS["w6-scgpt-hpancreas"]
    comparisons = (
        (pancreas, "pancreas_matched", "All expressed genes with their measured values versus matched replacement values"),
        (CASMI, "casmi_matched", "Original spectrum versus a matched replacement spectrum"),
    )
    installed = []
    missing = []
    for test, name, description in comparisons:
        original = EXPERIMENT / "conversions" / test
        control = ROUND.parent / "w3/controls" / f"{test}-matched"
        first, replacement = pair.load(original), pair.load(control)
        assert first["units"] == replacement["units"], test
        card, units = first["card"], first["units"]
        keys = pair.rb.stored_keys(card, units)
        for model in FRONTIER:
            if untested_reason(test, model):
                continue
            a = pair.answers(replacement, control / "runs" / model, "record")
            b = pair.answers(first, original / "runs" / model, "record")
            if a is None or b is None:
                missing.append(str(control / "runs" / model))
                continue
            est = pair.difference(first, a, b)
            if est:
                installed.append(dict(control=name, test=test, description=description, model=model,
                                      metric=card["metric"]["name"], direction=card["metric"]["direction"],
                                      control_score=pair.rb.measured_bar(original, card, units, keys, a),
                                      full_score=pair.rb.measured_bar(original, card, units, keys, b),
                                      full_minus_control_better_pos=est["diff"], lo=est["lo"], hi=est["hi"],
                                      verdict=est["verdict"]))
    write_csv(path.name, rows + installed)
    return {"paired_rows": len(installed), "incomplete_control_runs": missing}


def paired_nowcast():
    import score_nowcast

    tool = load_tool(Path(os.environ.get("RAWSCI_TOOL", ROOT / "rawbench")) / "rawbench.py")
    score_nowcast.rb = tool
    folder = EXPERIMENT / "conversions" / NOWCAST
    card, prompts, grading, _ = tool.verified_conversion(folder)
    units, items, keys, baseline, matched_kit = score_nowcast.reference(folder, card, grading)
    source = read_csv(folder / "source/kit-national.csv")
    published_losses = {r["id"]: float(r["kit_published_wis"]) for r in source}
    kit = {unit: published_losses[units[unit]["source_id"]] for unit in items}
    assert len(kit) == 40
    full_kit = card["bars"]["specialist"]["score"]
    rows = [r for r in read_csv(DATA / "paired_specialist.csv") if r["test"] != NOWCAST]
    joined = []
    saved = read(folder / "scores.json")["models"]
    for model in FRONTIER:
        if model not in saved:
            continue
        _, predictions = tool.read_run(folder / "runs" / model, prompts, grading)
        records = {unit: row for (view, unit), row in predictions.items() if view == "record"}
        answers, _ = score_nowcast.complete_view(card, units, items, baseline, records)
        losses = {unit: tool.builtin_estimate(card, units, keys, [unit], answers, replicates=0)["value"] for unit in items}
        model_score = statistics.fmean(losses.values())
        assert abs(model_score - saved[model]["views"]["record"]["value"]) < 1e-10
        deltas = [kit[unit] - losses[unit] for unit in items]
        rng = random.Random(tool.BOOTSTRAP_SEED)
        draws = sorted(statistics.fmean(rng.choices(deltas, k=len(items))) for _ in range(tool.BOOTSTRAP_REPLICATES))
        lo, hi = (tool.percentile(draws, q) for q in (.025, .975))
        joined.append(dict(test=NOWCAST, specialist="KIT", published_full_split=full_kit,
                           specialist_on_sample=matched_kit, model=model, model_on_sample=model_score,
                           model_minus_spec_better_pos=statistics.fmean(deltas), lo=lo, hi=hi, units=len(items),
                           verdict="better" if lo > 0 else "worse" if hi < 0 else "no difference"))
    write_csv("paired_specialist.csv", rows + joined)
    return {"pairs": len(joined), "published_wis": full_kit, "sample_wis": matched_kit,
            "verdicts": dict(Counter(r["verdict"] for r in joined))}


def first_attempts(archive):
    first = {}
    with closing(sqlite3.connect(f"file:{archive}?mode=ro", uri=True)) as db:
        for (raw,) in db.execute("SELECT row_json FROM attempt ORDER BY number"):
            row = json.loads(raw)
            if not row.get("pause"):
                first.setdefault((row["view"], row["item_id"]), row)
    return first


def did_stop(row):
    return bool(row.get("declined")) or ("instead of" in str(row.get("error", ""))
                                         and "claude-opus-5" in row.get("served_models", ()))


def stopped_attempts(tests):
    rows = []
    archives = {
        root: (FROZEN / root).glob("*/runs/claude-*/predictions.jsonl.checkpoint.sqlite3")
        for root in ("conversions", "removed/conversions", "controls/conversions", "extended_500")
    }
    archives["before first-attempt restoration"] = (ROUND.parent / "record_declined_backup").glob(
        "*/claude-*/predictions.jsonl.checkpoint.sqlite3")
    archives["effort"] = (PROBES / "effort").glob("*/claude-*/predictions.jsonl.checkpoint.sqlite3")
    archives["completion"] = (PROBES / "completion").glob("*/claude-*/predictions.jsonl.checkpoint.sqlite3")
    archives["identifier"] = (PROBES / "identifier/runs/full").glob("*/claude-*/predictions.jsonl.checkpoint.sqlite3")
    for root, paths in archives.items():
        for archive in paths:
            run = archive.parent
            test = run.parent.parent.name if run.parent.name == "runs" else run.parent.name
            final_path = run / "predictions.jsonl"
            if not final_path.is_file():
                continue
            first = first_attempts(archive)
            restored = run / "rejected.jsonl"
            rejected = {(r["view"], r["item_id"]) for r in map(json.loads, restored.read_text().splitlines())} if restored.is_file() else set()
            for row in map(json.loads, final_path.read_text().splitlines()):
                key = row["view"], row["item_id"]
                attempt = first.get(key, {})
                later = row.get("completed_utc") != attempt.get("completed_utc")
                if did_stop(attempt) and later and row.get("prediction") and key not in rejected:
                    rows.append(dict(test=test, model=run.name, view=key[0], unit=key[1], root=root,
                                     first_attempt_utc=attempt.get("completed_utc"), saved_attempt_utc=row.get("completed_utc"),
                                     source=str(archive), in_main_suite=test in tests and root == "conversions"))
    write_csv("claude_first_request_stops.csv", rows,
              ["test", "model", "view", "unit", "root", "first_attempt_utc", "saved_attempt_utc", "source", "in_main_suite"])
    return rows


def main(mode="all"):
    if mode == "original-intervals":
        add_original_intervals()
        return
    tests = {row["test"]: row for row in read_csv(DATA / "tests.csv")}
    standard = {(r["test"], r["model"]): r for r in read_csv(DATA / "scores.csv") if r["condition"] == "record"}
    published = defaultdict(list)
    for row in read_csv(SPECIALISTS / "published_specialists.csv"):
        if row["included"] == "True":
            published[row["test"]].append(float(row["score"]))
    sys.path.insert(0, str(Path(os.environ.get("RAWSCI_CODE", ROOT / "scripts")) / "workers/round_2026-12-03/w3"))
    if mode in ("all", "extended"):
        snapshot = Path(os.environ.get("RAWSCI_EXTENDED_SNAPSHOT", DEFAULT_EXTENDED_SNAPSHOT)).resolve()
        archive = Path(os.environ.get("RAWSCI_EXTENDED_FROZEN", FROZEN)).resolve()
        output = ROUND if snapshot == DEFAULT_EXTENDED_SNAPSHOT else snapshot.parent
        table = DATA / "extended_sample_sensitivity.csv"
        sources = (snapshot, DATA / "tests.csv", DATA / "scores.csv",
                   SPECIALISTS / "published_specialists.csv", Path(__file__))
        fingerprint = hashlib.sha256(
            os.fsencode(archive) + b"".join(hashlib.sha256(path.read_bytes()).digest() for path in sources)
        ).hexdigest()
        summary_path = output / "extended_summary.json"
        with (output / "extended_scoring.lock").open("a+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            previous = read(summary_path) if summary_path.is_file() else {}
            table_digest = hashlib.sha256(table.read_bytes()).hexdigest() if table.is_file() else None
            if (previous.get("source_fingerprint") != fingerprint or not table_digest
                    or previous.get("table_sha256") != table_digest):
                summary = extended(tests, standard, published, snapshot, archive, output)
                add_original_intervals(output)
                save(summary_path, {**summary, "source_fingerprint": fingerprint,
                                    "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest()})
        if mode == "extended":
            return
    if mode in ("all", "probes"):
        completion, identifier = probe_tables()
        save(ROUND / "probe_summary.json", {"completion": completion, "identifier": identifier})
        if mode == "probes":
            return
    numbers = {"extended_sample": read(summary_path), "effort": effort(),
               **read(ROUND / "probe_summary.json"), "recall_cues": recall(), "untested_runs": missing_runs(tests, standard),
               "first_request_stops_with_later_answer": stopped_attempts(tests), "water_temperature_climatology": climatology(),
               "matched_replacement_controls": matched_controls(), "nowcast_matched_specialist": paired_nowcast()}
    save(ROUND / "supplement_numbers.json", numbers)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
