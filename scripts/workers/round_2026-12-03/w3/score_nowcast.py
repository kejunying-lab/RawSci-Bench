"""Apply the pre-run fixed-denominator rule to a completed nowcast run."""

import argparse
import json
import sys
from statistics import fmean

from rebuild import CONVERSIONS, NOWCAST, read_csv, read_json, sha256


sys.path.insert(0, str(CONVERSIONS.parent / "tool"))
import rawbench as rb


def reference(folder, card, grading):
    units = grading["units"]
    _, rows = read_csv(folder / "records.csv")
    selected = {row["id"]: row for row in rows}
    _, archive = read_csv(folder / "source/kit-national.csv")
    archived = {row["id"]: float(row["kit_published_wis"]) for row in archive}
    items = list(units)
    keys = rb.stored_keys(card, units)
    records = [selected[units[item]["source_id"]] for item in items]
    baseline = rb.floor_predictions(card["bars"]["floor"], card, units, records, keys)
    specialist = fmean(archived[units[item]["source_id"]] for item in items)
    return units, items, keys, baseline, specialist


def complete_view(card, units, items, baseline, predictions):
    parsed = {}
    for item in items:
        row = predictions[item]
        if row.get("error") or row.get("excluded") or row.get("tool_use") or row.get("rejected"):
            continue
        value = rb.parse_prediction(row, card["target"], card["metric"], units[item].get("candidates", ()))
        if value is not None:
            parsed[item] = value
    return {item: parsed.get(item, baseline[item]) for item in items}, len(items) - len(parsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args()
    folder = CONVERSIONS / f"{NOWCAST}-revisions"
    card = read_json(folder / "card.json")
    grading = read_json(folder / "grading.json")
    units, items, keys, baseline, specialist = reference(folder, card, grading)
    run = folder / "runs" / args.model
    metadata_path = run / "run.json"
    if not metadata_path.is_file():
        parser.error(f"Cannot proceed - required data file not found: {metadata_path}")
    prompts = [json.loads(line) for line in (folder / "prompts.jsonl").read_bytes().splitlines()]
    metadata, predictions = rb.read_run(run, prompts, grading)
    if metadata["state"] != "completed":
        parser.error(f"{run}: run is {metadata['state']}; wait for both views")
    by_view = {view: {} for view in rb.VIEWS}
    for (view, item), row in predictions.items():
        by_view[view][item] = row
    results, answers = {}, {}
    for view, group in by_view.items():
        if set(group) != set(items):
            parser.error(f"{run}: {view} is missing recorded calls for {sorted(set(items) - set(group))}")
        answers[view], imputed = complete_view(card, units, items, baseline, group)
        results[view] = {
            **rb.builtin_estimate(card, units, keys, items, answers[view]),
            "fallback_to_frozen_count": imputed,
        }
    result = {
        "task": folder.name, "model": args.model, "n": len(items), "metric": "mean seven-quantile WIS",
        "abstention_rule": "Use the same pair's FrozenBaseline forecast for all seven quantiles.",
        "matched_published_kit_wis": specialist,
        "matched_frozen_wis": rb.builtin_estimate(card, units, keys, items, baseline, replicates=0)["value"],
        "views": results,
        "record_minus_metadata": rb.builtin_estimate(
            card, units, keys, items, answers["record"], answers["metadata"]
        ),
        "predictions_sha256": sha256(run / "predictions.jsonl"),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
