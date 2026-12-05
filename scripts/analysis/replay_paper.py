"""Replay paper statistics against frozen inputs with the approved parser."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path

from paper_parser import install, literal_backslashes
from paper_suite import (
    COMPARATOR_UPDATES, EXPERIMENT, FROZEN, LIST_UPDATES, NOWCAST, PENDING, ROOT, ROUND,
    SENSITIVITY_ONLY, SPECIALISTS, W1, corrected_manifest, run_gaps, untested_reason,
)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=1) + "\n")
    temporary.replace(path)


def load_tool(path):
    spec = importlib.util.spec_from_file_location("paper_rawbench", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def stage_link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_symlink():
        target.symlink_to(source)
    elif target.readlink() != source:
        raise ValueError(f"{target}: existing link points elsewhere")


def stage_conversions(source, target):
    target.mkdir(parents=True, exist_ok=True)
    for folder in sorted(source.iterdir()):
        if not folder.is_dir() or not (folder / "card.json").is_file():
            continue
        dest = target / folder.name
        dest.mkdir(exist_ok=True)
        for entry in folder.iterdir():
            if entry.name == "scores.json" and (dest / entry.name).exists():
                continue
            if entry.name == "scorer.py":
                local = dest / entry.name
                temporary = local.with_suffix(".py.new")
                temporary.write_bytes(entry.read_bytes())
                temporary.replace(local)
                continue
            if entry.name in {"card.json", "grading.json", "checks.json", "prompts.jsonl", "records.csv",
                              "examples.csv", "scores.json", "runs", "BLOCKED.md", "source", "attachments",
                              ".venv", "stargazer"} or entry.suffix in {".py", ".json", ".csv", ".npy", ".npz", ".tsv", ".R"}:
                stage_link(entry, dest / entry.name)


def stage():
    e = EXPERIMENT
    e.mkdir(parents=True, exist_ok=True)
    save(e / "kept_v2_manifest.json", corrected_manifest())
    save(ROUND / "run_gaps.json", run_gaps())
    stage_conversions(FROZEN / "conversions", e / "conversions")
    stage_conversions(FROZEN.parent / "conversions", e.parent / "conversions")
    for group in ("removed", "controls"):
        stage_conversions(FROZEN / group / "conversions", e / group / "conversions")
    stage_link(FROZEN.parent / "downloads", e.parent / "downloads")
    for probe in (FROZEN / "probes").iterdir():
        if probe.is_dir():
            stage_link(probe, e / "probes" / probe.name)
    (e / "tool").mkdir(exist_ok=True)
    stage_link(FROZEN / "tool/rawbench_scorer.py", e / "tool/rawbench_scorer.py")
    source = (FROZEN / "tool/rawbench.py").read_text()
    hook = '\nif __name__ == "__main__":\n'
    assert source.count(hook) == 1
    code = (
        f"\nsys.path.insert(0, {str(ROOT / 'analysis')!r})\n"
        "from paper_parser import install as install_paper_parser\n"
        "previous_parse_answer = install_paper_parser(globals())\n"
        "_verify_frozen_conversion = verified_conversion\n"
        "def verified_conversion(folder):\n"
        "    return _verify_frozen_conversion((folder / 'card.json').resolve().parent)\n"
        "_rejection_floor = rejection_floor\n"
        "def rejection_floor(folder, card, units):\n"
        "    return _rejection_floor((folder / 'card.json').resolve().parent, card, units)\n"
        "_command_scores = command_scores\n"
        "def command_scores(folder, metric, entries, resamples=None):\n"
        f"    source_root = Path({str(FROZEN.parent)!r})\n"
        f"    replay_root = Path({str(e.parent)!r})\n"
        "    if folder.is_relative_to(source_root):\n"
        "        staged = replay_root / folder.relative_to(source_root)\n"
        "        if staged.is_dir():\n"
        "            folder = staged\n"
        "    return _command_scores(folder, metric, entries, resamples)\n"
    )
    (e / "tool/rawbench.py").write_text(source.replace(hook, code + hook))

    for name in ("analyze", "compare_pairs", "audit_supplements", "prospective", "post_contacts",
                 "continuation", "controls", "memprobe"):
        script = (FROZEN / f"{name}.py").read_text()
        if name == "analyze":
            # The cached exports are copied from the frozen archive and updated with fresh affected run scores.
            start, end = script.index("def export("), script.index("# Strongest published")
            script = script[:start] + (
                "def export(root, out):\n"
                "    return {c['id']: c for c in json.loads(out.read_text())['conversions']}\n\n\n"
            ) + script[end:]
        if name == "compare_pairs":
            # Pairs outside the affected benchmarks use the same answers and the same scorers.
            # Keep their archived estimates, recomputing the affected benchmark blocks with the frozen code.
            script = script.replace(
                "def main():\n",
                "def main():\n"
                f"    changes = json.loads(Path({str(W1 / 'parser_changes.json')!r}).read_text())\n"
                f"    affected = set({PENDING!r}) | {{row['test'].removesuffix('-k8') for row in changes if row['score_eligible']}}\n",
            ).replace(
                "return MAIN_SET is None or base in MAIN_SET",
                "return base in MAIN_SET and base in affected",
            ).replace(
                '    if not (run_dir / "run.json").is_file():\n        return None',
                '    path = run_dir / "run.json"\n'
                '    if not path.is_file() or json.loads(path.read_text())["state"] != "completed":\n'
                '        return None',
            ).replace(
                "    summary = {",
                f"    nowcast = {NOWCAST!r}\n"
                "    for model, records in out['record'].items():\n"
                "        if nowcast not in records:\n"
                "            continue\n"
                "        views = json.loads((X / 'conversions' / nowcast / 'scores.json').read_text())['models'][model]\n"
                "        est = views['record_minus_metadata']\n"
                "        lo, hi = (-est['interval'][1], -est['interval'][0]) if est['interval'] else (None, None)\n"
                "        records[nowcast] = {'diff': -est['value'], 'lo': lo, 'hi': hi, 'units': est['units'],\n"
                "                            'verdict': 'n/a' if lo is None else 'better' if lo > 0 else 'worse' if hi < 0 else 'no difference',\n"
                "                            'removed_from': 'exp1 with frozen forecast for missing values'}\n"
                f"    archive = Path({str(FROZEN)!r}) / ('pairs_lenient.json' if LENIENT else 'pairs.json')\n"
                "    previous = json.loads(archive.read_text())['pairs']\n"
                "    for kind, groups in previous.items():\n"
                "        for label, pairs in groups.items():\n"
                "            unaffected = {key: row for key, row in pairs.items()\n"
                "                          if key in MAIN_SET and key not in affected}\n"
                "            if unaffected:\n"
                "                out[kind][label] = dict(sorted((unaffected | out[kind].get(label, {})).items()))\n"
                "    summary = {",
            )
        if name == "audit_supplements":
            script = script.replace(str(FROZEN), str(e))
            script = script.replace(
                '            pf = EXP / "conversions" / cid / "runs" / model / "predictions.jsonl"',
                '            if cid == "w6-bend" and model.startswith("gemini-"):\n'
                '                continue\n'
                '            pf = EXP / "conversions" / cid / "runs" / model / "predictions.jsonl"',
            )
            script = script.replace('summarize("main_36",', 'summarize("main_suite",')
            script = script.replace('summarize("common_33_text",', 'summarize("text_benchmarks",')
            script = script.replace('summarize("pooled_59_all",', 'summarize("all_converted_benchmarks",')
        (e / f"{name}.py").write_text(script)
    stage_specialists()


def stage_specialists():
    with (SPECIALISTS / "benchmark_protocol.csv").open(newline="") as stream:
        protocols = {r["test"]: r for r in csv.DictReader(stream)}
    with (SPECIALISTS / "published_specialists.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    strongest = read(FROZEN / "specialists_strongest.json")
    spectrum = read(FROZEN / "specialists_spectrum.json")
    for test in LIST_UPDATES:
        p = protocols.get(test)
        if p is None:
            continue
        eligible = [r for r in rows if r["test"] == test and r["included"] == "True"]
        if not eligible or p["protocol"] == "different protocol":
            if test in PENDING:
                strongest["tests"].pop(test, None)
            continue
        strongest_row = next(r for r in eligible if r["model"] in p["best_model"].split(" | "))
        if test in COMPARATOR_UPDATES:
            prev = strongest["tests"].get(test, {})
            strongest["tests"][test] = {
                **prev, "name": strongest_row["model"], "strongest_name": strongest_row["model"], "score": float(p["best"]),
                "strongest_score": p["best"], "url": strongest_row["source_url"],
                "locator": strongest_row["locator"], "snippet": p["best"], "notes": p["list_note"],
            }
        middle = next((r["model"] for r in eligible if float(r["score"]) == float(p["median"])), "")
        spectrum["tests"][test] = {
            "n_published": int(p["n_included"]),
            "entry": {"name": p["weakest_model"], "score": float(p["weakest"])},
            "median": {"name": middle, "score": float(p["median"])},
            "source": p["list_note"],
        }
    save(EXPERIMENT / "specialists_strongest.json", strongest)
    save(EXPERIMENT / "specialists_spectrum.json", spectrum)


def prediction_files():
    for archive in (FROZEN, FROZEN.parent / "conversions"):
        for folder, dirs, files in archive.walk():
            dirs[:] = sorted(d for d in dirs if not d.startswith(".")
                             and d not in {"source", "attachments", "tool", "__pycache__", "runner-bin"})
            if "predictions.jsonl" in files and folder.parent.name == "runs":
                yield folder / "predictions.jsonl"


def json_answer(tool, value):
    if value is tool.JSON_NULL:
        return {"parsed_json_null": True}
    if isinstance(value, frozenset):
        return sorted(value)
    return value


def compare_answer(tool, row, target, metric, candidates=()):
    if target.get("format") == "file":
        answer = tool.parse_prediction(row, target, metric, candidates)
        return answer, answer
    prediction = row["prediction"]
    return (tool.previous_parse_answer(prediction, target, metric, candidates),
            tool.parse_answer(prediction, target, metric, candidates))


def prediction(path, unit):
    return next(r for r in map(json.loads, filter(str.strip, path.read_text().splitlines()))
                if (r["view"], r["item_id"]) == ("record", unit))


def preflight(tool):
    controls = [
        ("w6-rxnmapper-v2", "gemini-4-hydrogen", "u034", True),
        ("w6-rxnmapper-v2", "gemini-4-hydrogen", "u033", False),
        ("w3-massspecgym", "gemini-3.8-flash", "u018", True),
        ("w3-massspecgym", "gemini-3.8-flash", "u019", False),
        ("w3-massspecgym", "claude-fable-5-2", "u001", False),
        ("w3-massspecgym", "claude-fable-5-2", "u004", False),
    ]
    evidence = []
    for test, model, unit, recover in controls:
        folder = FROZEN / "conversions" / test
        card = read(folder / "card.json")
        path = folder / "runs" / model / "predictions.jsonl"
        row = prediction(path, unit)
        before, after = compare_answer(tool, row, card["target"], card["metric"])
        assert after is not None
        if recover:
            assert before is None
            if test == "w3-massspecgym":
                assert len(after) == 4 and r"\c5" in after[0] and r"\c3" in after[2]
            else:
                assert after == row["prediction"].strip()[len("`ANSWER: "):-1]
        else:
            assert after == before
        evidence.append({"source": str(path), "unit": unit, "recovered": recover})
    json_target = {"type": "structured", "format": "json"}
    def parse_json(text):
        return tool.parse_answer(text, json_target)

    assert parse_json(r'ANSWER: ["\q", "\uZZZZ", "\u0041", "\\q", "\n", "\""]') == [
        r"\q", r"\uZZZZ", "A", r"\q", "\n", '"'
    ]
    assert parse_json(r'ANSWER: ["\q"') is None
    assert parse_json(r'ANSWER: ["\q", {"x":1,"x":2}]') is None
    assert parse_json(r'ANSWER: explanation ["\q"]') is None
    target = {"type": "text_exact", "normalize": "none"}
    assert tool.parse_answer("ANSWER: A\n**ANSWER: B**", target) == "B"
    assert tool.parse_answer("**ANSWER: A**\nANSWER: B", target) == "B"
    assert tool.parse_answer("*ANSWER: A**", target) == "A*"  # a literal star within one emphasis span
    assert tool.parse_answer("`ANSWER: A", target) is None
    assert literal_backslashes(r'["\\q", "\u0041"]') == r'["\\q", "\u0041"]'
    save(ROUND / "parser_preflight.json", evidence)
    print(f"Preflight passed ({len(evidence)} archive examples and parser edge cases).", flush=True)


def scan(tool):
    changes, coverage, missing, primary = [], Counter(), [], Counter()
    folder_cache = {}
    paths = set(prediction_files())
    for path in sorted(paths):
        folder, model = path.parents[2], path.parent.name
        if folder not in folder_cache:
            card_path, grading_path = folder / "card.json", folder / "grading.json"
            if not card_path.is_file():
                missing.append(str(card_path))
                folder_cache[folder] = None
            else:
                card = read(card_path)
                units = read(grading_path)["units"] if grading_path.is_file() else {}
                if not grading_path.is_file():
                    missing.append(str(grading_path))
                folder_cache[folder] = None if not units and card["target"].get("candidates_column") else (card, units)
        info = folder_cache[folder]
        if info is None:
            continue
        card, units = info
        sidecar = path.with_name("rejected.jsonl")
        rejected = {(r["view"], r["item_id"]) for r in map(json.loads, sidecar.read_text().splitlines())} if sidecar.is_file() else set()
        for line in path.read_bytes().split(b"\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            view, unit = row["view"], row["item_id"]
            coverage["run rows examined"] += 1
            if row.get("declined") or (view, unit) in rejected:
                coverage["declined run rows"] += 1
            if path.is_relative_to(FROZEN / "conversions") and folder.name in original_suite and model in frontier and view == "record":
                primary["stored frontier main record rows"] += 1
            before, after = compare_answer(tool, row, card["target"], card["metric"],
                                           units.get(unit, {}).get("candidates", ()))
            if before == after:
                continue
            changes.append({
                "source": str(path), "sha256": hashlib.sha256(line).hexdigest(),
                "test": folder.name, "model": model, "view": view, "unit": unit,
                "score_eligible": not (row["tool_use"] or row.get("declined") or (view, unit) in rejected),
                "before": json_answer(tool, before), "after": json_answer(tool, after),
                "transition": "recovered" if before is None else "lost" if after is None else "changed",
            })
    for folder in sorted((FROZEN / "probes").iterdir()):
        if not (folder / "card.json").is_file():
            continue
        card = read(folder / "card.json")
        for path in sorted(folder.glob("*.jsonl")):
            if path.name == "prompts.jsonl":
                continue
            for line in path.read_bytes().split(b"\n"):
                if not line.strip():
                    continue
                row = json.loads(line)
                if "prediction" not in row:
                    continue
                coverage["probe rows examined"] += 1
                before, after = compare_answer(tool, row, card["target"], card["metric"])
                if before != after:
                    changes.append({"source": str(path), "sha256": hashlib.sha256(line).hexdigest(),
                                    "test": folder.name, "model": path.stem, "view": "probe", "unit": row["item_id"],
                                    "score_eligible": not row["tool_use"],
                                    "before": json_answer(tool, before), "after": json_answer(tool, after),
                                    "transition": "recovered" if before is None else "lost" if after is None else "changed"})
    save(ROUND / "parser_changes.json", changes)
    counts = Counter(r["transition"] for r in changes)
    save(ROUND / "parser_coverage.json", {"files": len(paths), "conversions": len(folder_cache),
         **coverage, **primary, "changes": counts, "missing_inputs": missing})
    print(f"Parsed {dict(coverage)} across {len(paths)} run files. Changed {dict(counts)}.", flush=True)
    for path in missing:
        print(f"Cannot proceed - required data file not found: {path}", file=sys.stderr)
    return changes


def rescore(tool, changes):
    roots = {
        FROZEN / "conversions": (EXPERIMENT / "conversions", "export.json"),
        FROZEN / "removed/conversions": (EXPERIMENT / "removed/conversions", "export_removed.json"),
        FROZEN.parent / "conversions": (EXPERIMENT.parent / "conversions", "export_earlier.json"),
        FROZEN / "controls/conversions": (EXPERIMENT / "controls/conversions", None),
    }
    exports = {name: read(FROZEN / name) for _, name in roots.values() if name}
    index = {name: {r["id"]: r for r in export["conversions"]} for name, export in exports.items()}
    scores, seen = [], set()
    for change in changes:
        if not change["score_eligible"] or change["view"] == "probe":
            continue
        path = Path(change["source"])
        original = path.parents[2]
        if (original, change["model"]) in seen:
            continue
        seen.add((original, change["model"]))
        print(f"Rescoring {original.parent.name}/{original.name} {change['model']}", flush=True)
        if original.parent in roots:
            root, archive = roots[original.parent]
            folder = root / original.name
        else:
            folder, archive = original, None
        card, prompts, grading, _ = tool.verified_conversion(folder)
        metadata, rows = tool.read_run(folder / "runs" / change["model"], prompts, grading)
        score_path = folder / "scores.json"
        snapshot = read(score_path) if score_path.is_file() else None
        export_record = index.get(archive, {}).get(card["id"])
        stored = (export_record or {}).get("scores", {}).get(change["model"])
        if stored is None and snapshot:
            stored = snapshot["models"].get(change["model"])

        current = tool.parse_answer
        try:
            tool.parse_answer = tool.previous_parse_answer
            before = tool.score_run(card, grading["units"], metadata, rows, folder)
        finally:
            tool.parse_answer = current
        after = tool.score_run(card, grading["units"], metadata, rows, folder)
        scores.append({"source": str(path), "test": original.name, "model": change["model"],
                       "previous_parser": before, "corrected_parser": after, "archived": stored})
        if export_record is not None:
            export_record["scores"][change["model"]] = after
        if folder != original:
            if snapshot is None:
                snapshot = {"task_id": card["id"], "version": card["version"], "models": {}}
            snapshot["models"][change["model"]] = after
            save(score_path, snapshot)
        save(ROUND / "affected_run_scores.json", scores)
    for name, contents in exports.items():
        save(EXPERIMENT / name, contents)
    save(ROUND / "affected_run_scores.json", scores)


def round_scores(tool):
    """Replay new conversions and use W1's corrected exports for unchanged runs."""
    for name in ("export_earlier.json", "export_removed.json"):
        save(EXPERIMENT / name, read(W1 / "replay/exp1" / name))
    export = read(W1 / "replay/exp1/export.json")
    conversions = {entry["id"]: entry for entry in export["conversions"]}
    main = set(read(EXPERIMENT / "kept_v2_manifest.json")["main_36"])
    w3 = ROUND.parent / "w3"
    sys.path.insert(0, str(w3))
    import score_nowcast

    score_nowcast.rb = tool
    for test in PENDING:
        if test not in main and test not in SENSITIVITY_ONLY:
            continue
        folder = EXPERIMENT / "conversions" / test
        card, prompts, grading, checks = tool.verified_conversion(folder)
        scores = {}
        for path in sorted((folder / "runs").glob("*/run.json")):
            model = path.parent.name
            if untested_reason(test, model) or read(path)["state"] != "completed":
                continue
            print(f"Scoring {test} {model}", flush=True)
            meta, predictions = tool.read_run(path.parent, prompts, grading)
            units = grading["units"]
            result = tool.score_run(card, units, meta, predictions, folder)
            if test == NOWCAST:
                units, items, keys, baseline, _ = score_nowcast.reference(folder, card, grading)
                answers = {}
                for view in tool.VIEWS:
                    group = {unit: row for (kind, unit), row in predictions.items() if kind == view}
                    answers[view], imputed = score_nowcast.complete_view(card, units, items, baseline, group)
                    result["views"][view].update(tool.builtin_estimate(card, units, keys, items, answers[view]),
                                                 fallback_to_frozen_count=imputed)
                result["record_minus_metadata"] = tool.builtin_estimate(
                    card, units, keys, items, answers["record"], answers["metadata"])
            scores[model] = result
        snapshot = {"task_id": test, "version": card["version"], "metric": card["metric"], "models": scores}
        save(folder / "scores.json", snapshot)
        details = tool.export_details(card, checks)
        conversions[test] = {**card, **details, "scores": scores}
    save(EXPERIMENT / "export.json", {"conversions": list(conversions.values())})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("stage", "scan", "score", "round"))
    args = cli.parse_args()
    os.environ["RAWBENCH_WORK"] = str(EXPERIMENT.parent)
    original_suite = set(read(FROZEN / "kept_v2_manifest.json")["main_36"])
    frontier = {"claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-sol", "gpt-6.2-astra",
                "gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash"}
    if args.step == "stage":
        stage()
    else:
        tool = load_tool(Path(os.environ.get("RAWSCI_TOOL", ROOT / "rawbench")) / "rawbench.py")
        if args.step == "scan":
            preflight(tool)
            scan(tool)
        elif args.step == "score":
            rescore(tool, read(ROUND / "parser_changes.json"))
        else:
            preflight(tool)
            round_scores(tool)
