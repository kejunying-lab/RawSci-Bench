#!/usr/bin/env python3
"""Evaluate a new model with the frozen RawSci-Bench conversions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from functools import partial
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

# Imported scorers and analysis must not create caches beside the source files.
sys.dont_write_bytecode = True

import eval_paper as paper

metrics = paper.load_module("rawsci_revision_metrics", paper.ANALYSIS_DIR.parent / "revision/metrics.py")

revision = paper.load_module("rawsci_presentation", paper.ANALYSIS_DIR.parent / "revision/presentation.py")
R2 = paper.SOURCE / "benchmarks/revisions/R2"


def upgrade(conv):
    rb = paper.tool()
    names = ("card", "prompts", "grading", "checks")
    converted = revision.convert(rb, R2, *(conv[k] for k in names))
    conv.update(zip(names, converted))
    conv["units"] = conv["grading"]["units"]
    return conv


PUBLIC_VIEWS = {"record": "record", "record_removed": "metadata"}
FROZEN_VIEWS = {value: key for key, value in PUBLIC_VIEWS.items()}
IDENTITY_FIELDS = ("task_id", "version", "view", "item_id")
MARKER = ".rawbench_eval.json"


def views_arg(value):
    views = value.split(",")
    if not set(views) <= PUBLIC_VIEWS.keys() or len(set(views)) != len(views):
        raise argparse.ArgumentTypeError("expected record, record_removed or both")
    return tuple(PUBLIC_VIEWS[view] for view in views)


def name_arg(value):
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        return value
    raise argparse.ArgumentTypeError("expected a name starting with a letter or digit, with no path separators")


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def output_path(path, source=None):
    path = path.expanduser().resolve()
    if path.is_relative_to(paper.FROZEN.parent):
        raise ValueError(f"{path}: use an output outside the frozen experiment")
    if source is not None and path.is_relative_to(source):
        raise ValueError(f"{path}: use an output outside {source}")
    return path


def owned_child(parent, name):
    path = parent / name
    if path.resolve() != path:
        raise ValueError(f"{path}: output must not traverse a symbolic link")
    return path


@contextmanager
def scratch(root):
    """Keep scorer scratch, child bytecode and plotting imports away from source files."""
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".rawbench-eval-") as temporary:
        values = {
            "TMPDIR": temporary, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": temporary, "XDG_CACHE_HOME": temporary,
            "RAWBENCH_REJECTED": None, "RAWBENCH_STRICT_STRUCTURED": None,
        }
        previous = {key: os.environ.get(key) for key in values}
        old_tempdir = tempfile.tempdir
        tempfile.tempdir = temporary
        try:
            for key, value in values.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            yield
        finally:
            tempfile.tempdir = old_tempdir
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def load(folder, verify_sources=False):
    card, prompts, grading, checks = paper.scoring_inputs(folder, verify_sources)
    return {"folder": folder, "card": card, "prompts": prompts, "grading": grading,
            "units": grading["units"], "checks": checks}


def copy_ignores(_directory, names):
    excluded = {"runs", "scores.json", "__pycache__", ".venv", ".git", ".codex", ".claude", ".gemini",
                "auth.json", ".netrc", "keychains", "tokens", "credentials", "keychain"}
    return {name for name in names if name.lower() in excluded
            or name.lower().startswith((".env", "token.", "tokens.", "credential", "keychain"))}


def stage(source, work, verify_sources=False):
    rb = paper.tool()
    card = rb.load_json(paper.required(source / "card.json"))
    task_id = card["id"]
    name_arg(task_id)
    root = owned_child(work, "conversions")
    root.mkdir(exist_ok=True)
    folder = owned_child(root, task_id)
    manifest = {"source": str(source), "card_sha256": rb.sha_file(source / "card.json")}
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix=".stage-") as temporary:
            copy = Path(temporary) / task_id
            shutil.copytree(source, copy, ignore=copy_ignores, symlinks=True)
            if (source / ".venv").is_dir():
                (copy / ".venv").symlink_to((source / ".venv").resolve(), target_is_directory=True)
            rb.atomic_write(copy / MARKER, rb.json_bytes(manifest))
            # Validate before making the staged conversion visible to score/report.
            conversion = upgrade(load(copy, verify_sources))
            if conversion["card"].get("presentation"):
                for key in ("card", "grading", "checks"):
                    rb.atomic_write(copy / (key + ".json"), rb.json_bytes(conversion[key]))
                rb.atomic_write(copy / "prompts.jsonl", rb.jsonl_bytes(conversion["prompts"]))
                conversion = load(copy, verify_sources)
            try:
                copy.rename(folder)
                return {**conversion, "folder": folder}
            except OSError:
                if not folder.is_dir():
                    raise
    if rb.load_json(paper.required(owned_child(folder, MARKER))) != manifest:
        raise ValueError(f"{folder}: already contains a different conversion")
    result = load(folder, verify_sources)
    if (R2 / "tasks" / task_id).is_dir() and not result["card"].get("presentation"):
        raise ValueError(f"{folder}: frozen conversion already staged, use a separate work directory")
    return result


def prompt_row(folder, row):
    rb = paper.tool()
    return {
        "unit": revision.external_unit(row), "view": FROZEN_VIEWS[row["view"]], "prompt": row["prompt"],
        "attachments": [str(rb.attachment_path(folder, entry["path"]).resolve())
                        for entry in row.get("attachments", ())],
    }


def export_prompts(args):
    source = args.conversion_dir.expanduser().resolve()
    destination = output_path(args.out, source)
    with scratch(destination.parent):
        conv = upgrade(load(source, args.verify_sources))
        rb = paper.tool()
        exported = []
        for row in conv["prompts"]:
            request = prompt_row(source, row)
            if row.get("attachments") and conv["card"].get("presentation"):
                # Do not expose a class-sorted image name in the export.
                images = destination.with_name(destination.name + ".images")
                if not images.exists():
                    images.mkdir()
                if images.is_symlink():
                    raise ValueError("refusing to write through an image directory symlink")
                paths = []
                for src, attachment in zip(request["attachments"], row["attachments"], strict=True):
                    if rb.sha_file(Path(src)) != attachment["sha256"]:
                        raise ValueError("changed attachment")
                    image = images / (attachment["sha256"] + Path(src).suffix)
                    if not image.exists():
                        with image.open("xb") as out, Path(src).open("rb") as raw:
                            shutil.copyfileobj(raw, out)
                    if image.is_symlink() or rb.sha_file(image) != attachment["sha256"]:
                        raise ValueError("corrupt exported attachment")
                    paths.append(str(image))
                request["attachments"] = paths
            exported.append(request)
        payload = rb.jsonl_bytes(exported)
        # Publish a complete file and reserve the requested path without clobbering it.
        with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.link(temporary.name, destination)
    print(f"{len(conv['prompts'])} prompts written to {destination}")


def json_lines(path):
    with paper.required(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=paper.tool().unique_object)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def import_rows(path, schedule):
    rb = paper.tool()
    answers = {}
    names = {(view, revision.external_unit(spec)): item for (view, item), spec in schedule.items()}
    if len(names) != len(schedule):
        raise ValueError("ambiguous exported units")
    for row in json_lines(path):
        view = row.get("view")
        unit = row.get("unit", row.get("item_id"))
        if not isinstance(unit, str) or not isinstance(view, str):
            raise ValueError(f"{path}: each answer needs a unit and view")
        view = PUBLIC_VIEWS.get(view, view)
        key = view, names.get((view, unit))
        spec = schedule.get(key)
        if spec is None or key in answers:
            raise ValueError(f"{path}: unexpected or repeated answer {key}")
        if any(row.get(field, spec[field]) != spec[field] for field in ("task_id", "version")):
            raise ValueError(f"{path}: benchmark identity mismatch for {key}")
        digest = rb.sha_bytes(spec["prompt"].encode())
        if row.get("prompt_sha256", digest) != digest:
            raise ValueError(f"{path}: prompt SHA-256 mismatch for {key}")
        answer = row.get("answer", row.get("prediction"))
        if not row.get("error") and not isinstance(answer, str):
            raise ValueError(f"{path}: expected a text answer for {key}")
        if type(row.get("tool_use", False)) is not bool:
            raise ValueError(f"{path}: tool_use must be a boolean for {key}")
        if row.get("file_answer") is not None and not isinstance(row["file_answer"], str):
            raise ValueError(f"{path}: file_answer must be text for {key}")
        answers[key] = {**row, "prediction": answer}
    if not answers:
        raise ValueError(f"{path}: no answer rows")
    return answers


def invoke(command, folder, row):
    request = prompt_row(folder, row)
    env = {
        **os.environ, "RAWBENCH_UNIT": request["unit"], "RAWBENCH_VIEW": request["view"],
        "RAWBENCH_TASK": row["task_id"],
        "RAWBENCH_ATTACHMENT_PATHS": json.dumps(request["attachments"], ensure_ascii=False),
    }
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="rawsci-input-") as temp:
            if row.get("attachments") and revision.external_unit(row) != row["item_id"]:
                files = paper.tool().stage_attachments(folder, row, Path(temp))
                env["RAWBENCH_ATTACHMENT_PATHS"] = json.dumps([str(f) for f in files])
            result = subprocess.run(command, shell=True, input=request["prompt"].encode(), env=env,
                                    capture_output=True)
        if result.returncode != 0:
            return {"error": f"exit status {result.returncode}", "returncode": result.returncode,
                    "stderr": result.stderr.decode(errors="replace")[-4000:]}
        answer = result.stdout.decode()
        if not answer.strip():
            return {"error": "empty standard output", "returncode": 0}
        return {"prediction": answer, "seconds": round(time.monotonic() - started, 6),
                "completed_utc": paper.tool().utcnow()}
    except (OSError, UnicodeDecodeError) as error:
        return {"error": str(error)}


def save_run(args, conversion, run, schedule, outputs, started, provenance, rejections=()):
    rb = paper.tool()
    card, checks, units = conversion["card"], conversion["checks"], conversion["units"]
    views = sorted({view for view, _ in schedule})
    target, metric = card["target"], card["metric"]
    rows, failures = [], []
    for ((view, item), spec), output in zip(schedule.items(), outputs, strict=True):
        if output.get("error"):
            failures.append({"unit": item, "view": FROZEN_VIEWS[view],
                             **{key: output[key] for key in ("error", "returncode", "stderr") if key in output}})
            continue
        row = {**{key: spec[key] for key in IDENTITY_FIELDS}, "model": args.name,
               "prediction": output["prediction"], "tool_use": output.get("tool_use", False),
               "prompt_sha256": rb.sha_bytes(spec["prompt"].encode())}
        for field in ("file_answer", "declined", "served_models", "seconds", "completed_utc"):
            if field in output:
                row[field] = output[field]
        if target.get("format") == "file" and "file_answer" not in row:
            row["file_answer"] = row["prediction"]
        row["unparseable"] = rb.parse_prediction(row, target, metric, units[item].get("candidates", ())) is None
        rows.append(row)
    predictions = rb.jsonl_bytes(rows)
    config = {
        "alias": args.name, "client": args.action, "track": card.get("track", "direct"),
        "prompt_transport": "stdin" if args.action == "run" else "jsonl",
        **provenance,
        "prompts_sha256": checks["prompts_sha256"], "grading_sha256": checks["grading_sha256"],
    }
    metadata = {
        **config, "fingerprint": rb.sha_bytes(rb.json_bytes(config)),
        "predictions_sha256": rb.sha_bytes(predictions),
        "started_utc": started, "ended_utc": rb.utcnow(),
        "state": "incomplete" if failures else "completed",
        "last_views": views, "attempts": len(schedule), "failures": failures,
        "counts": {"answered": len(rows), "failed": len(failures),
                   "tool_flagged": sum(row["tool_use"] for row in rows),
                   "unparseable": sum(row["unparseable"] and not row.get("declined") for row in rows),
                   "declined": sum(bool(row.get("declined")) for row in rows)},
    }
    with tempfile.TemporaryDirectory(dir=run.parent, prefix=".run-") as temporary:
        pending = Path(temporary)
        rb.atomic_write(pending / "predictions.jsonl", predictions)
        rb.atomic_write(pending / "run.json", rb.json_bytes(metadata))
        if rejections:
            rb.atomic_write(pending / "rejected.jsonl", rb.jsonl_bytes(rejections))
        pending.rename(run)
    print(f"{card['id']}: {len(rows)} predictions, {len(failures)} failures in {run}")
    return 1 if failures else 0


def collect(args):
    source = args.conversion_dir.expanduser().resolve()
    work = output_path(args.work, source)
    with scratch(work):
        conv = stage(source, work, args.verify_sources)
        root = owned_child(conv["folder"], "runs")
        root.mkdir(exist_ok=True)
        run = owned_child(root, args.name)
        if run.exists():
            raise FileExistsError(f"{run}: choose a new run name")
        started = paper.tool().utcnow()
        schedule = {(row["view"], row["item_id"]): row for row in conv["prompts"]}
        if args.action == "run":
            if paper.CHECKOUT_ONLY:
                # Fail before issuing model calls if this task needs files
                # that are only available in the data archive or a rebuild.
                paper.scoring_card(conv["card"], conv["folder"])
                if conv["card"]["id"] in (paper.NOWCAST, paper.CONTACTS):
                    paper.required(conv["folder"] / "records.csv")
                if conv["card"]["id"] == paper.NOWCAST:
                    paper.required(conv["folder"] / "source/kit-national.csv")
            schedule = {key: row for key, row in schedule.items() if key[0] in args.views}
            provenance = {"command": args.command, "working_directory": str(Path.cwd()),
                          "workers": args.workers}
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                outputs = executor.map(partial(invoke, args.command, conv["folder"]), schedule.values())
                return save_run(args, conv, run, schedule, outputs, started, provenance)
        path = args.answers.expanduser().resolve()
        answers = import_rows(path, schedule)
        requested = {kind for kind, _ in answers}
        schedule = {key: row for key, row in schedule.items() if key[0] in requested}
        provenance = {"answers_file": str(path), "answers_sha256": paper.tool().sha_file(path)}
        outputs = (answers.get(key, {"error": "answer missing from import"}) for key in schedule)
        rejections = []
        sidecar = path.with_name("rejected.jsonl")
        if path.name == "predictions.jsonl" and sidecar.is_file():
            rejections = list(json_lines(sidecar))
            if any((row.get("view"), row.get("item_id")) not in answers
                   or answers[row["view"], row["item_id"]].get("error") for row in rejections):
                raise ValueError(f"{sidecar}: rejection without a successful prediction row")
            provenance["rejections_sha256"] = paper.tool().sha_file(sidecar)
        return save_run(args, conv, run, schedule, outputs, started, provenance, rejections)


def staged_runs(work, name):
    root = owned_child(work, "conversions")
    for folder in sorted(root.glob("*")):
        if folder.resolve() != folder or not (folder / MARKER).is_file():
            continue
        run = owned_child(owned_child(folder, "runs"), name)
        if (run / "run.json").is_file():
            yield folder, run


def score_one(folder, run, verify_sources=False):
    rb = paper.tool()
    conv = load(folder, verify_sources)
    units = conv["units"]
    metadata, rows = rb.read_run(run, conv["prompts"], conv["grading"])
    # A covered arm is a manuscript result even if the other requested arm failed.
    complete = {view for view in rb.VIEWS if all((view, item) in rows for item in units)}
    eligible = {key: row for key, row in rows.items() if key[0] in complete}
    card = paper.scoring_card(conv["card"], folder) if eligible else conv["card"]
    conv["card"] = card
    result = rb.score_run(card, units, metadata, eligible, folder)
    references = metrics.corrected_bars(card, units, rb, paper.bars(card, folder))
    if card["id"] == "w8-casmi-2016-cat1-resumed":
        references = (*references[:3], None)
    answers = {view: paper.accepted(card, units, eligible, view) for view in rb.VIEWS}
    if card["id"] == paper.NOWCAST and complete:
        complete_answers, estimates = paper.nowcast_views(conv, eligible, sorted(complete))
        answers.update(complete_answers)
        for view, estimate in estimates.items():
            result["views"][view].update(estimate)
    if card["id"] in (paper.WATER, paper.CONTACTS):
        paired = paper.prospective_views(conv, answers, result)
    else:
        paired = paper.difference(conv, answers["record"], answers["metadata"])
    scored = {
        "model": metadata["alias"], "test": card["id"], "title": card["title"],
        "metric": card["metric"].get("name", card["metric"]["id"]),
        "direction": references[0], "baseline": references[2], "result": result,
        "record": paper.measure(result["views"]["record"], card, references),
        "record_removed": paper.measure(result["views"]["metadata"], card, references),
        "paired": paired,
        "incomplete_views": [FROZEN_VIEWS[view] for view in metadata["last_views"] if view not in complete],
    }
    for view, name in (("record", "record"), ("metadata", "record_removed")):
        if scored[name] is not None:
            scored[name].update(metrics.sequence_validity(card, units, answers[view]))
    scored["version"] = card["version"]
    if card["id"] == "w9-tdc-herg":
        clean = {i: u for i, u in units.items() if u["source_id"] not in {"herg_0065", "herg_0071"}}
        rb.require(len(clean) == len(units) - 2, "unexpected hERG conflict set")
        subset = {k: r for k, r in eligible.items() if k[1] in clean}
        scored["excluding_conflicts"] = rb.score_run(card, clean, metadata, subset, folder)["views"]
    if card["id"] == "w6-rxnmapper-v2":
        diag = paper.load_module("rawsci_diagnostics", paper.ANALYSIS_DIR.parent / "revision/diagnostics.py")
        observations = {r["item_id"]: rb.parse_observations(card, r)[0][0]
                        for r in conv["prompts"] if r["view"] == "record"}
        accepted = {v: rb.scoring_answers(card, units, {i:r for (w,i),r in eligible.items() if w == v})[1]
                    for v in complete}
        if accepted:
            _, details = diag.native(paper.CHECKOUT, folder, card["id"],
                                     dict(units=units, answers=accepted, observations=observations))
            scored["strict_mapping"] = {
                v: {"correct": sum(x[1] for x in d.values()), "units": len(d),
                    "score": sum(x[1] for x in d.values()) / len(d) if d else None}
                for v, d in details.items()}
    output = owned_child(run, "score.json")
    rb.atomic_write(output, rb.json_bytes(scored))
    print(f"{card['id']}: {output}")
    return scored


def score_runs(args):
    work = output_path(args.work)
    runs = list(staged_runs(work, args.name))
    if args.conversion_dir:
        selection = args.conversion_dir.expanduser()
        card = selection / "card.json"
        if selection.is_absolute() or len(selection.parts) != 1 or selection.is_dir():
            test = paper.tool().load_json(paper.required(card))["id"]
        else:
            test = str(selection)
        runs = [(folder, run) for folder, run in runs if folder.name == test]
        if not runs:
            paper.required(work / "conversions" / test / "runs" / args.name / "run.json")
    if not runs:
        raise ValueError(f"{work}: no staged runs named {args.name}")
    issues = 0
    with scratch(work):
        for folder, run in runs:
            try:
                scored = score_one(folder, run, args.verify_sources)
                issues += bool(scored["incomplete_views"])
                if scored["incomplete_views"]:
                    print(f"{folder.name}: incomplete views: {', '.join(scored['incomplete_views'])}", file=sys.stderr)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                issues += 1
                print(f"{folder.name}: {error}", file=sys.stderr)
    return bool(issues)


def report_row(scored, specialists):
    record, removed, paired = (scored[key] or {} for key in ("record", "record_removed", "paired"))
    limits = metrics.effective_interval(record.get("lo"), record.get("hi"),
                                        record.get("exact_lo"), record.get("exact_hi"))
    standing = paper.standing(record.get("score"), limits, specialists.get(scored["test"], ()),
                              scored["direction"])
    if record.get("standing_eligible") is False and standing["n_published"]:
        standing.update(standing="no valid sequence", n_outranked=0, share=0.0,
                        share_lo=0.0 if limits[0] is not None else None,
                        share_hi=0.0 if limits[1] is not None else None)
    return {
        **{key: scored[key] for key in ("model", "test", "title", "metric", "direction", "baseline")},
        **{key: record.get(key) for key in ("score", "lo", "hi", "exact_lo", "exact_hi",
                                           "units", "answered", "parsed", "unparseable", "rejected",
                                           "skill", "position", "above_floor", "valid_units",
                                           "invalid_units", "standing_eligible")},
        **standing,
        "version": scored.get("version"),
        "strict_mapping_score": scored.get("strict_mapping", {}).get("record", {}).get("score"),
        "excluding_conflicts_score": scored.get("excluding_conflicts", {}).get("record", {}).get("value"),
        **{f"removed_{key}": removed.get(key) for key in ("score", "lo", "hi", "exact_lo", "exact_hi",
                                                         "units", "valid_units", "invalid_units",
                                                         "standing_eligible")},
        **{f"paired_{key}": paired.get(key) for key in ("diff", "lo", "hi", "units", "verdict")},
        "test_period": ("paper post-training" if scored["test"] in (paper.WATER, paper.CONTACTS) else "standard"),
        "incomplete_views": ",".join(scored["incomplete_views"]),
    }


def markdown_table(rows):
    def number(value):
        return "—" if value is None else f"{value:.6g}"

    def interval(row, value, lo, hi, exact_prefix=None):
        exact = () if exact_prefix is None else (row.get(f"{exact_prefix}exact_lo"),
                                                 row.get(f"{exact_prefix}exact_hi"))
        low, high = metrics.effective_interval(row.get(lo), row.get(hi), *exact)
        return number(row[value]) + (f" [{number(low)}, {number(high)}]" if low is not None else "")

    headers = ("Benchmark", "Test period", "Metric", "Record score [95% CI]", "Trivial baseline",
               "Normalized score", "Specialist standing", "Record removed [95% CI]",
               "Paired gain [95% CI]", "Incomplete views")
    cells = [headers, ("---",) * len(headers)]
    for row in rows:
        standing = f"{row['standing']} ({row['n_outranked']}/{row['n_published']})" if row.get("standing") else "—"
        cells.append((
            row["test"], row["test_period"], row["metric"], interval(row, "score", "lo", "hi", ""),
            number(row["baseline"]), number(row["skill"]), standing,
            interval(row, "removed_score", "removed_lo", "removed_hi", "removed_"),
            interval(row, "paired_diff", "paired_lo", "paired_hi"),
            row["incomplete_views"] or "—",
        ))
    return "".join("| " + " | ".join(value.replace("|", r"\|") for value in line) + " |\n" for line in cells)


def report(args):
    work = output_path(args.work)
    scored = []
    issues = False
    for folder, run in staged_runs(work, args.name):
        path = run / "score.json"
        if path.is_file():
            scored.append(paper.tool().load_json(path))
        else:
            print(f"Cannot proceed - required data file not found: {path}", file=sys.stderr)
            issues = True
    if not scored:
        raise ValueError(f"{work}: no scored runs named {args.name}")
    with scratch(work):
        try:
            specialists = revision.references(R2)
        except FileNotFoundError as error:
            print(error, file=sys.stderr)
            specialists = {}
            issues = True
        rows = [report_row(row, specialists) for row in scored]
        reports = owned_child(work, "reports")
        folder = owned_child(reports, args.name)
        folder.mkdir(parents=True, exist_ok=True)
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        rb = paper.tool()
        csv_path = owned_child(folder, "report.csv")
        md_path = owned_child(folder, "report.md")
        rb.atomic_write(csv_path, stream.getvalue().encode())
        rb.atomic_write(md_path, markdown_table(rows).encode())
    print(f"{len(rows)} benchmarks: {csv_path}, {md_path}")
    return issues


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    verify_help = "require and verify all source files listed by the conversion"
    parser.add_argument("--verify-sources", action="store_true", help=verify_help)
    commands = parser.add_subparsers(dest="action", required=True)
    prompts = commands.add_parser("prompts", help="export sampled prompts as JSONL")
    prompts.add_argument("--verify-sources", action="store_true", default=argparse.SUPPRESS, help=verify_help)
    prompts.add_argument("conversion_dir", type=Path)
    prompts.add_argument("--out", type=Path, required=True)
    prompts.set_defaults(handler=export_prompts)
    for action, help_text, handler in (
        ("run", "collect answers from a local command", collect),
        ("import", "collect answers from a JSONL file", collect),
        ("score", "score a staged benchmark or all runs for a model", score_runs),
        ("report", "write the cross-benchmark CSV and Markdown tables", report),
    ):
        sub = commands.add_parser(action, help=help_text)
        if action != "report":
            sub.add_argument("--verify-sources", action="store_true", default=argparse.SUPPRESS, help=verify_help)
        if action in ("run", "import"):
            sub.add_argument("conversion_dir", type=Path)
        elif action == "score":
            sub.add_argument("conversion_dir", type=Path, nargs="?",
                             help="source or staged conversion directory, or its benchmark ID")
        sub.add_argument("--work", type=Path, required=True)
        sub.add_argument("--name", type=name_arg, required=True)
        sub.set_defaults(handler=handler)
        if action == "run":
            sub.add_argument("--command", required=True)
            sub.add_argument("--workers", type=positive_int, default=1)
            sub.add_argument("--views", type=views_arg, default=tuple(PUBLIC_VIEWS.values()))
        if action == "import":
            sub.add_argument("--answers", type=Path, required=True)
    return parser, parser.parse_args(argv)


def main(argv=None):
    parser, args = arguments(argv)
    if sys.version_info < (3, 10):
        parser.exit(1, "rawbench-eval: Python 3.10 or newer is required by the frozen tool\n")
    try:
        if not paper.CHECKOUT_ONLY:
            paper.require_data()
        if args.action == "report" and args.verify_sources:
            raise ValueError("--verify-sources applies to prompts, run, import, and score")
        return int(args.handler(args) or 0)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        if paper.CHECKOUT_ONLY and "required data file not found" in str(error):
            parser.exit(1, f"rawbench-eval: {error}\nUse the extracted archive conversion directory and set "
                           "RAWSCI_DATA to its archive root. Rebuild restricted tasks first (REBUILD.tsv).\n")
        parser.exit(1, f"rawbench-eval: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
