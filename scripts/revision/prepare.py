"""Build a separate, blinded rendering of the original RawSci samples."""

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
MOUSE = "genomic-benchmarks-mouse-enhancers"
EURO = "w8-geobench-eurosat-rgb"
IUPAC = "chemllmbench-iupac"
STAR = "w3-stargazer-easy"
RNA = ("w8-archiveii-full", "w8-bprna-new", "w8-bprna-ts0-macro")
LENGTH = ("w6-bend", "w6-tape")
TASKS = (
    STAR,
    MOUSE,
    EURO,
    *LENGTH,
    IUPAC,
    "w8-cafa3-mfo-nk",
    *RNA,
    "w6-eternabench",
    "w6-rxnmapper-v2",
    MOUSE + "-k8",
    IUPAC + "-k8",
)
VERSION = "R2.20261224"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def revised(card):
    text = json.loads((HERE / "fields.json").read_text())
    base = card["id"].removesuffix("-k8")
    check(card["id"] in TASKS and "presentation" not in card, "not a frozen card")
    card["version"] += "." + VERSION
    view = card["presentation"] = {"blind": True}
    if base in (MOUSE, EURO):
        view["shuffle_seed"] = 20261224
    if base in LENGTH:
        view["length_column"] = "sequence"
        card["target"]["instructions"] += " " + text["length"]
    if base == STAR:
        card["context"] = text["star_context"]
        old = "(mean longitude at time zero in radians)"
        check(old in card["target"]["instructions"], "unknown orbital convention")
        card["target"]["instructions"] = card["target"]["instructions"].replace(old, text["star_phase"])
        card["question_text"] += " " + text["star_rules"]
    label = {
        IUPAC: "iupac",
        "w8-cafa3-mfo-nk": "cafa",
        "w6-eternabench": "eterna",
        "w6-rxnmapper-v2": "rxn",
        **dict.fromkeys(RNA, "rna"),
    }.get(base)
    if label:
        card["question_text"] += " " + text[label]
    return card


def build(rb, origin, destination):
    card = revised(rb.load_json(origin / "card.json"))
    task = card["id"]
    if not destination.exists():
        destination.mkdir(parents=True)
    if (destination / "runs").exists():
        check(rb.load_json(destination / "card.json") == card, f"{task}: cannot change a started run")
    else:
        skip = {
            "runs",
            "card.json",
            "prompts.jsonl",
            "grading.json",
            "checks.json",
            "scores.json",
            "PROMPT_SAMPLE.md",
            "delivery-checks.json",
            "control_checks.json",
            "prompt_verification.json",
            "prepare.py",
            "__pycache__",
        }
        for src in origin.iterdir():
            dest = destination / src.name
            if src.name in skip or src.name.startswith(("matched", "extraction", "metric-plan")):
                continue
            if src.name == ".venv":
                if not dest.exists():
                    dest.symlink_to(src.resolve(), target_is_directory=True)
            elif src.is_dir():
                if not dest.exists():
                    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif not dest.exists():
                shutil.copy2(src, dest)
        rb.atomic_write(destination / "card.json", rb.json_bytes(card))
        allow = rb.load_json(origin / "checks.json").get("allow_missing_specialist") is True
        rb.evaluate(destination, mode="build", allow_missing=allow)
    card, prompts, grading, checks = rb.verified_conversion(destination)
    old = rb.load_json(origin / "grading.json")["units"]
    units = grading["units"]

    def by_source(u):
        return {v["source_id"]: v for v in u.values()}

    check(
        len(by_source(old)) == len(units) == len(old) and by_source(old) == by_source(units),
        f"{task}: sample or key drift",
    )
    check(rb.sha_file(origin / "records.csv") == checks["records_sha256"], "source drift")
    check(all(not re.search(r"(?im)^Unit\s+u\d+\s*:", r["prompt"]) for r in prompts), "ordinal exposed")
    if "shuffle_seed" in card["presentation"]:
        keys = [u["target"] for u in units.values()]
        check(sum(a != b for a, b in zip(keys, keys[1:])) >= len(set(keys)), "contiguous class blocks")
        check([u["target"] for u in old.values()] != keys, "same key order")
    if task in LENGTH:
        for row in prompts:
            check(row["sequence_length"] == len(units[row["item_id"]]["target"]), "target length mismatch")
            check(
                str(row["sequence_length"]) in row["prompt"] and "{length}" not in row["prompt"],
                "missing length",
            )
    if task == STAR:
        import subprocess

        subprocess.run([str(destination / ".venv/bin/python"), "-B", "-c", "import rebound"], check=True)
        check(
            all(
                "time zero" not in r["prompt"] and "first listed observation" in r["prompt"] for r in prompts
            ),
            "ambiguous epoch",
        )
    return dict(
        task=task,
        version=card["version"],
        units=len(units),
        prompts=len(prompts),
        original_prompts=rb.sha_file(origin / "prompts.jsonl"),
        **{key: checks[key] for key in ("card_sha256", "records_sha256", "grading_sha256", "prompts_sha256")},
    )


def main():
    parser = argparse.ArgumentParser()
    for k in ("repo", "experiment", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve() / "rawbench"))
    import rawbench as rb

    source, target = args.experiment.resolve() / "conversions", args.output.resolve() / "conversions"
    check(source != target, "output must be separate")
    results, errors = [], {}
    for task in TASKS:
        try:
            results.append(build(rb, source / task, target / task))
            print("verified", task, results[-1]["units"], flush=True)
        except Exception as exc:
            errors[task] = str(exc)
            print("FAILED", task, str(exc)[:520], flush=True)
    rb.atomic_write(args.output / "preflight.json", rb.json_bytes(dict(verified=results, errors=errors)))
    check(not errors, f"{len(errors)} conversions failed")


if __name__ == "__main__":
    main()
