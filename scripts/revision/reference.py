"""Align per-task frozen score caches with the archived eight-model analysis."""

import argparse
import csv
from collections import Counter
import json
import math
from pathlib import Path
import shutil
from prepare import check


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    rows = table(repo / "data/standing.csv")
    check(len(rows) == len({(r["test"], r["model"]) for r in rows}) == 469, "panel mismatch")
    export = {c["id"]: c["scores"] for c in json.loads(args.export.read_text())["conversions"]}
    pending = {}
    changes = Counter()
    for row in rows:
        t, m = row["test"], row["model"]
        path = repo / "benchmarks/tasks" / t / "scores.json"
        if path not in pending:
            pending[path] = json.loads(path.read_text())
        data = pending[path]
        score = export[t][m]
        value = score["views"]["record"]["value"]
        check(math.isclose(value, float(row["score"]), abs_tol=1e-12), f"{t}/{m}: published score mismatch")
        check(data["task_id"] == t and score["state"] == "completed", f"{t}/{m}: missing completion")
        old = data["models"].get(m)
        if old != score:
            changes[
                "added" if not old else "score" if value != old["views"]["record"]["value"] else "metadata"
            ] += 1
            data["models"][m] = score
    for path, data in pending.items():
        if json.loads(path.read_text()) != data:
            path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        check(json.loads(path.read_text()) == data, str(path))
    print("frozen rows verified", len(rows), dict(changes))
    standing = json.loads((repo / "data/paper_numbers.json").read_text())["standing"]
    common = {x["model"]: x for x in table(repo / "data/common_summary.csv") if x["cohort"] == "main_suite"}
    names = {
        "claude-fable-5-2": "Claude Fable 5.2",
        "claude-opus-5-5": "Claude Opus 5.5",
        "gpt-6.3-astra": "GPT-6.3 Astra",
        "gpt-6.2-astra": "GPT-6.2 Astra",
        "gpt-6.2-sol": "GPT-6.2 Sol",
        "gemini-4-neon": "Gemini 4 Neon",
        "gemini-4-hydrogen": "Gemini 4 Hydrogen",
        "gemini-3.8-flash": "Gemini 3.8 Flash",
    }

    def line(m):
        s = standing[m]
        vals = ["Best of eight", "", "", ""]
        if m in names:
            row = common[m]
            vals = [
                names[m],
                row["tests"],
                row["above_floor"] + " of " + row["floor_defined"],
                row["median_skill"],
            ]
        vals.extend(
            str(s[k])
            for k in (
                "outranks_all",
                "outranks_half_or_more",
                "outranks_at_least_one",
                "benchmarks_with_list",
            )
        )
        return "| " + " | ".join(vals) + " |"

    f = repo / "README.md"
    doc = f.read_text()
    before, after = doc.split("| Claude Fable 5.2 |", 1)
    after = after[after.index("\n\nThe specialist columns") :]
    doc = before + "\n".join(line(m) for m in [*names, "best_of_seven"]) + after
    doc = doc.replace("## Results of seven models", "## Frozen results of eight models")
    doc = doc.replace("The best of the seven models", "The best of the eight models")
    doc = doc.replace(
        " The Gemini models were tested on the text benchmarks because their client accepts text alone.", ""
    )
    doc = doc.replace(
        " For the seven models above, one\nbenchmark (40 calls) cost a median of US$0.37 to US$3.81 at list price.",
        "",
    )
    doc = doc.replace(
        "a trivial baseline that disregards the record",
        "a baseline (input-dependent for EternaBench and RXNMapper)",
    )
    doc = doc.replace("Interval above the trivial baseline", "Interval above baseline")
    note = json.loads(Path(__file__).with_name("fields.json").read_text())["readme"]
    if note not in doc:
        doc = doc.replace("## Frozen results of eight models", "## Frozen results of eight models\n\n" + note)
    f.write_text(doc)
    target = repo / "benchmarks/revisions/R2"
    pre = json.loads((args.work / "preflight.json").read_text())
    check(not pre["errors"] and len(pre["verified"]) == 14, "incomplete build")
    licences = {
        r["conversion"]: r["redistributable"]
        for r in csv.DictReader((repo / "benchmarks/LICENCES.tsv").open(), delimiter="\t")
    }
    for r in pre["verified"]:
        t = r["task"]
        out = target / "tasks" / t
        out.mkdir(parents=True, exist_ok=True)
        src = args.work / "conversions" / t
        for name in ["card.json", "checks.json", "grading.json", "prompts.jsonl"]:
            if name in ("grading.json", "prompts.jsonl") and (
                licences.get(t) != "yes" or not (repo / "benchmarks/tasks" / t / name).exists()
            ):
                continue
            shutil.copyfile(src / name, out / name)
    shutil.copyfile(args.work / "preflight.json", target / "preflight.json")
    shutil.copytree(
        args.work / "corrected/benchmarks/specialists", target / "specialists", dirs_exist_ok=True
    )
    shutil.copyfile(args.work / "corrected/data/specialist_changes.json", target / "specialist_changes.json")
    print(
        "public cards",
        len(list(target.glob("tasks/*/card.json"))),
        "public prompt files",
        len(list(target.glob("tasks/*/prompts.jsonl"))),
    )


if __name__ == "__main__":
    main()
