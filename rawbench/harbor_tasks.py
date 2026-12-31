#!/usr/bin/env python3
"""Materialize self-contained Harbor tasks from RawSci-Bench conversions."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
import evaluate as ev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCHMARKS = ROOT / "benchmarks"
BASE = "python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2"
rb = ev.paper.tool()
# The initial immutable packages are also members of the expanded dataset.
ORIGINAL = set(re.findall(r'^name = "rawsci-bench/([^"]+)"$',
                          (ROOT / "hub/2.0.0/dataset.toml").read_text(), re.MULTILINE)) - {"rawsci-bench"}


def catalogue():
    with (BENCHMARKS / "LICENCES.tsv").open(encoding="utf-8") as src:
        licenses = {r["conversion"]: r for r in csv.DictReader(src, delimiter="\t")}
    with (ROOT / "data/tests.csv").open(encoding="utf-8") as src:
        return {r["test"]: licenses[r["test"]] for r in csv.DictReader(src)}


def folder_for(task):
    if ev.paper.CHECKOUT_ONLY:
        return BENCHMARKS / "tasks" / task
    return ev.paper.FROZEN / "conversions" / task


def scorer_files(task, card):
    if "scorer" not in card["metric"]:
        return []
    if task == "w6-flusight":
        return ["scorer.py"]  # Use the complete-panel Python scorer only inside Harbor.
    # These upstream metrics are supplied only by a private rebuild.
    extra = {
        "w6-tape": ("source/official-metric.py",),
        "w8-isic2018-task3": ("source/isic_challenge_scoring/metrics.py",),
    }.get(task, ev.paper.SCORER_INPUTS.get(task, ()))
    if task == "w6-rxnmapper-v2":
        extra = [r["path"] for r in card["source"]["files"] if r["path"].startswith("source/atommap_eval/")]
    return ["scorer.py", *extra]


def availability(task, license_info):
    folder = folder_for(task)
    if not (folder / "prompts.jsonl").is_file() and license_info["redistributable"] != "yes":
        return "rebuild locally (REBUILD.tsv)"
    if not (folder / "card.json").is_file():
        return "needs archive"
    card = rb.load_json(folder / "card.json")
    names = ["prompts.jsonl", "grading.json", "checks.json", *scorer_files(task, card)]
    if not all((folder / name).is_file() for name in names):
        return "needs archive"
    for line in (folder / "prompts.jsonl").read_bytes().splitlines():
        for entry in json.loads(line).get("attachments", ()):
            if not (folder / "attachments" / entry["path"]).is_file():
                return "needs archive"
    if task != "w6-flusight" and ((folder / "scorer_requirements.txt").is_file()
                                  or task == "w8-casmi-2016-cat1-resumed"):
        return "opt-in (--task, pip)"
    return "ready"


def load(task):
    folder = folder_for(task)
    expected = rb.load_json(BENCHMARKS / "tasks" / task / "checks.json")
    conv = ev.load(folder)
    if (conv["card"]["id"] != task or rb.sha_file(folder / "card.json") != expected["card_sha256"]
            or any(conv["checks"][k] != expected[k] for k in ("prompts_sha256", "grading_sha256"))):
        raise ValueError(f"{task}: source differs from the frozen conversion")
    return ev.upgrade(conv)


def public_records(conv, view, inputs):
    records, ids = [], {}
    for row in conv["prompts"]:
        if row["view"] != ev.PUBLIC_VIEWS[view]:
            continue
        uid = row["item_id"]
        attachments = []
        for entry in row.get("attachments", ()):
            src = rb.attachment_path(conv["folder"], entry["path"])
            name = entry["sha256"] + src.suffix.lower()
            if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|jpeg|webp)", name) or src.name in row["prompt"]:
                raise ValueError("unsafe or identifying attachment name")
            shutil.copyfile(src, inputs / name)
            if rb.sha_file(inputs / name) != entry["sha256"]:
                raise ValueError("changed attachment")
            attachments.append(f"/app/inputs/{name}")
        prompt = re.sub(r"^Unit u[0-9]+:", "Unit:", row["prompt"])
        # Only the agent track permits local tools. Retain the scientific
        # question, response grammar and original record verbatim.
        prompt = prompt.replace(" Do not use tools, code or the internet.", "")
        payload = [row["task_id"], row["version"], view, uid, prompt, attachments]
        token = hashlib.sha256(rb.json_bytes(payload)).hexdigest()[:20]
        ids[token] = uid
        records.append(dict(unit=token, prompt=prompt, attachments=attachments))
    if len(records) != len(ids) or len(set(ids.values())) != len(ids) or set(ids.values()) != set(conv["units"]):
        raise ValueError("inconsistent prompt and key sets")
    records.sort(key=lambda r: r["unit"])
    (inputs / "records.jsonl").write_bytes(rb.jsonl_bytes(records))
    return dict(sorted(ids.items()))


def solution(card, units, ids):
    target = card["target"]
    for token, uid in ids.items():
        u = units[uid]
        value = rb.example_answer(card, {target["column"]: u["target"]}, u.get("candidates", ()))
        answer = f"ANSWER:\n{value}\nEND" if target["type"] == "structured" else f"ANSWER: {value}"
        yield dict(unit=token, answer=answer)


def script(path, body):
    path.write_text("#!/bin/sh\nset -eu\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)


def package_scorer(conv, tests):
    card, folder = conv["card"], conv["folder"]
    for src in (HERE / "harbor/verify.py", HERE / "rawbench.py", ROOT / "scripts/analysis/paper_parser.py",
                ROOT / "scripts/revision/metrics.py"):
        shutil.copyfile(src, tests / src.name)
    native = scorer_files(card["id"], card)
    if native:
        shutil.copyfile(HERE / "rawbench_scorer.py", tests / "rawbench_scorer.py")
        (tests / "conversion").mkdir()
        if card["id"] == "w8-jarvis-dft":
            (tests / "conversion/card.json").write_bytes(rb.json_bytes({"bars": card["bars"]}))
    if card["id"] == "w6-flusight":
        shutil.copyfile(HERE / "harbor/flusight.py", tests / "conversion/scorer.py")
        return ""
    for name in native:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"invalid scorer input: {name}")
        dest = tests / "conversion" / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        source = folder / name
        if card["id"] == "w3-stargazer-easy" and name == "source/benchmark.jsonl":
            wanted = {u["meta"]["source_task"] for u in conv["units"].values()}
            selected = [line for line in source.read_bytes().splitlines() if json.loads(line)["task_id"] in wanted]
            if len(selected) != len(wanted) or {json.loads(line)["task_id"] for line in selected} != wanted:
                raise ValueError("incomplete Stargazer source")
            dest.write_bytes(b"\n".join(selected) + b"\n")
        elif card["id"] == "w6-nmrarena" and name == "source/data_analysis.ipynb":
            notebook = rb.load_json(source)
            for cell in notebook["cells"]:
                if "outputs" in cell:
                    cell.update(outputs=[], execution_count=None)
            dest.write_bytes(rb.json_bytes(notebook))
        else:
            shutil.copyfile(source, dest)
    req = folder / "scorer_requirements.txt"
    if req.is_file():
        pins = [line.strip() for line in req.read_text().splitlines() if line.strip() and not line.startswith("#")]
    elif card["id"] == "w8-casmi-2016-cat1-resumed":
        pins = ["rdkit==2026.9.2"]
    else:
        return ""
    if not all(re.fullmatch(r"[\w.-]+==[\w.+-]+", pin) for pin in pins):
        raise ValueError(f"expected pinned requirements in {req}")
    (tests / "requirements.txt").write_text("\n".join(pins) + "\n")
    setup = ""
    if card["id"] == "w3-stargazer-easy":
        # REBOUND ships as source on some Linux architectures.
        setup = ("RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev "
                 "&& apt-get clean && rm -rf /var/lib/apt/lists/*\n")
    if "torch==2.10.0" in pins:
        # PyPI's x86_64 wheel would pull in CUDA on CPU-only machines.
        setup += ('RUN if [ "$(uname -m)" = x86_64 ]; then pip install --no-cache-dir --no-deps '
                  '--index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu; fi\n')
    (tests / "Dockerfile").write_text(
        f"FROM {BASE}\nWORKDIR /app\nCOPY requirements.txt /tmp/\n{setup}"
        "RUN pip install --no-cache-dir -r /tmp/requirements.txt\n"
        # With its own Dockerfile, Harbor expects the tests to be baked in.
        "COPY . /tests/\n")
    return '\n[verifier.environment]\nnetwork_mode = "no-network"\ncpus = 1\nmemory_mb = 4096\n'


def license_url(label):
    if "CC BY 4.0" in label or "Creative Commons Attribution 4.0" in label:
        return "https://creativecommons.org/licenses/by/4.0/"
    if "Open Data Commons Attribution" in label:
        return "https://opendatacommons.org/licenses/by/1-0/"
    if "CC0" in label:
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    return ""


def build(task, license_info, view, out):
    conv = load(task)
    card, units = conv["card"], conv["units"]
    metric = card["metric"]
    direction = metric["direction"]
    best = metric.get("best", 1.0 if direction == "higher" else 0.0)
    floor = (card["bars"].get("floor") or {}).get("score")
    if floor is None:
        floor = conv["checks"]["floor"]["score"]
    _, best, floor, _ = ev.metrics.corrected_bars(card, units, rb, (direction, best, floor, None))
    if not math.isfinite(floor) or not (best > floor if direction == "higher" else best < floor):
        raise ValueError(f"{task}: invalid normalization")
    slug = task if view == "record" else task + "-record-removed"
    dest = out / slug
    env, tests, oracle = dest / "environment", dest / "tests", dest / "solution"
    inputs = env / "inputs"
    inputs.mkdir(parents=True)
    tests.mkdir()
    oracle.mkdir()
    ids = public_records(conv, view, inputs)
    simulated = task == "w3-stargazer-easy"
    spec = dict(card={k: card[k] for k in ("id", "version", "target", "metric")},
                units={uid: {k: v for k, v in u.items() if k != "source_id"} for uid, u in units.items()},
                ids=ids, view=view, baseline=floor, best=best, simulated_source=simulated)
    (tests / "private.json").write_bytes(rb.json_bytes(spec))
    (oracle / "answers.jsonl").write_bytes(rb.jsonl_bytes(solution(card, units, ids)))
    script(oracle / "solve.sh", 'mkdir -p /logs/artifacts\ncp "$(dirname "$0")/answers.jsonl" /logs/artifacts/answers.jsonl')
    script(tests / "test.sh", 'exec python3 -B /tests/verify.py')
    instructions = "instruction-simulated.md" if simulated else "instruction.md"
    shutil.copyfile(HERE / "harbor" / instructions, dest / "instruction.md")
    notices = HERE / "harbor/notices" / task
    if notices.is_dir():
        shutil.copytree(notices, tests / "notices")
    image_tools = ("RUN pip install --no-cache-dir Pillow==13.0.0\n"
                   if any(p.name != "records.jsonl" for p in inputs.iterdir()) else "")
    shutil.copyfile(ROOT / "LICENSE", dest / "LICENSE")
    # Terminus needs a terminal before the first model call, while network
    # access is already disabled. Install all runtime tools at image build.
    (env / "Dockerfile").write_text(
        f"FROM {BASE}\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends tmux asciinema "
        "&& apt-get clean && rm -rf /var/lib/apt/lists/*\n"
        f"{image_tools}WORKDIR /app\nCOPY inputs/ /app/inputs/\n")
    notice = {"w4-tu-next-residue": "tu", "w8-proteingym-substitutions": "proteingym",
              "w9-proteingym-clinical": "proteingym"}.get(task)
    if notice:
        shutil.copyfile(HERE / f"harbor/{notice}.LICENSE", dest / "DATA-LICENSE")
    # Harbor omits license files at the task root from downloaded archives.
    # Keep them in the verifier too, outside the agent's input directory.
    for filename in ("LICENSE", "DATA-LICENSE"):
        if (dest / filename).is_file():
            shutil.copyfile(dest / filename, tests / filename)
    verifier = package_scorer(conv, tests)
    url = license_url(license_info["card_license"]) or license_info["evidence_url"]
    if task not in ORIGINAL:
        label = license_info["card_license"].lower().replace("-", " ")
        if "cc by 4.0" in label or "creative commons attribution 4.0" in label:
            url = "https://creativecommons.org/licenses/by/4.0/"
        if task == "w6-moleculeace-ar":
            url = "https://creativecommons.org/licenses/by-sa/3.0/"
    attribution = ""
    if task == "w8-flip-meltome-mixed":
        attribution = 'attribution = "Jarzab et al. (2020), Meltome atlas, https://doi.org/10.1038/s41592-020-0801-4"\n'
    version = "2.0.0" if task in ORIGINAL else "2.1.0"
    (dest / "task.toml").write_text(f'''schema_version = "1.4"

[task]
name = "rawsci-bench/{slug}"
version = "{version}"
description = {json.dumps(card["title"])}

[metadata]
view = "{view}"
units = {len(ids)}
simulated_source = {str(simulated).lower()}
source = {json.dumps(card["source"]["name"])}
source_url = {json.dumps(card["source"]["url"])}
data_url = {json.dumps(card["source"].get("data_url", ""))}
data_license = {json.dumps(license_info["card_license"])}
license_url = {json.dumps(url)}
{attribution}adaptation = "RawSci-Bench R2 Harbor prompts and sampled records"
redistributable = {json.dumps(license_info["redistributable"])}

[agent]
timeout_sec = 3600

[environment]
network_mode = "no-network"
cpus = 1
memory_mb = 2048

[verifier]
environment_mode = "separate"
timeout_sec = 900
{verifier}'''.rstrip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    make = commands.add_parser("build")
    select = make.add_mutually_exclusive_group()
    select.add_argument("--task", action="append", help="benchmark ID, repeatable (default: ready public tasks)")
    select.add_argument("--public", action="store_true", help="all redistributable tasks, including pip verifiers")
    make.add_argument("--view", choices=ev.PUBLIC_VIEWS, default="record")
    make.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if not ev.paper.CHECKOUT_ONLY:
            ev.paper.require_data()
        tasks = catalogue()
        selected = list(dict.fromkeys(getattr(args, "task", None) or tasks))
        for name in selected:
            if name not in tasks:
                raise ValueError(f"unknown benchmark: {name}")
        states = {t: availability(t, tasks[t]) for t in selected}
        if args.command == "list":
            print("benchmark\tstatus\tredistributable")
            for t in selected:
                print(f"{t}\t{states[t]}\t{tasks[t]['redistributable']}")
            return
        if not args.task:
            selected = [t for t in selected if tasks[t]["redistributable"] == "yes"
                        and (args.public or states[t] == "ready")]
        if not selected:
            raise ValueError("no tasks ready; check RAWSCI_DATA and run list")
        for t in selected:
            if states[t] != "ready" and not states[t].startswith("opt-in"):
                raise ValueError(f"{t}: {states[t]}. Check RAWSCI_DATA or run list.")
        out = args.out.expanduser().absolute()
        if out.exists() or out.is_symlink():
            raise ValueError(f"output already exists: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            bundle = Path(tmp) / "tasks"
            for t in selected:
                if tasks[t]["redistributable"] != "yes":
                    print(f"{t}: local use only; do not redistribute", file=sys.stderr)
                build(t, tasks[t], args.view, bundle)
            bundle.rename(out)
        print(f"Built {len(selected)} tasks in {out}")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"rawsci-harbor: {exc}\n")


if __name__ == "__main__":
    main()
