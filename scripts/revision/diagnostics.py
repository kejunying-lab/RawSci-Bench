#!/usr/bin/env python3
"""Offline record-view replay and paired diagnostics for four RawSci tasks.

The legacy native environments and scorers are used on both sets of answers.
Only the archived simulated Stargazer submissions get an epoch sensitivity.
"""

import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

RXN = "w6-rxnmapper-v2"
STAR = "w3-stargazer-easy"
HERG = "w9-tdc-herg"
IUPAC = "chemllmbench-iupac"
RULES = {
    RXN: ("published_graph_match", "graph_match_and_molecules_and_maps"),
    HERG: ("auroc", "auroc_excluding_conflicting_inputs"),
    IUPAC: ("exact", "reviewed_initial_capitals"),
    STAR: ("native_epoch", "time_zero_to_first_observation"),
}
# Reviewed lexical changes only. Never fold case in element or stereo symbols.
CAPITALS = {
    "pubchem-cid-105769007": (4, "cyclo"),
    "pubchem-cid-116763350": (5, "methoxy"),
    "pubchem-cid-149881055": (2, "azido"),
    "pubchem-cid-291604": (0, "ethyl"),
    "pubchem-cid-54526621": (2, "cyano"),
    "pubchem-cid-77578958": (12, "amino"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reactions(units, answers, observations, **_):
    import scorer
    from rdkit import Chem, rdBase

    options = Chem.SmilesParserParams()
    options.parseName = options.allowCXSMILES = False

    def parse(reaction):
        left, agents, right = reaction.split(">")
        sides, maps = [], []
        for side in (left, agents, right):
            molecules, atoms = Counter(), defaultdict(list)
            for part in side.split(".") if side else ():
                mol = Chem.MolFromSmiles(part, options)
                require(mol is not None and mol.GetNumAtoms(), "invalid molecular SMILES")
                for atom in mol.GetAtoms():
                    atoms[atom.GetAtomMapNum()].append((atom.GetAtomicNum(), atom.GetIsotope()))
                    atom.SetAtomMapNum(0)
                molecules[Chem.MolToSmiles(mol, isomericSmiles=True)] += 1
            sides.append(molecules)
            maps.append(atoms)
        reactants, _, products = maps
        valid = bool(products) and all(
            n > 0 and len(elements) == 1 and reactants.get(n) == elements for n, elements in products.items()
        )
        return sides, valid

    inputs = {i: parse(s)[0] for i, s in observations.items()}
    for i, unit in units.items():
        require(parse(unit["target"]) == (inputs[i], True), f"{i}: inconsistent reference reaction")

    def evaluate(i, answer):
        passed = answer is not None and scorer.score_unit({"key": units[i]["target"], "answer": answer})
        if not passed:
            return [0, 0, ""]
        try:
            sides, valid = parse(answer)
        except (TypeError, ValueError, RuntimeError):
            return [1, 0, "invalid_structure"]
        if sides != inputs[i]:
            return [1, 0, "molecules_changed"]
        return [1, int(valid), "" if valid else "invalid_map"]

    return {"rdkit": rdBase.rdkitVersion, "references_verified": len(inputs)}, {
        m: {i: evaluate(i, a) for i, a in data.items()} for m, data in answers.items()
    }


def stargazer(units, answers, times, historical, **_):
    import rebound
    import scorer
    from stargazer.env import RvEnv

    def score(i, answer):
        if answer is None:
            return 0
        return int(scorer.score_unit({"meta": units[i]["meta"], "answer": answer}))

    for i, unit in units.items():
        task = scorer.tasks_by_id()[unit["meta"]["source_task"]]
        obs, _ = RvEnv(task=task, submission_mode="params_and_model", max_steps=1).reset()
        require(float(obs["times_days"][0]) == times[i], f"{i}: first observation mismatch")
        require(score(i, json.loads(unit["target"])) == 1, f"{i}: simulated reference failed")

    def evaluate(i, answer):
        native = score(i, answer)
        if not historical or answer is None:
            return [native, native, ""]
        shifted = copy.deepcopy(answer)
        try:
            for planet in shifted["planets"]:
                period = planet["P_days"]
                require(period > 0 and math.isfinite(period), "invalid period")
                planet["l_rad"] = (planet["l_rad"] + math.tau * times[i] / period) % math.tau
        except (KeyError, TypeError, ValueError, ArithmeticError):
            return [native, 0, "invalid_orbit"]
        return [native, score(i, shifted), ""]

    return {
        "rebound": rebound.__version__,
        "simulated": True,
        "references_verified": len(units),
        "nonzero_first_times": sum(t != 0 for t in times.values()),
    }, {m: {i: evaluate(i, a) for i, a in data.items()} for m, data in answers.items()}


def native(repo, folder, task, payload):
    env = dict(
        os.environ,
        PYTHONPATH=str(repo / "rawbench"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    python = folder / ".venv/bin/python"
    proc = subprocess.run(
        [
            str(python) if python.is_file() else sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--native",
            task,
        ],
        input=json.dumps(payload, allow_nan=False),
        stdout=subprocess.PIPE,
        check=True,
        text=True,
        cwd=folder,
        env=env,
    )
    return json.loads(proc.stdout)


def conflicts(units, observations):
    groups = defaultdict(list)
    for i, text in observations.items():
        groups[text].append(i)
    return {i for group in groups.values() if len({units[j]["target"] for j in group}) > 1 for i in group}


def reviewed(unit, answer):
    key = unit["target"]
    change = CAPITALS.get(unit["source_id"])
    if change is None:
        return answer
    index, token = change
    require(key.startswith(token, index), f"{unit['source_id']}: changed IUPAC reference")
    variant = key[:index] + key[index].upper() + key[index + 1 :]
    return key if answer == variant else answer


def replay(rb, repo, archive, root, task, paper, historical):
    folder = root / task
    card = rb.load_json(folder / "card.json")
    grading = rb.load_json(folder / "grading.json")
    units = grading["units"]
    keys = rb.stored_keys(card, units)
    prompts = [json.loads(line) for line in (folder / "prompts.jsonl").read_bytes().splitlines()]
    answers, refusals, hashes = {}, {}, {}
    for model in paper:
        run_dir = folder / "runs" / model
        if not historical and (
            not (run_dir / "run.json").exists() or rb.load_json(run_dir / "run.json")["state"] != "completed"
        ):
            continue
        run, rows = rb.read_run(run_dir, prompts, grading)
        group = {i: row for (view, i), row in rows.items() if view == "record"}
        require(
            run["state"] == "completed" and run["alias"] == model and group.keys() == units.keys(),
            f"{run_dir}: incomplete or mismatched record run",
        )
        digest = run["predictions_sha256"]
        if not historical:
            old = rb.load_json(archive / task / "runs" / model / "run.json")
            require(digest != old["predictions_sha256"], f"{run_dir}: copied historical predictions")
        _, accepted = rb.scoring_answers(card, units, group)
        answers[model] = {i: rb.scorer_value(a) for i, a in accepted.items()}
        refusals[model] = {i for i, row in group.items() if row.get("rejected")}
        hashes[model] = digest
    checks = {
        "models": len(answers),
        "reference_units": len(units),
        "unavailable": sorted(paper.keys() - answers.keys()),
    }
    if not answers:
        return [], checks
    original = "historical" if historical else "revised"
    checks["inputs"] = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("card.json", "records.csv", "grading.json", "prompts.jsonl")
    }
    records = {r["id"]: r for r in rb.read_records(folder / "records.csv", card)}
    for i, unit in units.items():
        row = records[unit["source_id"]]
        require(row[card["target"]["column"]] == unit["target"], f"{task}/{i}: changed source key")
    payload = dict(units=units, answers=answers, historical=historical)
    omitted = set()
    if task in (RXN, HERG):
        column = card["observations"][0]["column"]
        observations = {i: records[u["source_id"]][column] for i, u in units.items()}
        if task == HERG:
            omitted = conflicts(units, observations)
            bad = sorted(units[i]["source_id"] for i in omitted)
            pair = ["herg_0065", "herg_0071"]
            require(bad == (pair if historical else []), f"unexpected conflicting hERG inputs: {bad}")
            if not historical:
                require(all(u["source_id"] not in pair for u in units.values()), "retained hERG conflict")
            checks["omitted_sources"] = bad
        else:
            payload["observations"] = observations
    if task == STAR:
        payload["times"] = {
            p["item_id"]: float(p["prompt"].split("uncertainty_m_per_s,instrument\n")[1].split(",")[0])
            for p in prompts
            if p["view"] == "record"
        }
    if task in (STAR, RXN):
        detail, results = native(repo, archive / task, task, payload)
        checks.update(detail)
        checks["scorer_sha256"] = hashlib.sha256((archive / task / "scorer.py").read_bytes()).hexdigest()
    output = []
    for model, data in answers.items():
        changed, gained, lost = {}, [], []
        filtered = {i: a for i, a in data.items() if i not in omitted}
        if task in (STAR, RXN):
            pairs = results[model]
            require(pairs.keys() == data.keys(), f"{task}: native output mismatch")
            values = [sum(row[k] for row in pairs.values()) / len(data) for k in (0, 1)]
            gained = [i for i, (a, b, _) in pairs.items() if b > a]
            lost = [i for i, (a, b, _) in pairs.items() if b < a]
            changed = {i: reason for i, (_, _, reason) in pairs.items() if reason}
        else:
            if task == IUPAC:
                filtered = {i: reviewed(units[i], answer) for i, answer in data.items()}
                gained = [i for i in data if data[i] != filtered[i]]
            values = [
                rb.builtin_estimate(card, units, keys, a, a, replicates=0)["value"] for a in (data, filtered)
            ]
        if historical:
            ref = paper[model]
            require(
                len(data) == int(ref["units"])
                and len(refusals[model]) == int(ref["rejected"])
                and math.isclose(values[0], float(ref["score"]), rel_tol=0, abs_tol=1e-12),
                f"{task}/{model}: paper replay mismatch, got {values[0]} on {len(data)}",
            )
        for k, sample in enumerate((data, filtered)):
            if k and not historical and task in (STAR, HERG):
                continue
            require(values[k] is not None and 0 <= values[k] <= 1, f"{task}/{model}: undefined score")
            correct = "" if task == HERG else round(values[k] * len(sample))
            output.append(
                dict(
                    protocol=original + ("_sensitivity" if k else "_replay"),
                    test=task,
                    model=model,
                    rule=RULES[task][k],
                    simulated=int(task == STAR),
                    score=values[k],
                    units=len(sample),
                    correct=correct,
                    rejected=len(refusals[model] & sample.keys()),
                    excluded=len(units) - len(sample),
                    gained=len(gained) if k else 0,
                    lost=len(lost) if k else 0,
                    predictions_sha256=hashes[model],
                )
            )
        checks[model] = dict(gained=gained, lost=lost, reasons=changed)
    checks.update(
        paper_scores_verified=len(answers) if historical else 0,
        gained=sum(r["gained"] for r in output),
        lost=sum(r["lost"] for r in output),
    )
    checks["totals"] = {}
    for rule in RULES[task]:
        rows = [r for r in output if r["rule"] == rule]
        if rows:
            fields = ["units", "excluded", "rejected"] + (["correct"] if task != HERG else [])
            checks["totals"][rule] = {key: sum(r[key] for r in rows) for key in fields}
    return output, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "experiment", "output", "revised"):
        parser.add_argument("--" + name, type=Path, required=name != "revised")
    args = parser.parse_args()
    repo = args.repo.resolve()
    archive = args.experiment.resolve() / "conversions"
    sys.path[:0] = [str(repo / "rawbench"), str(repo / "scripts/analysis")]
    import rawbench as rb
    from paper_parser import install

    install(vars(rb))
    os.environ.pop("RAWBENCH_REJECTED", None)  # Reproduce paper rejection floors.
    with (repo / "data/standing.csv").open(newline="") as stream:
        paper = [row for row in csv.DictReader(stream) if row["condition"] == "record"]
    rows, checks = [], {}
    if args.revised:
        require(args.revised.resolve() != archive, "expected a separate revised conversions folder")
    for root in [archive] + ([args.revised.resolve()] if args.revised else []):
        historical = root == archive
        require(root.is_dir(), f"Cannot proceed - required data file not found: {root}")
        for task in RULES:
            if not historical and not (root / task / "card.json").is_file():
                continue
            models = {r["model"]: r for r in paper if r["test"] == task}
            if not historical:
                with (repo / "data/scores.csv").open() as f:
                    models.update(
                        {
                            r["model"]: r
                            for r in csv.DictReader(f)
                            if r["condition"] == "record" and r["test"] == task
                        }
                    )
            require(models, f"{task}: no paper models")
            scores, check = replay(rb, repo, archive, root, task, models, historical)
            rows.extend(scores)
            checks.setdefault("historical" if historical else "revised", {})[task] = check
    output = args.output.resolve() / "data"
    require(
        archive not in output.parents and args.experiment.resolve() not in output.parents,
        "write diagnostics outside the archived experiment",
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "diagnostic_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "diagnostic_checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    print(
        f"Verified {sum(t['paper_scores_verified'] for t in checks['historical'].values())} paper scores"
        f" and wrote {len(rows)} rows to {output / 'diagnostic_scores.csv'}"
    )


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    if len(sys.argv) == 3 and sys.argv[1] == "--native":
        sys.path.insert(0, str(Path.cwd()))
        evaluate = {RXN: reactions, STAR: stargazer}[sys.argv[2]]
        json.dump(evaluate(**json.load(sys.stdin)), sys.stdout, allow_nan=False)
    else:
        main()
