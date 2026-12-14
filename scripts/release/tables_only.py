#!/usr/bin/env python3
"""Rebuild the manuscript tables from the packaged score intermediates."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("RAWSCI_RELEASE", CODE.parent)).resolve()
STEPS = (
    ("core", ("analysis/build_tables.py",)),
    ("common_summary", ("@audit", "common_summary")),
    ("dropped_sensitivity", ("@audit", "dropped_sensitivity")),
    ("specialist_spectrum", ("@audit", "specialist_spectrum")),
    ("client_budgets", ("@audit", "client_budgets")),
    ("model_prices", ("@prices",)),
    ("costs", ("analysis/model_costs.py", "--paper-only")),
    ("opus5_reference_costs", ("analysis/opus5_reference_cost.py",)),
    ("fallback", ("analysis/fallback_units.py",)),
    ("strong_baselines", ("@audit", "strong_baselines")),
    ("paired_specialist", ("@audit", "paired_specialist")),
    ("channel_controls", ("@audit", "channel_controls")),
    ("recall_cues", ("@supplement", "recall")),
    ("untested_runs", ("@supplement", "missing_runs")),
    ("supplements", ("analysis/round_supplements.py",)),
    ("paper_numbers", ("analysis/paper_numbers.py",)),
)


def files(data):
    return {p.name: p for p in sorted(data.iterdir()) if p.suffix in {".csv", ".json", ".md"}}


def local(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    data = work / "data"
    data.mkdir()
    expected = files(args.compare or ROOT / "data")
    # Published tables form upstream inputs for other scripts. Track separately
    # whether a step emitted each table and never count a seeded file as rebuilt.
    for name, p in files(ROOT / "data").items():
        shutil.copyfile(p, data / name)
    for dirname in ("workers", "manuscript"):
        shutil.copytree(ROOT / dirname, work / dirname)
    for dirname in ("experiment", "catalogue"):
        (work / dirname).symlink_to(ROOT / dirname, target_is_directory=True)
    specialists = work / "benchmarks/specialists"
    specialists.parent.mkdir()
    specialists.symlink_to(CODE.parent / "benchmarks/specialists", target_is_directory=True)
    (work / "matplotlib").mkdir()
    env = dict(os.environ, RAWSCI_ROOT=str(work), RAWSCI_CODE=str(CODE),
               RAWSCI_SITE_CODE=str(CODE.parent / "site/build_site.py"),
               RAWSCI_TOOL=str(CODE.parent / "rawbench"),
               RAWSCI_EXPERIMENT=str(ROOT / "experiment/exp1"),
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "matplotlib"), TMPDIR=str(work))
    outcomes = {}
    regenerated = {}
    for label, command in STEPS:
        before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in data.iterdir()}
        if command[0] == "@audit":
            name = command[1]
            command = ("-c", f'import sys; sys.path.insert(0, {str(CODE)!r}); '
                              f'import audit_supplements as m; m.{name}()')
            if name == "strong_baselines":
                command = ("-c", command[1] + f'; sys.path.insert(0, {str(CODE / "analysis")!r}); '
                           'import round_supplements as supplements; supplements.climatology()')
        elif command[0] == "@supplement":
            name = command[1]
            command = ("-c", f'import sys; sys.path.insert(0, {str(CODE / "analysis")!r}); '
                              'import round_supplements as m; '
                              'tests={r["test"]:r for r in m.read_csv(m.DATA / "tests.csv")}; '
                              'standard={(r["test"],r["model"]):r for r in m.read_csv(m.DATA / "scores.csv") if r["condition"]=="record"}; '
                              + ("m.missing_runs(tests, standard)" if name == "missing_runs" else "m.recall()"))
        elif command[0] == "@prices":
            command = ("-c", f'import sys; sys.path.insert(0, {str(CODE / "analysis")!r}); '
                              'import model_costs as m; m.atomic_write(m.MS / "data/model_prices.csv", m.csv_bytes(m.pricing()[0]))')
        else:
            command = (str(CODE / command[0]), *command[1:])
        proc = subprocess.run([sys.executable, "-B", *command], cwd=work,
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (work / f"{label}.log").write_bytes(proc.stdout)
        outputs = [p.name for p in data.iterdir() if before.get(p.name) != (p.stat().st_ino, p.stat().st_mtime_ns)]
        outcomes[label] = {"exit_code": proc.returncode, "outputs": sorted(outputs)}
        for name in outputs:
            regenerated[name] = label
        print(label, proc.returncode, ", ".join(outputs), flush=True)
        # Keep a failed step's changed outputs for comparison without passing them
        # to a downstream calculation as though the step succeeded.
        for name in outputs:
            staged = work / "regenerated" / name
            staged.parent.mkdir(exist_ok=True)
            shutil.copyfile(data / name, staged)
            reference = ROOT / "data" / name
            if reference.exists() and name != "tests.csv":
                shutil.copyfile(reference, data / name)
    comparison = {}
    sys.path.insert(0, str(CODE / "release"))
    from add_runs import scrub

    for name in sorted(expected.keys() | {n for n in regenerated if n.endswith((".csv", ".json", ".md"))}):
        output = work / "regenerated" / name
        ref = expected.get(name)
        if not output.exists():
            comparison[name] = {"result": "not regenerated"}
        elif ref is None:
            comparison[name] = {"result": "regenerated only", "step": regenerated[name]}
        else:
            raw_reference, raw_output = ref.read_bytes(), output.read_bytes()
            normalized_reference, replacements = scrub(raw_reference)
            if raw_reference == raw_output:
                result = "identical"
            elif normalized_reference == raw_output:
                result = "identical after scrubbing"
            else:
                result = "different"
            item = {"result": result, "step": regenerated[name], "reference_bytes": len(raw_reference),
                    "regenerated_bytes": len(raw_output), "reference_scrub": replacements}
            if result == "different" and name.endswith(".csv"):
                def contents(path):
                    with path.open(newline="") as stream:
                        return list(csv.reader(stream))
                rows1, rows2 = contents(ref), contents(output)
                item["rows"] = [len(rows1) - 1, len(rows2) - 1]
                item["row_differences_in_order"] = abs(len(rows1) - len(rows2)) + sum(a != b for a, b in zip(rows1, rows2))
                if rows1 == rows2:
                    item["cell_comparison"] = "identical, formatting only"
            comparison[name] = item
    (work / "comparison.json").write_text(json.dumps({"steps": outcomes, "files": comparison}, indent=2) + "\n")


if __name__ == "__main__":
    main()
