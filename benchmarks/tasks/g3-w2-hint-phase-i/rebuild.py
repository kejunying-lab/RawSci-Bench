"""Join the official HINT Phase I records and released predictions."""

import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path


SOURCES = {
    "phase_I_test.csv": "85f614499bda8a8190152d99ff2799d06f8919cdd700572cd3f42bd86375d0f7",
    "phase_I_train.csv": "4db18b0f1469f215ed828c814acd6ed18ca3b7b49ae13483252553767f1a057a",
    "specialist-phase_I_test.csv": "ed633cf2a87278c25098d6305c1df056f66524d06d7cac3f27ad3d55d9fa9975",
}
OBSERVATIONS = ("smiless", "icdcodes", "criteria")


def load_source(folder, name):
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES[name]:
        raise ValueError(f"Source digest differs for {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    keyed = {row["nctid"]: row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate trial IDs in {path}")
    return keyed


def prepare(folder):
    test, train, predictions = (load_source(folder, name) for name in SOURCES)
    test_counts = Counter(row["label"] for row in test.values())
    train_counts = Counter(row["label"] for row in train.values())
    if test_counts != {"0": 280, "1": 347} or train_counts != {"0": 452, "1": 592}:
        raise ValueError("Phase I label counts differ from the released split")
    if test.keys() & train.keys():
        raise ValueError("Phase I training and test IDs overlap")
    if test.keys() != predictions.keys() or any(
        row["status"] != predictions[trial]["status"] for trial, row in test.items()
    ):
        raise ValueError("The released specialist predictions do not match the test IDs and status")
    with (folder / "records.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", *OBSERVATIONS, "outcome", "hint_probability"])
        writer.writeheader()
        for trial, row in test.items():
            writer.writerow({
                "id": trial,
                **{column: row[column] for column in OBSERVATIONS},
                "outcome": row["label"],
                "hint_probability": predictions[trial]["prediction"],
            })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the three Phase I CSVs")
    args = parser.parse_args()
    try:
        prepare(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
