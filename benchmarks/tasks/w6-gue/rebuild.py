"""Rebuild the GUE human core promoter classification records."""

import argparse
import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile


def read_split(source):
    path = source / "official-test.csv"
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    archive = source / "GUE_v2.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path} or {archive}")
    with ZipFile(archive) as bundle, bundle.open("GUE/prom/prom_core_all/test.csv") as entry:
        with TextIOWrapper(entry, encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))


def rebuild(folder):
    rows = read_split(folder / "source")
    if len(rows) != 5920 or [rows[i]["label"] for i in (0, 1, 3, 6)] != ["0", "0", "1", "1"]:
        raise ValueError("Unexpected labels or row count in the official GUE test split")
    if any(len(row["sequence"]) != 70 or set(row["sequence"]) - set("ACGTN") for row in rows):
        raise ValueError("Unexpected sequence length or alphabet in the official GUE test split")
    with (folder / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "sequence", "label"))
        writer.writeheader()
        writer.writerows({"id": f"gue-cpd-row-{i:05}", **row} for i, row in enumerate(rows, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the source files")
    args = parser.parse_args()
    try:
        rebuild(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
