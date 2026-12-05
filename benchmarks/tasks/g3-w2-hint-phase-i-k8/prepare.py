import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path


FOLDER = Path(__file__).resolve().parent
DOWNLOADS = FOLDER.parent.parent / "downloads" / "hint-phase-i"
DATA_URL = (
    "https://raw.githubusercontent.com/futianfan/clinical-trial-outcome-prediction/"
    "8dc0497f23fdb84e2905da7655924a91e6e79798/data/"
)
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC9024011/"
SOURCES = {
    "phase_I_test.csv": "85f614499bda8a8190152d99ff2799d06f8919cdd700572cd3f42bd86375d0f7",
    "phase_I_train.csv": "4db18b0f1469f215ed828c814acd6ed18ca3b7b49ae13483252553767f1a057a",
}
OBSERVATIONS = {
    "smiless": "Drug structures in SMILES notation",
    "icdcodes": "Disease codes in ICD-10 notation",
    "criteria": "Eligibility criteria",
}


def load_source(name, sha256):
    path = FOLDER / name
    if not path.exists():
        source = DOWNLOADS / name
        if not source.is_file():
            raise FileNotFoundError(f"Cannot proceed - required data file not found: {source}")
        with source.open("rb") as src, path.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Source digest differs for {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    if len({row["nctid"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate trial IDs in {path}")
    return rows


def main():
    test_name, train_name = SOURCES
    test, train = (load_source(name, SOURCES[name]) for name in SOURCES)
    test_counts = Counter(row["label"] for row in test)
    train_counts = Counter(row["label"] for row in train)
    if test_counts != {"0": 280, "1": 347} or train_counts != {"0": 452, "1": 592}:
        raise ValueError("Phase I label counts differ from the released split")
    if {row["nctid"] for row in test} & {row["nctid"] for row in train}:
        raise ValueError("Phase I training and test IDs overlap")
    majority, _ = train_counts.most_common(1)[0]
    # Every positive-negative pair ties under a constant prediction.
    pairs = test_counts["0"] * test_counts["1"]
    floor = (0.5 * pairs) / pairs

    card = {
        "id": FOLDER.name,
        "title": "HINT phase I trial outcomes",
        "version": "2",
        "domain": "Health records and society",
        "record_type": "trial",
        "question": "intervene",
        "source": {
            "name": "HINT Trial Outcome Prediction",
            "url": PAPER,
            "data_url": DATA_URL + test_name,
            "licence": "Noncommercial use only (paper data availability)",
            "access": "public",
            "retrieved": "2026-11-23",
            "files": [{"path": name, "sha256": digest} for name, digest in SOURCES.items()],
        },
        "unit": "One phase I clinical trial",
        "context": "The record gives the candidate drugs, the target disease codes, and the trial's inclusion and exclusion criteria.",
        "question_text": "What is the probability that this trial met its primary endpoints?",
        "observations": [
            {"name": name, "kind": "text", "column": column}
            for column, name in OBSERVATIONS.items()
        ],
        "target": {"column": "outcome", "type": "probability"},
        "metric": {"id": "auroc", "direction": "higher"},
        "split": {
            "description": "The released phase I test split in phase_I_test.csv.",
            "test_units_total": len(test),
            "sample": 40,
            "seed": 20261123,
            "strata": "outcome",
        },
        "bars": {
            "specialist": {
                "name": "HINT",
                "score": 0.576,
                "locator": "Table 2, Phase I trials, HINT row, ROC-AUC column",
                "snippet": "0.576 ± 0.008",
                "url": PAPER + "#tbl2",
            },
            "floor": {
                "kind": f"Majority class on {train_name} (class {majority}, met primary endpoints), evaluated on the full test split",
                "score": floor,
            },
            "human": None,
        },
        "comparability": "The specialist ROC-AUC uses the full phase I test split. Rawbench uses a stratified sample of 40 from that split and preserves the three input fields read by the released trial data loader.",
    }
    with (FOLDER / "records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", *OBSERVATIONS, "outcome"])
        writer.writeheader()
        for row in test:
            writer.writerow({
                "id": row["nctid"],
                **{column: row[column] for column in OBSERVATIONS},
                "outcome": row["label"],
            })
    (FOLDER / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
