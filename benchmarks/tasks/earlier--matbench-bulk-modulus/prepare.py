"""Transform the official bulk-modulus structures and outer-fold assignments."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import median

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1] / "downloads" / HERE.name
DATA = "matbench_log_kvrh.json.gz"
SPLITS = "matbench_v0.1_validation.json"
SEED = 20261123


def format_crystal(structure):
    lattice = "\n".join("\t".join(vector) for vector in structure["lattice"]["matrix"])
    rows = []
    for site in structure["sites"]:
        occupants = ",".join(
            f"{entry['element']}={entry['occu']}" for entry in site["species"]
        )
        rows.append("\t".join((occupants, *site["abc"])))
    return lattice, "\n".join(rows)


def main():
    source_files = []
    for name in (DATA, SPLITS):
        original = INPUT / name
        local = HERE / name
        if not local.exists():
            local.hardlink_to(original)
        with local.open("rb") as stream:
            source_files.append({"path": name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    with gzip.open(HERE / DATA, "rt", encoding="utf-8") as stream:
        data = json.load(stream, parse_float=str)
    splits = json.loads((HERE / SPLITS).read_text())["splits"]["matbench_log_kvrh"]
    fold_for = {}
    all_ids = {f"mb-log-kvrh-{idx + 1:05}" for idx in data["index"]}
    for fold, split in splits.items():
        train, test = set(split["train"]), set(split["test"])
        assert train.isdisjoint(test) and train | test == all_ids
        assert not fold_for.keys() & test
        fold_for.update(dict.fromkeys(test, fold))
    assert set(fold_for) == all_ids
    records = []
    for idx, (structure, modulus) in zip(data["index"], data["data"], strict=True):
        ident = f"mb-log-kvrh-{idx + 1:05}"
        lattice, sites = format_crystal(structure)
        records.append((ident, fold_for[ident], lattice, sites, modulus))
    sizes = [len(record[2]) + len(record[3]) for record in records]
    print(f"Full test set: {len(records)} units; median {median(sizes):g}; max {max(sizes)} chars")
    sampled = random.Random(SEED).sample(records, 5000)
    with (HERE / "records.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "outer_fold", "lattice", "sites", "log_bulk_modulus"))
        writer.writerows(sorted(sampled))
    card = {
        "id": HERE.name, "title": "Matbench crystal bulk modulus", "version": "2",
        "domain": "Molecules and materials", "record_type": "materials", "question": "infer",
        "source": {
            "name": "Matbench v0.1",
            "url": "https://doi.org/10.1038/s41524-020-00406-3",
            "data_url": "https://ml.materialsproject.org/projects/matbench_log_kvrh.json.gz",
            "licence": "CC BY 4.0 (Materials Project elastic properties data)",
            "access": "public", "retrieved": "2026-11-23", "files": source_files,
        },
        "unit": "One inorganic crystal structure",
        "context": "The first three rows give the lattice vectors in ångströms. Each site row gives element occupancies, then three fractional coordinates.",
        "question_text": "What is the base-10 logarithm of this crystal’s Voigt–Reuss–Hill average bulk modulus in gigapascals?",
        "observations": [
            {"name": "Lattice vectors", "kind": "text", "column": "lattice"},
            {"name": "Atomic sites", "kind": "text", "column": "sites"},
        ],
        "target": {"type": "number", "column": "log_bulk_modulus"},
        "metric": {"id": "mae", "direction": "lower", "group_by": "outer_fold"},
        "split": {
            "description": "The five official outer test folds, a seed-20261123 sample of 5,000 pooled units, then a 40-unit sample stratified by fold.",
            "test_units_total": len(records), "sample": 40, "seed": SEED, "strata": "outer_fold",
        },
        "bars": {
            "specialist": {
                "name": "coNGN", "score": 0.0491,
                "locator": "matbench_log_kvrh, Fold score stats, MAE mean",
                "snippet": "mae | 0.0491 | 0.0536 | 0.0458 | 0.0026",
                "url": "https://github.com/materialsproject/matbench/blob/main/docs_src/Full%20Benchmark%20Data/matbench_v0.1_coNGN.md#matbench_log_kvrh",
            },
            "floor": {
                "kind": "Published Dummy mean of outer-fold MAEs using its training-set mean per fold",
                "score": 0.2897,
            },
            "human": None,
        },
        "comparability": "Same five official outer folds and equally weighted fold MAE. Specialist and Dummy cover all test units and rawbench samples 40.",
    }
    with (HERE / "card.json").open("x", encoding="utf-8") as stream:
        json.dump(card, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
