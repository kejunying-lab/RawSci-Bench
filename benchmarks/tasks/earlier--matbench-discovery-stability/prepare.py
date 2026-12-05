"""Join the WBM initial structures and published unique-prototype labels."""
import bz2
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import median

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1] / "downloads" / HERE.name
STRUCTURES = "2022-10-19-wbm-init-structs.json.bz2"
SUMMARY = "2023-12-13-wbm-summary.csv.gz"
SEED = 20261123
CHUNK_SIZE = 1024 * 1024


def structures(path):
    decoder = json.JSONDecoder(parse_float=str)
    marker = ',"initial_structure":{'
    with bz2.open(path, "rt", encoding="utf-8") as stream:
        head = stream.read(CHUNK_SIZE)
        while marker not in head:
            block = stream.read(CHUNK_SIZE)
            if not block:
                raise ValueError(f"Initial-structure column not found in {path}")
            head += block
        id_offset = head.index('"material_id":') + len('"material_id":')
        identifiers, _ = decoder.raw_decode(head, id_offset)
        buffer = head.split(marker, 1)[1]
        offset = 0
        while True:
            if len(buffer) - offset < CHUNK_SIZE:
                buffer = buffer[offset:] + stream.read(CHUNK_SIZE)
                offset = 0
            key, end = decoder.raw_decode(buffer, offset)
            assert buffer[end] == ":"
            structure, offset = decoder.raw_decode(buffer, end + 1)
            yield identifiers[key], structure
            if buffer[offset] == "}":
                break
            assert buffer[offset] == ","
            offset += 1


def format_crystal(structure):
    lattice = "\n".join("\t".join(vector) for vector in structure["lattice"]["matrix"])
    sites = []
    for site in structure["sites"]:
        occupants = ",".join(
            f"{entry['element']}={entry['occu']}" for entry in site["species"]
        )
        sites.append("\t".join((occupants, *site["abc"])))
    return lattice, "\n".join(sites)


def main():
    sources = []
    for name in (STRUCTURES, SUMMARY):
        local = HERE / name
        if not local.exists():
            local.hardlink_to(INPUT / name)
        with local.open("rb") as stream:
            sources.append({"path": name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    with gzip.open(HERE / SUMMARY, "rt", newline="", encoding="utf-8") as stream:
        labels = {
            row["material_id"]: str(int(float(row["e_above_hull_mp2020_corrected_ppd_mp"]) <= 0))
            for row in csv.DictReader(stream) if row["unique_prototype"] == "True"
        }
    stable = sorted(ident for ident, label in labels.items() if label == "1")
    unstable = sorted(ident for ident, label in labels.items() if label == "0")
    assert (len(labels), len(stable)) == (215488, 32942)
    rng = random.Random(SEED)
    positive_quota = round(5000 * len(stable) / len(labels))
    chosen = set(rng.sample(stable, positive_quota) + rng.sample(unstable, 5000 - positive_quota))
    records = []
    sizes = []
    for ident, structure in structures(HERE / STRUCTURES):
        if ident in labels:
            lattice, sites = format_crystal(structure)
            sizes.append(len(lattice) + len(sites))
            if ident in chosen:
                records.append((ident, lattice, sites, labels[ident]))
    assert len(sizes) == len(labels)
    assert {record[0] for record in records} == chosen and len(records) == len(chosen)
    print(f"Full test set: {len(sizes)} units, {len(stable)} stable, median {median(sizes):g}, max {max(sizes)} chars")
    assert max(sizes) < 20000
    with (HERE / "records.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "lattice", "sites", "stability"))
        writer.writerows(sorted(records))
    paper = "https://arxiv.org/pdf/2308.14920"
    card = {
        "id": HERE.name, "title": "Matbench Discovery crystal stability", "version": "2",
        "domain": "Molecules and materials", "record_type": "materials", "question": "infer",
        "source": {
            "name": "Matbench Discovery v1",
            "url": "https://doi.org/10.1038/s42256-025-01055-1",
            "data_url": "https://figshare.com/articles/dataset/22715158",
            "licence": "CC BY 4.0", "access": "public", "retrieved": "2026-11-23", "files": sources,
        },
        "unit": "One unrelaxed inorganic crystal structure",
        "context": "The lattice vectors are in ångströms. Each site row gives element occupancies, then three fractional coordinates. The reference convex hull is built from known competing phases.",
        "question_text": "After relaxation, would this crystal lie on or below the reference convex hull of formation energies?",
        "observations": [
            {"name": "Lattice vectors", "kind": "text", "column": "lattice"},
            {"name": "Atomic sites", "kind": "text", "column": "sites"},
        ],
        "target": {
            "type": "label", "column": "stability",
            "labels": {"0": "above the reference convex hull", "1": "on or below the reference convex hull"},
        },
        "metric": {"id": "f1", "direction": "higher", "positive": "1"},
        "split": {
            "description": "The official WBM unique-prototype test subset, sample of 5,000 stratified by stability followed by a 40-unit sample with the same strata.",
            "test_units_total": len(labels), "sample": 40, "seed": SEED, "strata": "stability",
        },
        "bars": {
            "specialist": {
                "name": "EquiformerV2 + DeNS", "score": 0.815,
                "locator": "Table 1, eqV2 S DeNS row, F1 column",
                "snippet": "eqV2 S DeNS 0.815 5.042 0.771 0.941",
                "url": paper,
            },
            "floor": {
                "kind": "Published Table 1 Dummy stratified by the training prevalence",
                "score": 0.185,
            },
            "human": None,
        },
        "comparability": "Same WBM unique-prototype test population and stable-class F1. The paper scores all units and rawbench samples 40.",
    }
    with (HERE / "card.json").open("x", encoding="utf-8") as stream:
        json.dump(card, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
