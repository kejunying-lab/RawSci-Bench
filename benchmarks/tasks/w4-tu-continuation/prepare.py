"""Build rawbench records from the pinned Tu and Chen confirmation release."""

from collections import Counter
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
sys.path.insert(0, str(SOURCE))
from probe import K, STANDARD, fasta, shuffled


REVISION = "1c0eb30ec4aacc672386ec5e8a0d7e9f17e8e649"
BLOG = "https://xinmingtu.cn/blog/2026/claude-opus-5-5-protein-sequences/"
DATA_URL = (
    f"https://raw.githubusercontent.com/XinmingTu/LLM-bioseq-probe/{REVISION}"
    "/data/confirm_sequences.tsv"
)
CONDITIONS = ("real", "shuffled")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(name):
    with (SOURCE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def confirmation():
    pairs = {}
    families = Counter()
    proteins = set()
    for row in read_table("confirm_sequences.tsv"):
        family = row["pfam"]
        accession = row["accession"]
        cuts = [int(cut) for cut in row["cuts"].split(",")]
        start, end = map(int, row["domain"].split("-"))
        sequence = row["sequence"]
        require(accession not in proteins, f"Repeated protein {accession}")
        require(row["kingdom"] in {"Bacteria", "Archaea"}, f"Unexpected kingdom for {accession}")
        require(
            len(sequence) == int(row["length"]) and 120 <= len(sequence) <= 800
            and set(sequence) <= set(STANDARD),
            f"Invalid source sequence for {accession}",
        )
        require(
            len(cuts) == len(set(cuts)) == 5 and end - start >= 40
            and all(max(start + 9, 30) <= cut < end - 10 and cut + K <= len(sequence)
                    for cut in cuts),
            f"Invalid source cuts for {accession}",
        )
        replacement = shuffled(sequence, accession)
        require(Counter(sequence) == Counter(replacement), f"Composition changed for {accession}")
        proteins.add(accession)
        families[family] += 1
        for cut in cuts:
            pairs[accession, cut] = (family, sequence, replacement)
    require(
        len(proteins) == 668 and len(families) == 167 and set(families.values()) == {4}
        and len(pairs) == 3340,
        "Confirmation release dimensions differ from the post",
    )
    return pairs


def specialist_predictions(pairs):
    archive = SOURCE / "progen3-3b__prefix.jsonl.gz"
    picks = {condition: {} for condition in CONDITIONS}
    hits = Counter()
    with gzip.open(archive, mode="rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["accession"], row["cut"]
            condition = row["condition"]
            require(
                row["model"] == "progen3-3b" and row["mode"] == "prefix"
                and condition in picks and key in pairs and key not in picks[condition],
                f"Unexpected or duplicate archive record {key}/{condition}",
            )
            family, original, replacement = pairs[key]
            sequence = original if condition == "real" else replacement
            cut = row["cut"]
            prediction = row["pred"]
            correct = prediction == sequence[cut]
            require(
                row["pfam"] == family and row["target"] == sequence[cut:cut + K]
                and len(prediction) == 1 and prediction in STANDARD
                and row["first_correct"] is correct,
                f"Archive target, prediction, or score disagrees for {key}/{condition}",
            )
            picks[condition][key] = prediction
            hits[condition] += correct
    for condition in CONDITIONS:
        require(picks[condition].keys() == pairs.keys(), f"Incomplete {condition} predictions")
    summary = next(
        row for row in read_table("plm_summary.tsv")
        if row["model"] == "progen3-3b" and row["mode"] == "prefix"
    )
    require(int(summary["n"]) == 2 * len(pairs), "ProGen3-3B summary count differs")
    for condition in CONDITIONS:
        require(
            f"{hits[condition] / len(pairs):.4f}" == summary[f"{condition}_acc"],
            f"ProGen3-3B summary differs for {condition}",
        )
    # The two conditions cover exactly 20 cuts per family, so their pooled
    # difference also equals the mean of the family-level differences.
    gap = (hits["real"] - hits["shuffled"]) * 100 / len(pairs)
    require(f"{gap:.4f}" == summary["d"], "ProGen3-3B summary gap differs")
    return picks, hits


def card(majority, total):
    inventory = []
    for path in sorted(SOURCE.iterdir()):
        if path.is_file():
            with path.open("rb") as stream:
                sha256 = file_digest(stream, "sha256").hexdigest()
            inventory.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha256})
    return {
        "id": ROOT.name,
        "title": "Tu and Chen next amino acids, continuation prompt",
        "version": "1",
        "domain": "Sequences",
        "record_type": "protein_seq",
        "question": "complete",
        "track": "direct",
        "source": {
            "name": "Tu and Chen confirmation protein test",
            "url": BLOG,
            "data_url": DATA_URL,
            "licence": "MIT (repository); blog copyright Xinming Tu",
            "access": "public",
            "retrieved": "2026-11-24",
            "files": inventory,
        },
        "unit": "The beginning of one protein",
        "context": "Below is the beginning of a protein sequence in one-letter amino acid codes.",
        "question_text": "Predict how it continues. Reply with exactly the next 10 amino acids as one-letter codes on one line, and nothing else.",
        "observations": [{"name": ">sequence", "kind": "text", "column": "prefix"}],
        "target": {
            "type": "structured",
            "column": "next10",
            "format": "text",
            "max_chars": 400,
            "instructions": "Write the next 10 amino acids as one string of one-letter codes.",
        },
        "metric": {"id": "native", "name": "First-residue accuracy", "direction": "higher", "best": 1,
                   "missing": 0.0, "scorer": {"argv": ["python3", "scorer.py"], "aggregation": "mean"}},
        "split": {
            "kind": "official",
            "description": "The 3,340 original sequence cuts in the published main confirmation set.",
            "rule": "Read each published cut c as prefix length. Use seq[:c] as the record and seq[c] as the target. Sample by target residue.",
            "test_units_total": total,
            "sample": 40,
            "seed": 20261123,
            "strata": "residue",
        },
        "bars": {
            "specialist": {
                "name": "ProGen3-3B",
                "score": 0.437,
                "locator": "Appendix C, ProGen3-3B row, original-sequence column; 3,340 cuts",
                "snippet": "43.7% 11.1% +32.5 (29.3 to 35.7)",
                "url": BLOG + "#appendix-c",
                "predictions_column": "progen3_3b",
            },
            "floor": {
                "kind": "Majority residue of the full original-cut pool",
                "answers": {"strategy": "constant", "value": majority * 10},
            },
            "human": None,
        },
        "comparability": (
            "Continuation prompt of the authors (the next 10 residues, first one scored) on the same 40 cuts "
            "as w4-tu-next-residue. Same released prefixes, cuts and first-residue correctness as the authors. The card reports "
            "the published full-set specialist score. The build measures the archived predictions on "
            "the sampled 40. Rawbench requests one label and counts abstentions as incorrect. The "
            "authors requested ten residues, excluded unusable replies and used the family-mean "
            "original-minus-shuffled gap as their primary outcome."
        ),
    }


def main():
    pairs = confirmation()
    picks, hits = specialist_predictions(pairs)
    records = [
        {
            "id": f"{accession}-{cut:03}",
            "prefix": fasta(original[:cut]),
            "residue": original[cut],
            "next10": original[cut:cut + 10],
            "progen3_3b": picks["real"][accession, cut],
        }
        for (accession, cut), (_, original, _) in pairs.items()
    ]
    counts = Counter(row["residue"] for row in records)
    require(counts.keys() == set(STANDARD), "One or more standard target classes are missing")
    majority = min(counts, key=lambda letter: (-counts[letter], letter))
    with (ROOT / "records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (ROOT / "card.json").write_text(
        json.dumps(card(majority, len(records)), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {len(records)} source cuts from 668 proteins in 167 families.")
    print(f"Majority residue {majority}: {counts[majority]}/{len(records)} original cuts.")
    for condition in CONDITIONS:
        print(f"ProGen3-3B archive, {condition}: {hits[condition]}/{len(records)} cuts correct.")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        sys.exit(f"Cannot proceed - required data file not found: {error.filename}")
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Could not prepare the Tu and Chen conversion: {error}")
