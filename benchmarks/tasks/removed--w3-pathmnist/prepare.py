"""Build the 40-record PathMNIST conversion from the author releases."""

from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
from PIL import Image

from rawbench import BOOTSTRAP_SEED, sample_records


FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
DOWNLOADS = FOLDER.parent.parent / "downloads" / FOLDER.name
SIZE = 7_180
SEED = 20261123
NAMES = (
    "adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
    "normal colon mucosa", "cancer-associated stroma", "colorectal adenocarcinoma epithelium",
)
PAPER = "https://arxiv.org/html/2110.14795"
DATA_URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"
RELEASE = "https://zenodo.org/records/7782114"
COMMIT = "805b74237fb5bd2db376fd94e50646b6a8905d9d"
GITHUB_RAW = f"https://raw.githubusercontent.com/MedMNIST/MedMNIST/{COMMIT}"
PUBLISHED_TRIALS = (0.991, 0.990, 0.989)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def read_predictions(path, is_probability_vector):
    with path.open(newline="", encoding="utf-8") as stream:
        items = sorted((int(index), list(map(float, probabilities)))
                       for index, *probabilities in csv.reader(stream))
    assert [item[0] for item in items] == list(range(SIZE)), path
    values = [item[1] for item in items]
    assert all(map(is_probability_vector, values)), path
    return np.asarray(values)


def source_entries(predictions):
    entries = [
        ("test_images.npy", DATA_URL, "CC BY 4.0"),
        ("test_labels.npy", DATA_URL, "CC BY 4.0"),
        ("official_evaluator.py", f"{GITHUB_RAW}/medmnist/evaluator.py", "Apache-2.0"),
        ("official_info.py", f"{GITHUB_RAW}/medmnist/info.py", "Apache-2.0"),
        ("upstream-license", f"{GITHUB_RAW}/LICENSE", "Apache-2.0"),
    ]
    entries.extend((path.name, f"{RELEASE}/files/predictions.zip", "CC BY 4.0") for path in predictions)
    evidence = []
    for name, url, licence in entries:
        path = SOURCE / name
        if not path.exists():
            path.hardlink_to(DOWNLOADS / name)
        evidence.append({"path": str(path.relative_to(FOLDER)), "url": url, "licence": licence,
                         "bytes": path.stat().st_size, "sha256": sha256(path)})
    return evidence


def make_card(evidence, run2):
    return {
        "id": FOLDER.name, "title": "PathMNIST tissue classification", "version": "1",
        "domain": "Signals and images", "record_type": "med_image", "question": "infer", "track": "direct",
        "source": {
            "name": "MedMNIST v2 PathMNIST", "url": PAPER, "data_url": DATA_URL, "licence": "CC BY 4.0",
            "access": "public", "retrieved": "2026-11-23",
            "files": [{key: item[key] for key in ("path", "sha256")} for item in evidence],
        },
        "unit": "One 28 by 28 RGB histology patch",
        "context": "Each patch is from hematoxylin and eosin stained colorectal histology.",
        "question_text": "How likely is each tissue class in this histology patch?",
        "observations": [{"name": "Histology patch", "kind": "image", "column": "image_path",
                          "describe": "28 by 28 RGB pixels."}],
        "target": {"column": "probabilities", "type": "structured", "format": "json",
                   "instructions": "Return a JSON array of nine probabilities in this order: "
                                   + ", ".join(NAMES) + ". Each value must be between zero and one. "
                                   "The nine values must sum to one.", "max_chars": 512},
        "metric": {"id": "native", "name": "Macro one-vs-rest ROC AUC", "direction": "higher", "best": 1.0,
                   "missing": 0.0, "scorer": {"argv": [".venv/bin/python", "scorer.py"],
                                                "aggregation": "pooled", "bootstrap": 0}},
        "split": {"kind": "official", "description": "Official held-out CRC-VAL-HE-7K image-patch partition.",
                  "test_units_total": SIZE, "sample": 40, "seed": SEED, "strata": "histology_code"},
        "bars": {
            "specialist": {"name": "ResNet-50 (28 × 28), run 2", "score": 0.990,
                           "locator": f"predictions.zip / {run2}", "snippet": "[AUC]0.990", "url": RELEASE,
                           "predictions_column": "published_run2"},
            "floor": {"kind": "Constant uniform tissue probabilities", "score": 0.5,
                      "answers": {"strategy": "constant", "value": [1 / 9] * 9}},
            "human": None,
        },
        "comparability": "Same official split, sampled. The scorer calls MedMNIST getAUC unchanged. "
                         "The published bar is the 28-pixel run 2 full-split score. Rawbench rescoring uses the "
                         "same run on 40 units, while SOURCE_EVIDENCE.json verifies the rounded full-split "
                         "score and the Table 3 three-run mean. Native unstratified bootstrap is disabled "
                         "because draws without all nine classes make official macro AUC undefined. "
                         "Invalid responses receive the worst possible score ranks.",
    }


def main():
    source_predictions = [next(DOWNLOADS.glob(f"pathmnist_test_*@resnet50_28_{i}.csv")) for i in (1, 2, 3)]
    evidence = source_entries(source_predictions)
    from scorer import is_probability_vector, official_auc

    labels = np.load(SOURCE / "test_labels.npy", allow_pickle=False).reshape(-1)
    images = np.load(SOURCE / "test_images.npy", allow_pickle=False)
    assert labels.shape == (SIZE,) and set(labels) == set(range(len(NAMES)))
    assert images.shape == (SIZE, 28, 28, 3) and images.dtype == np.uint8
    predictions = [read_predictions(SOURCE / path.name, is_probability_vector) for path in source_predictions]
    full = [official_auc(labels, scores, "multi-class") for scores in predictions]
    assert tuple(round(v, 3) for v in full) == PUBLISHED_TRIALS
    assert round(mean(full), 3) == 0.990

    card = make_card(evidence, source_predictions[1].name)
    pool = [{"id": f"pm-source-{index:05d}", "histology_code": str(label), "index": index}
            for index, label in enumerate(labels)]
    chosen = sample_records(pool, card["split"])
    indices = [row["index"] for row in chosen]
    gold = labels[indices]
    assert len(indices) == len(set(indices)) == card["split"]["sample"]
    assert set(gold) == set(range(len(NAMES)))
    sampled = [official_auc(gold, scores[indices], "multi-class") for scores in predictions]

    attachments = FOLDER / "attachments"
    attachments.mkdir(exist_ok=True)
    rows = []
    for ordinal, row in enumerate(chosen, start=1):
        index = row["index"]
        filename = f"patch-{ordinal:02d}.png"
        with (attachments / filename).open("xb") as output:
            Image.fromarray(images[index]).save(output, format="PNG")
        with Image.open(attachments / filename) as image:
            assert np.array_equal(np.asarray(image), images[index]), filename
        rows.append({"id": row["id"], "histology_code": row["histology_code"], "image_path": filename,
                     "probabilities": json.dumps(np.eye(len(NAMES), dtype=int)[labels[index]].tolist()),
                     "published_run2": json.dumps(predictions[1][index].tolist())})
    with (FOLDER / "records.csv").open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    rng = random.Random(BOOTSTRAP_SEED)
    gold_codes = gold.tolist()
    missing_class = sum(len(set(rng.choices(gold_codes, k=len(gold_codes)))) < len(NAMES) for _ in range(200))
    write_json(FOLDER / "SOURCE_EVIDENCE.json", {
        "retrieved": "2026-11-23", "files": evidence, "data_record": "https://zenodo.org/records/10519652",
        "predictions_record": RELEASE, "paper": PAPER, "official_test_units": SIZE, "seed": SEED,
        "full_label_counts": dict(sorted(Counter(map(int, labels)).items())),
        "sample_label_counts": dict(sorted(Counter(map(int, gold)).items())),
        "full_split_auc_by_trial": full, "full_split_auc_trial_mean": mean(full),
        "sample_auc_by_trial": sampled, "bootstrap_draws_missing_at_least_one_class_of_200": missing_class,
        "data_preprocessing": "Stratify official test_labels with rawbench.sample_records. Encode the matching "
                              "uint8 test_images as lossless PNG and verify all decoded pixel arrays. Join public "
                              "predictions by the official zero-based image index.",
        "archive_download": "Zenodo byte ranges extracted the two official test NPY members and verified their "
                            "archive CRC-32. The prediction archive directory and six 28- or 224-pixel ResNet-50 "
                            "members used 5309749 compressed bytes. The checks use the three 28-pixel runs.",
    })
    write_json(FOLDER / "card.json", card)


if __name__ == "__main__":
    main()
