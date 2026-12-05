"""Prepare the two approved record changes without changing their test units."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import date, timedelta
import os
from pathlib import Path


WORK = Path(__file__).resolve().parent
CONVERSIONS = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(__file__).resolve().parents[5] / "experiment/exp1")) / "conversions"
PANCREAS = "w6-scgpt-hpancreas"
NOWCAST = "g4-german-covid-nowcast"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, columns, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def copy_new(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as original, target.open("xb") as copy:
        shutil.copyfileobj(original, copy)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_pancreas():
    import h5py
    import numpy as np

    old = CONVERSIONS / PANCREAS
    new = CONVERSIONS / f"{PANCREAS}-allgenes"
    card = read_json(old / "card.json")
    columns, rows = read_csv(old / "records.csv")
    raw = old / "source/demo_test.h5ad"
    expected = next(x["sha256"] for x in card["source"]["files"] if x["path"] == "source/demo_test.h5ad")
    if sha256(raw) != expected:
        raise ValueError(f"{raw}: hash differs from the original conversion")
    with h5py.File(raw) as source:
        genes = source["var/_index"].asstr()[:]
        ids = source["obs/_index"].asstr()[:]
        names = source["obs/Celltype/categories"].asstr()[:]
        labels = names[source["obs/Celltype/codes"][:]]
        matrix = source["X"][:]
    if matrix.shape != (4218, 3000) or matrix.dtype != np.float32 or len(set(genes)) != len(genes):
        raise ValueError(f"{raw}: unexpected query shape, data type or gene panel")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError(f"{raw}: the stored expression scale differs from the original card")
    lookup = {name: index for index, name in enumerate(ids)}
    if len(lookup) != len(rows) or set(lookup) != {row["id"] for row in rows}:
        raise ValueError(f"{raw}: the original records and matrix contain different cells")
    for row in rows:
        index = lookup[row["id"]]
        if row["celltype"] != labels[index]:
            raise ValueError(f"{raw}: label differs for {row['id']}")
        values = matrix[index]
        order = sorted(np.flatnonzero(values), key=lambda j: (-values[j], genes[j]))
        profile = [f'{genes[j]}\t{np.format_float_positional(values[j], unique=True, trim="-")}'
                   for j in order]
        if row["profile"].splitlines() != profile[:100]:
            raise ValueError(f"{raw}: old top 100 does not reproduce for {row['id']}")
        row["profile"] = "\n".join(profile)
    if Counter(labels).most_common(1)[0][0] != card["bars"]["floor"]["answers"]["value"]:
        raise ValueError(f"{raw}: majority label differs from the original conversion")

    card["id"] = new.name
    card["version"] = "2"
    card["context"] = (
        "Each line contains a gene symbol followed by its stored normalized expression value, "
        "separated by a tab. All nonzero values from the supplied 3,000-gene panel are listed "
        "in descending expression order, with ties ordered alphabetically by gene symbol. "
        "Unlisted genes in the panel have zero measured expression."
    )
    card["comparability"] += (
        " This conversion gives the complete sparse query record. The 40 sampled IDs, answer key, "
        "question and complete-split majority class are inherited from version 1."
    )
    new.mkdir()
    for entry in card["source"]["files"]:
        path = entry["path"]
        copy_new(old / path, new / path)
    for path in ("scorer.py", "scorer_requirements.txt"):
        copy_new(old / path, new / path)
    (new / ".venv").symlink_to(Path("..") / PANCREAS / ".venv", target_is_directory=True)
    write_csv(new / "records.csv", columns, rows)
    write_json(new / "card.json", card)
    print(f"{new}: {len(rows)} full records reproduce their original labels and top 100 values")


def prepare_nowcast(replace_preliminary):
    old = CONVERSIONS / NOWCAST
    new = CONVERSIONS / f"{NOWCAST}-revisions"
    source = WORK / "source/nowcast"
    card = read_json(old / "card.json")
    columns, rows = read_csv(old / "records.csv")
    columns.remove("ilm_quantiles")
    if replace_preliminary:
        previous = read_json(new / "card.json")
        if previous["id"] != new.name or previous["bars"]["specialist"]["name"] != "ILM":
            raise ValueError(f"{new}: expected W3's preliminary build with the inherited ILM comparator")
    _, snapshots = read_csv(source / "national-snapshots.csv")
    dated = {date.fromisoformat(row["snapshot_date"]): [int(row[f"lag_{i}"]) for i in range(85)]
             for row in snapshots}
    histories = {}
    checked = set()
    for row in rows:
        del row["ilm_quantiles"]
        report = date.fromisoformat(row["report_date"])
        same_day = [int(row[f"reported_{i}"]) for i in range(29)]
        if same_day != dated[report][:29]:
            raise ValueError(f"{row['id']} {report}: the hub's same-day counts differ from the original")
        checked.add(report)
        if report not in histories:
            lines = []
            for lag in range(85):
                ref = report - timedelta(days=lag)
                values = [dated[ref + timedelta(days=i)][i] for i in range(lag + 1)]
                lines.append(f"{ref} " + " ".join(map(str, values)))
            histories[report] = "\n".join(lines)
        row["revisions"] = histories[report]
        value = same_day[int(row["days_back"])]
        row["frozen_quantiles"] = json.dumps([value] * 7, separators=(",", ":"))

    card["id"] = new.name
    card["version"] = "3"
    card["context"] += (
        " The dated revision history covers this date and the previous 84 reference dates. "
        "Each line starts with a reference date. The first count was published on that date. "
        "Each subsequent count comes from the next calendar day's release, through the report date. "
        "The last value on every line comes from the report-date release."
    )
    card["observations"].append({"name": "Dated revision history", "kind": "text", "column": "revisions"})
    floor = card["bars"]["floor"]
    published_floor = floor.pop("score")
    floor["answers"] = {"strategy": "column", "column": "frozen_quantiles"}
    _, scores = read_csv(old / "wis_national.csv")
    reference = next(score for score in scores if score["model"] == "KIT")
    kit = read_json(source / "kit-summary.json")
    if float(reference["score"]) != kit["published_full_wis"]:
        raise ValueError("The published KIT score disagrees with the extracted source")
    card["bars"]["specialist"].update({
        "name": "KIT", "score": kit["published_full_wis"],
        "locator": "Figure 7 national series and wis_national.csv KIT row",
        "snippet": ",".join(reference.values()),
    })
    del card["bars"]["specialist"]["predictions_column"]
    card["comparability"] = (
        "The record adds the hub's dated national reporting triangle through the issue date. "
        "The 84-day window covers the longest delay reported in the experiment. "
        "The 40 sampled pairs and frozen 2022-08-08 outcomes are unchanged. The card retains "
        f"the full-frame FrozenBaseline score ({published_floor}) and records its matched score in checks.json. "
        "The approved KIT headline uses all 4,591 pairs. "
        f"The paper's archived quantile losses give {kit['published_archived_40_wis']} WIS on the 40 pairs. "
        "Use these archived losses for matched comparisons with the paper's KIT series. "
        "The updated submission archive is a separate KIT series with different values. "
        "ILM used confirmed-case counts and is ineligible under the approved comparison."
    )
    new.mkdir(exist_ok=replace_preliminary)
    if not replace_preliminary:
        for entry in card["source"]["files"]:
            copy_new(old / entry["path"], new / entry["path"])
    for name in ("national-snapshots.csv", "snapshot-origins.json", "hub-readme.md",
                 "kit-national.csv", "kit-summary.json"):
        target = new / "source" / name
        if not target.exists():
            copy_new(source / name, target)
        elif sha256(source / name) != sha256(target):
            raise ValueError(f"{target}: unexpected existing content")
        card["source"]["files"].append({"path": f"source/{name}", "sha256": sha256(target)})
    records_path = new / ("records.kit.csv" if replace_preliminary else "records.csv")
    card_path = new / ("card.kit.json" if replace_preliminary else "card.json")
    write_csv(records_path, [*columns, "revisions", "frozen_quantiles"], rows)
    write_json(card_path, card)
    if replace_preliminary:
        records_path.replace(new / "records.csv")
        card_path.replace(new / "card.json")
    print(f"{new}: {len(rows)} pairs, {len(checked)} same-day panels match, {sum(range(1,86))} dated counts per record")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversion", choices=("pancreas", "nowcast"))
    parser.add_argument("--replace-preliminary", action="store_true")
    args = parser.parse_args()
    if args.conversion == "pancreas":
        prepare_pancreas()
    else:
        prepare_nowcast(args.replace_preliminary)
