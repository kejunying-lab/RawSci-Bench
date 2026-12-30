"""Rebuild the specialist eligibility flags and list summaries from the frozen release."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median


GALAXY = "w8-galaxy10-decals"
CASMI = "w8-casmi-2016-cat1-resumed"
FLUSIGHT = "w6-flusight"
DIFFERENT = "different protocol"
LISTS = Path("benchmarks/specialists/benchmark_protocol.csv")
MODELS = Path("benchmarks/specialists/published_specialists.csv")
TESTS = Path("data/tests.csv")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def galaxy(rows):
    # The source pairs two tuning methods on one line. Scratch and ImageNet
    # initializations on a Zoobot line represent separate configurations.
    groups = defaultdict(list)
    methods = {
        "head_test_acc_mean": "aggregate",
        "full_test_acc_mean": "aggregate",
        "zoobot": "zoobot",
        "head": "zoobot",
        "in1k": "in1k",
        "scratch": "scratch",
    }
    for row in rows:
        line, method = row["locator"].rsplit(", ", 1)
        groups[line, methods[method]].append(row)
    pairs = []
    for (line, family), items in groups.items():
        if len(items) == 1:
            continue
        check(len(items) == 2 and family in ("aggregate", "zoobot"), line)
        winner, other = sorted(items, key=lambda r: Decimal(r["score"]), reverse=True)
        check(winner["score"] != other["score"], f"Unresolved tuning tie at {line}")
        other.update(
            included="False",
            exclusion_reason=(
                f"Duplicate tuning (rule 5). The same pretrained model scored higher as {winner['model']}."
            ),
        )
        pairs.append(dict(source=line, family=family, retained=winner["model"], excluded=other["model"]))
    check(
        Counter(p["family"] for p in pairs) == {"aggregate": 38, "zoobot": 5},
        "Unexpected Galaxy10 tuning pairs",
    )
    return pairs


def revise(models, protocols, tests):
    lists = {p["test"]: p for p in protocols}
    check(len(lists) == len(protocols) and tests <= lists.keys(), "Invalid protocol coverage")
    keys = Counter((r["test"], " ".join(r["model"].casefold().split())) for r in models)
    check(not (dup := [k for k, n in keys.items() if n > 1]), f"Duplicate specialist keys {dup}")
    eligible = defaultdict(list)
    for row in models:
        check(row["test"] in lists and row["included"] in {"True", "False"}, str(row))
        if row["included"] == "True":
            eligible[row["test"]].append(row)

    pairs = galaxy(eligible[GALAXY])
    g = lists[GALAXY]
    kept = [r for r in eligible[GALAXY] if r["included"] == "True"]
    scores = [Decimal(r["score"]) for r in kept]
    g.update(
        n_included=str(len(kept)),
        median=str(median(scores)),
        list_note=f"{len(kept)} configurations. Best accuracy per pretrained model across tuning methods. "
        "Scratch and ImageNet initializations are separate. Two DINOv2 probe aliases were already omitted.",
    )
    for field, score in (("weakest", min(scores)), ("best", max(scores))):
        g[field] = str(score)
        g[field + "_model"] = " | ".join(r["model"] for r in kept if Decimal(r["score"]) == score)

    lists[CASMI].update(
        protocol=DIFFERENT,
        protocol_note=(
            "Category 1 allowed manual identification and additional MS1 spectra. "
            "The conversion supplies MS/MS and acquisition metadata on the 18 scored challenges."
        ),
        list_note="The participant Top counts remain available for reference only.",
    )
    lists[FLUSIGHT]["list_note"] = "CDC Table 1 relative WIS scores remain available for reference only."
    for test, p in lists.items():
        if p["protocol"] == DIFFERENT:
            for r in eligible[test]:
                r.update(included="False", exclusion_reason="Different protocol. " + p["protocol_note"])
            p.update(
                n_included="0",
                weakest="",
                weakest_model="",
                median="",
                best="",
                best_model="",
                list_status="none",
            )

    included = Counter(r["test"] for r in models if r["included"] == "True")
    for test, p in lists.items():
        check(included[test] == int(p["n_included"]), f"List count mismatch for {test}")
        check(bool(included[test]) == (p["protocol"] != DIFFERENT), f"Protocol mismatch for {test}")
    check(
        all((r["included"] == "False") == bool(r["exclusion_reason"].strip()) for r in models),
        "Exclusion reason mismatch",
    )
    counts = Counter(r["included"] for r in models if r["test"] in tests)
    matched = len(tests.intersection(included))
    check(
        (len(tests), matched, counts["True"], counts["False"]) == (61, 56, 1268, 637),
        f"Unexpected primary totals {len(tests)}, {matched}, {counts}",
    )
    return dict(
        tests=len(tests),
        eligible_lists=matched,
        included=counts["True"],
        excluded=counts["False"],
        excluded_lists=sorted(tests - included.keys()),
        normalized_duplicate_keys=len(dup),
        raw_lists=len(protocols),
        raw_rows=len(models),
        galaxy_pairs=pairs,
        changed_to_excluded={
            GALAXY: len(pairs),
            CASMI: len(eligible[CASMI]),
            FLUSIGHT: len(eligible[FLUSIGHT]),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, output = args.repo, args.output
    check(repo.resolve() != output.resolve(), "Use a separate revision directory")
    models, protocols = read(repo / MODELS), read(repo / LISTS)
    for model in models:
        model["note"] = model["note"].rstrip()
    report = revise(models, protocols, {r["test"] for r in read(repo / TESTS)})
    report["input_sha256"] = {str(p): digest(repo / p) for p in (MODELS, LISTS, TESTS)}
    for path, rows in ((MODELS, models), (LISTS, protocols)):
        dest = output / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        check(read(dest) == rows, f"Readback failed for {dest}")
    report["output_sha256"] = {str(p): digest(output / p) for p in (MODELS, LISTS)}
    dest = output / "data/specialist_changes.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
