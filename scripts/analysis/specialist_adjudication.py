"""Apply and verify the approved specialist-list changes from their saved sources."""

import csv
import json
import re
from collections import defaultdict
from decimal import Decimal
from statistics import median
from io import StringIO

from paper_suite import CASMI, FROZEN, LIST_UPDATES, MELTOME, REPLACEMENTS, ROOT, ROUND, SPECIALISTS, W1, W9

PIN = "6d587c184cdb4a4865dc0b15b04a5e6d77ed464f"
MATBENCH = "matbench-discovery-stability"
DPA_MODELS = {
    "DPA-4.1-Max-OAM-PFT": ("3-0036", "deepmd/dpa-4.1-max-oam-pft", "0.935"),
    "ALIGNN-FF MPtrj": ("3-0039", "alignn_ff/alignn-ff-mptrj", "0.697"),
    "DPA-4.1-Max-OAM": ("3-0036 rank check", "deepmd/dpa-4.1-max-oam", "0.933"),
    "EquFlashV2": ("3-0036 rank check", "equflash/equflashv2-45m-oam", "0.929"),
    "EquiformerV3+DeNS-OAM": ("3-0036 rank check", "equiformer_v3/equiformer-v3-oam", "0.931"),
    "TECE-OAM-RRA-1.0": ("3-0036 rank check", "tace/tece-oam-rra-1.0", "0.929"),
}
MINOR_NOTES = {
    "g4-german-covid-nowcast": "ILM uses confirmed case counts in addition to hospitalizations.",
    "matbench-bulk-modulus": "AlchemBERT fine-tunes general-purpose BERT-base-cased and is excluded.",
    MATBENCH: "The corrected model scores and models previously listed at or above 0.935 use the benchmark's pre-resync label reference.",
    "w8-galaxy10-decals": "Two DINOv2 linear-probe checkpoint aliases are duplicates.",
    "w8-uspto-50k": "Chemformer was evaluated on a different random split.",
    "w8-uspto-mit": "Chemformer and Chemformer-Large use the identical 40,000-reaction mixed test split and targets.",
}


def read_csv(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def apply(rows):
    by_key = {(r["test"], r["model"]): r for r in rows}
    assert len(by_key) == len(rows)
    audit = []

    def update(row_id, test, model, **updates):
        row = by_key[test, model]
        before = row.copy()
        row.update(updates)
        audit.append({"row_id": row_id, "test": test, "model": model,
                      "before": before, "after": row.copy()})

    def exclude(row_id, test, model, reason):
        update(row_id, test, model, included="False", exclusion_reason=reason, first_pass="removed")

    exclude("3-0012", "g4-german-covid-nowcast", "ILM",
            "uses confirmed case counts in addition to the hospitalization record")
    exclude("3-0030", "matbench-bulk-modulus", "AlchemBERT",
            "fine-tuned general-purpose language model (BERT-base-cased)")
    by_key["matbench-bulk-modulus", "AlchemBERT"]["kind"] = "general-purpose language or vision-language model"
    audit[-1]["after"] = by_key["matbench-bulk-modulus", "AlchemBERT"].copy()
    for model, (row_id, path, score) in DPA_MODELS.items():
        source = W1 / "matbench_evidence" / f"{path.split('/')[-1]}.yml"
        found = re.search(r"^    unique_prototypes:\n      F1: (\d+\.\d+)", source.read_text(), re.M)
        if not found or found[1] != score:
            raise ValueError(f"Unique-prototype F1 mismatch in {source}")
        update(row_id, MATBENCH, model, score=score,
               source_url=f"https://github.com/janosh/matbench-discovery/blob/{PIN}/models/{path}.yml",
               locator=f"Commit 6d587c1, metrics.discovery.unique_prototypes.F1, {model}")
    for size in ("base", "small"):
        test = "w8-galaxy10-decals"
        model = f"dinov2-{size}-imagenet1k-1-layer (linear probe)"
        keep = by_key[test, f"dinov2-{size} (linear probe)"]
        duplicate = by_key.pop((test, model))
        assert keep["score"] == duplicate["score"]
        audit.append({"row_id": "3-0190", "test": test, "model": model, "before": duplicate, "after": None,
                      "reason": f"Same frozen backbone and head-probe result as {keep['model']}"})
    exclude("3-0254", "w8-uspto-50k", "Chemformer ( Irwin et al., 2021 )",
            "evaluated on a different random split of USPTO-50K (5,004 test reactions, "
            "487 of them among the 5,007 of the benchmark)")
    for model, score in (("Chemformer-Large", "0.913"), ("Chemformer", "0.909")):
        update("3-0264", "w8-uspto-mit", model, score=score, included="True", exclusion_reason="")
    meltome = [r for r in by_key.values() if r["test"] == MELTOME and r["included"] == "True"]
    groups = defaultdict(list)
    for row in meltome:
        groups[row["model"].split(" (", 1)[0]].append(row)
    assert sum(r["locator"].startswith("Supplementary Figure S6") for r in meltome) == 419
    for group in groups.values():
        winner = max(group, key=lambda r: Decimal(r["score"]))
        for row in group:
            if row is not winner:
                exclude("Meltome deduplication", MELTOME, row["model"],
                        f"Same base model as {winner['model']}; retain only its best eligible entry (rule 5).")
    return list(by_key.values()), audit


def summarise(rows, protocols):
    eligible = defaultdict(list)
    for row in rows:
        if row["included"] == "True":
            eligible[row["test"]].append(row)

    for row in protocols:
        test = row["test"]
        if test not in LIST_UPDATES:
            continue
        items = eligible[test]
        scores = [Decimal(r["score"]) for r in items]
        best, worst = (max(scores), min(scores)) if row["direction"] == "higher" else (min(scores), max(scores))

        def names(score):
            return " | ".join(sorted(r["model"] for r in items if Decimal(r["score"]) == score))

        note = row["list_note"]
        if test == "w8-uspto-mit":
            note = "Irwin et al., Table 4 Mixed Top-1. " + MINOR_NOTES[test]
        else:
            note = re.sub(r"^\d+ eligible", f"{len(items)} eligible", note)
            if test == MELTOME:
                note = f"{len(items)} eligible entries after retaining the best score per base model from FLIP Table 6 and PLMFit Figure S6."
            elif test in MINOR_NOTES:
                note += " " + MINOR_NOTES[test]
        row.update(n_included=str(len(items)), weakest=str(worst), weakest_model=names(worst),
                   median=str(median(scores)), best=str(best), best_model=names(best), list_note=note)
    return protocols


def added_lists(rows, protocols):
    import pandas as pd

    conv = FROZEN / "conversions"
    existing = {p["test"]: p for p in protocols}
    additions = defaultdict(list)
    sources = {}

    def add(test, model, score, url, locator, reason="", kind="domain-trained specialist", date="2026-12-04"):
        additions[test].append(dict(test=test, model=model, score=str(score), kind=kind, included=str(not reason),
                                    exclusion_reason=reason, source_url=url, locator=locator, snapshot_date=date,
                                    first_pass="added", note=""))

    for before, after in REPLACEMENTS.items():
        source = [r for r in rows if r["test"] == before]
        additions[after] = [{**r, "test": after} for r in source]
        sources[after] = f"Reused {before}. Same published evaluation split and target."

    def table(test, pairs, url, locator):
        for model, score in pairs:
            add(test, model, score, url, f"{locator}, {model}")
        sources[test] = f"Compiled from {locator}."

    table("chemllmbench-iupac", [("STOUT", "0.55")], "https://arxiv.org/html/2305.18365#A1.T4",
          "Appendix Table 4, smiles2iupac exact match")
    table("w6-trialbench", [("TrialBench multimodal model", "0.8334")],
          "https://arxiv.org/html/2407.00631#Sx5.T6", "Table 6, duration, Phase I MAE")
    table("w6-completerxn", [("RB", "0.9800"), ("CRB", "0.9928"), ("SynRBL", "0.5239")],
          "https://arxiv.org/html/2605.00222", "Table 1, random split, top-1 equivalence accuracy")
    table("g3-w2-hint-phase-i",
          list(zip(("LR", "RF", "XGBoost", "AdaBoost", "kNN+RF", "FFNN", "DeepEnroll", "COMPOSE", "HINT", "SPOT"),
                   ("0.520", "0.525", "0.518", "0.526", "0.538", "0.550", "0.575", "0.571", "0.576", "0.660"))),
          "https://arxiv.org/html/2304.05352#S4.T2", "Table 2, Phase I ROC-AUC on 627 trials")
    table("w6-bend",
          list(zip(("AUGUSTUS", "ResNet", "CNN", "ResNet-LM", "AWD-LSTM", "NT-H", "NT-MS", "NT-1000G",
                    "NT-V2", "DNABERT", "DNABERT-2", "GENA-LM BERT", "GENA-LM BigBird", "HyenaDNA large", "HyenaDNA tiny"),
                   ("0.80", "0.46", "0.00", "0.36", "0.05", "0.41", "0.68", "0.49", "0.64", "0.20",
                    "0.43", "0.52", "0.39", "0.35", "0.10"))),
          "https://arxiv.org/html/2311.12570v2#S5.T3", "Table 3, gene finding MCC")
    bp = ROOT / "workers/nature-2026-11-27/specialist-bars/output/source-cache/bpfold-table1.html"
    bprna = pd.read_html(StringIO(bp.read_text()))[0]
    table("w8-bprna-ts0-macro", zip(bprna.iloc[:, 0], bprna.iloc[:, 2], strict=True),
          "https://www.nature.com/articles/s41467-025-60048-1/tables/1", "Table 1, bpRNA-TS0 mean F1")
    bp_source = W9 / "bpfold-supplement.txt"
    s3 = bp_source.read_text().split("Supplementary Table 3:", 1)[1].split("Supplementary Table 4:", 1)[0]
    bp_rows = re.findall(r"^\s*(\S+)\s+0\.\d+\s+(0\.\d+)\s+0\.\d+\s+0\.\d+\s+0\.\d+", s3, re.M)
    assert len(bp_rows) == 10
    table("w8-bprna-new", bp_rows, "https://www.nature.com/articles/s41467-025-60048-1#Sec16",
          "Supplementary Table 3, bpRNA-new mean F1")

    casmi_path = conv / CASMI / "source/results-cat1.shtml"
    casmi = pd.read_html(StringIO(casmi_path.read_text(encoding="latin-1")))[1]
    assert len(casmi) == 7
    table(CASMI, [(model, int(top) / 18) for model, top in zip(casmi.iloc[:, 0], casmi["Top"], strict=True)],
          "http://casmi-contest.org/2016/results-cat1.shtml", "Category 1 participant Top column divided by 18 scored challenges")
    for entry in additions[CASMI]:
        entry["kind"] = "challenge submission"

    ogb = conv / "w8-ogbg-molhiv/source/ogb-graph-leaderboard.html"
    leaderboard = pd.read_html(StringIO(ogb.read_text()))[0]
    for _, row in leaderboard.iterrows():
        model = row["Method"]
        rank = row["Rank"]
        duplicate = model == "GIN" and rank != 40
        reason = "Same base GIN method as the official OGB implementation (rule 5)." if duplicate else ""
        add("w8-ogbg-molhiv", f"GIN (rank {rank})" if duplicate else model, row["Test ROC-AUC"].split()[0],
            "https://ogb.stanford.edu/docs/leader_graphprop/#ogbg-molhiv",
            f"Archived ogbg-molhiv leaderboard, rank {rank}, test ROC-AUC", reason, "challenge submission", "2026-11-23")
    sources["w8-ogbg-molhiv"] = "Compiled from the official archived leaderboard. Repeated GIN entries are excluded."

    for desc, path in (("DRFP", conv / "w3-bh-hte-ood/source/Data_Source_DRFP_all.csv"),
                       ("QM", W9 / "Data_Source_QM_all.csv")):
        _, models = read_csv(path)
        selected = [m for m in models if m["train_data"] == "Dreher 2014" and m["test_data"] == "Outter Clusters"]
        assert len(selected) == 6
        for m in selected:
            add("w3-bh-hte-ood", f"{m['Model']} with {desc}", json.loads(m["ROC AUC"])[0],
                f"https://raw.githubusercontent.com/schwallergroup/bh-hte-ood/main/results/{path.name}",
                f"{path.name}, row ID {m['']}, Dreher 2014, Outter Clusters, ROC AUC index 0")
    sources["w3-bh-hte-ood"] = "Compiled from the released DRFP and QM results, first OOD partition."

    table("ecg200", list(zip(
        ("1NN-DTW", "BOSS", "COTE", "FCN", "GAF-MTF", "RPMCNN", "TSF", "TS-CHIEF", "ROCKET",
         "STC", "ResNet", "ProximityForest", "RISE", "SRPM–CNN"),
        ("0.768", "0.878", "0.859", "0.985", "0.91", "1.0", "0.860", "0.855", "0.899", "0.839",
         "0.884", "0.873", "0.851", "0.93"))), "https://link.springer.com/article/10.1007/s40747-021-00296-y#Tab3",
          "Tables 2 and 3, ECG200 sensitivity only")
    for test, items in additions.items():
        assert test not in existing and len({r["model"] for r in items}) == len(items), test
        card = json.loads((conv / test / "card.json").read_text())
        direction = card["metric"]["direction"]
        eligible = sorted((r for r in items if r["included"] == "True"),
                          key=lambda r: Decimal(r["score"]), reverse=direction == "higher")
        assert eligible, test
        best, worst = eligible[0], eligible[-1]
        metric = card["metric"].get("name") or card["metric"]["id"]
        protocols.append(dict(test=test, metric=metric, direction=direction, n_included=str(len(eligible)),
                              weakest=worst["score"], weakest_model=worst["model"],
                              median=str(median(Decimal(r["score"]) for r in eligible)), best=best["score"],
                              best_model=" | ".join(r["model"] for r in eligible if r["score"] == best["score"]),
                              protocol="same units" if test == CASMI else "same split",
                              protocol_note=card["split"]["description"],
                              list_status="partial" if test == "ecg200" else "complete", list_note=sources[test]))
        rows.extend(items)
    return rows, protocols, sources


if __name__ == "__main__":
    backup = ROOT / "backup_2026-12-03" / SPECIALISTS.relative_to(ROOT)
    row_file = "published_specialists.csv"
    protocol_file = "benchmark_protocol.csv"
    row_fields, old_rows = read_csv(backup / row_file)
    protocol_fields, old_protocols = read_csv(backup / protocol_file)
    rows, audit = apply(old_rows)
    protocols = summarise(rows, old_protocols)
    rows, protocols, sources = added_lists(rows, protocols)
    (ROUND / "specialist_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    for name, fields, contents in ((row_file, row_fields, rows), (protocol_file, protocol_fields, protocols)):
        current_fields, current = read_csv(SPECIALISTS / name)
        _, original = read_csv(backup / name)
        if name == row_file:
            current = [
                {**row, "kind": "general-purpose language or vision-language model"}
                if row["model"] == "AlchemBERT" and row["included"] == "False" else row
                for row in current
            ]
        _, pre_round = read_csv(W9 / "before" / SPECIALISTS.relative_to(ROOT) / name)
        earlier_ecg = ([r for r in current if r["test"] != "ecg200"] == [r for r in contents if r["test"] != "ecg200"]
                       and any(r["test"] == "ecg200" for r in current))
        if current_fields != fields or (current not in (original, contents, pre_round) and not earlier_ecg):
            raise ValueError(f"{SPECIALISTS / name}: changed since the pre-run backup")
        if read_csv(SPECIALISTS / name)[1] != contents:
            write_csv(SPECIALISTS / name, fields, contents)
    (ROUND / "specialist_changes.json").write_text(json.dumps(audit, indent=2) + "\n")
