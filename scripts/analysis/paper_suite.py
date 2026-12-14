"""Project paths and the suite changes approved for the 2 December correction."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2]))
FROZEN = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
W1 = ROOT / "workers/round_2026-12-03/w1"
W9 = W1.with_name("w9")
ROUND = W1.with_name("w11")
W13 = ROUND.parent.parent / "round_2026-12-14_astra63/w13"
ARTIFACTS = Path(os.environ.get("RAWSCI_ARTIFACTS", ROUND))
EXPERIMENT = Path(os.environ.get("RAWSCI_EXPERIMENT", FROZEN))
SPECIALISTS = ROOT / "workers/nature-2026-11-27/specialist-lists/output"
SENSITIVITY_ONLY = ("ecg200", "w8-ogbg-molhiv")
EXCLUSIONS = {
    "w10-bonn-epilepsy-eeg": (
        "The conversion uses a third-party resplit. The original paper defines no test split, "
        "and no specialist was evaluated on the five-class task of this conversion."
    ),
    "w10-abide-fmri-asd": (
        "The prompt contains summary statistics computed during conversion. "
        "ABIDE has no official test split."
    ),
    "ecg200": (
        "The archive describes the abnormal class as myocardial infarction, while the source thesis "
        "describes it as premature beats. The outcome definition cannot be reconciled from the sources."
    ),
    "w8-ogbg-molhiv": "The sample holds one positive unit, which does not support a ROC-AUC.",
}
REPLACEMENTS = {
    "w6-scgpt-hpancreas": "w6-scgpt-hpancreas-allgenes",
    "g4-german-covid-nowcast": "g4-german-covid-nowcast-revisions",
}
GROUP_B = (
    "w3-bh-hte-ood", "w6-trialbench", "chemllmbench-iupac", "w8-bprna-new",
    "w8-bprna-ts0-macro", "w6-completerxn", "w6-bend", "w8-ogbg-molhiv",
    "g3-w2-hint-phase-i", "ecg200",
)
CASMI = "w8-casmi-2016-cat1-resumed"
NOWCAST = REPLACEMENTS["g4-german-covid-nowcast"]
PENDING = (*REPLACEMENTS.values(), *GROUP_B, CASMI)
ASTRA = "gpt-6.3-astra"
PRIOR_FRONTIER = ("claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-astra", "gpt-6.2-sol",
                  "gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash")
FRONTIER = (*PRIOR_FRONTIER, ASTRA)
IMAGE_GEMINI = ("gemini-4-neon", "gemini-4-hydrogen")
IMAGE_TESTS = (
    "w9-medmnist-blood", "w9-medmnist-pneumonia", "w9-medmnist-organa", "w3-pathmnist",
    "w10-brain-tumor-mri", "w8-isic2018-task3", "w8-geobench-eurosat-rgb",
    "w3-geo-bench-bigearthnet", "w8-galaxy10-decals",
)
AFTER_TRAINING = ("w4-neon-prospective", "w7-protein-post-contacts")
MELTOME = "w8-flip-meltome-mixed"
TRUTH = ROOT / "workers/cell_2026-12-03/ground_truth.csv"
TRUTH_FIELDS = ("truth_kind", "truth_facts", "truth_quote", "truth_url")
ADDED_LABELS = {
    "w6-scgpt-hpancreas-allgenes": ("Pancreas cell types", "literature"),
    NOWCAST: ("COVID-19 nowcast", "domain_rules"),
    "w3-bh-hte-ood": ("Reaction success", "domain_rules"),
    "w6-trialbench": ("Trial duration", "literature"),
    "chemllmbench-iupac": ("IUPAC naming", "domain_rules"),
    "w8-bprna-new": ("RNA structure in new families", "domain_rules"),
    "w8-bprna-ts0-macro": ("RNA structure in TS0", "domain_rules"),
    "w6-completerxn": ("Reaction completion", "domain_rules"),
    "w6-bend": ("Gene finding", "zero_entity"),
    "w8-ogbg-molhiv": ("HIV inhibition assay", "domain_rules"),
    "g3-w2-hint-phase-i": ("Phase I trial outcome", "literature"),
    "ecg200": ("ECG200 heartbeat", "zero_entity"),
    CASMI: ("Metabolite from MS/MS", "zero_entity"),
}
COMPARATOR_UPDATES = (
    "g4-german-covid-nowcast",
    "matbench-discovery-stability",
    "w8-uspto-mit",
    MELTOME,
    *PENDING,
)
LIST_UPDATES = (*COMPARATOR_UPDATES, "matbench-bulk-modulus", "w8-galaxy10-decals", "w8-uspto-50k")


def configure_common(common):
    """Provide new display metadata to analysis tools without editing figure code."""
    constants = common._site_constants()
    common.FRONTIER = list(FRONTIER)
    common.MODEL_LABEL[ASTRA] = "GPT-6.3 Astra"
    for test, (name, regime) in ADDED_LABELS.items():
        common.NAMES[test] = name
        constants["TASK_REGIME"][test] = regime
    constants["DENSE_TASKS"].add("ecg200")


def json_lines(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


@lru_cache
def archived_record_run(test, model, frozen=FROZEN):
    """Inspect the frozen arm against the sampled units and peer prompts."""
    folder = frozen / "conversions" / test
    run = folder / "runs" / model
    result = dict(run_path=str(run), state="absent", ended_utc="", sampled_units="",
                  record_responses=0, prompts_sha256="", matching_peers="",
                  prompt_mismatches="", eligible=False, missing_path="",
                  predictions_sha256="", client="", client_version="", prompt_transport="")
    try:
        sampled = set(json.loads((folder / "grading.json").read_text())["units"])
        result["sampled_units"] = len(sampled)
        meta = json.loads((run / "run.json").read_text())
        result.update(state=meta["state"], ended_utc=meta.get("ended_utc"),
                      **{key: meta.get(key, "") for key in (
                          "prompts_sha256", "predictions_sha256", "client",
                          "client_version", "prompt_transport")})
        raw = (run / "predictions.jsonl").read_bytes()
        records = [r for r in json_lines(raw) if r["view"] == "record" and not r.get("error")
                   and isinstance(r.get("prediction"), str)
                   and (r["prediction"].strip() or r.get("tool_use"))]
        hashes = {r["item_id"]: r["prompt_sha256"] for r in records}
        result["record_responses"] = len(sampled & hashes.keys())
        if meta["state"] != "completed":
            return result
        prompt_bytes = (folder / "prompts.jsonl").read_bytes()
        expected = {r["item_id"]: hashlib.sha256(r["prompt"].encode()).hexdigest()
                    for r in json_lines(prompt_bytes) if r["view"] == "record"}
        mismatches = []
        if (hashlib.sha256(prompt_bytes).hexdigest() != meta["prompts_sha256"]
                or any(expected.get(unit) != digest for unit, digest in hashes.items())):
            mismatches.append("frozen prompt schedule")
        if hashlib.sha256(raw).hexdigest() != meta["predictions_sha256"]:
            mismatches.append("prediction file digest")
        if hashlib.sha256((folder / "grading.json").read_bytes()).hexdigest() != meta["grading_sha256"]:
            mismatches.append("grading file digest")
        if test in IMAGE_TESTS and model in IMAGE_GEMINI and (
                result["client"], result["prompt_transport"]) != ("agy", "acp"):
            mismatches.append("agy ACP transport")
        peers = []
        for peer in PRIOR_FRONTIER:
            if peer == model:
                continue
            peer_run = folder / "runs" / peer
            peer_meta_path = peer_run / "run.json"
            if not peer_meta_path.is_file():
                continue
            peer_meta = json.loads(peer_meta_path.read_text())
            if peer_meta["state"] != "completed":
                continue
            peer_hashes = {r["item_id"]: r["prompt_sha256"] for r in
                           json_lines((peer_run / "predictions.jsonl").read_bytes())
                           if r["view"] == "record"}
            if (peer_meta["prompts_sha256"] == meta["prompts_sha256"]
                    and all(peer_hashes.get(unit) == digest for unit, digest in hashes.items())):
                peers.append(peer)
            else:
                mismatches.append(peer)
        result.update(matching_peers="; ".join(peers), prompt_mismatches="; ".join(mismatches),
                      eligible=bool(peers) and not mismatches
                      and hashes.keys() == sampled == expected.keys() and len(records) == len(sampled))
    except FileNotFoundError as error:
        result["missing_path"] = error.filename
    return result


def added_run(test, model):
    return model == ASTRA or (model in IMAGE_GEMINI and test in IMAGE_TESTS)


@lru_cache
def run_inventory(path):
    return {(r["test"], r["model"]): r for r in json.loads(Path(path).read_text())}


def record_run_status(test, model, frozen=FROZEN):
    inventory = os.environ.get("RAWSCI_RUN_INVENTORY")
    if inventory and frozen == FROZEN and added_run(test, model):
        return run_inventory(inventory)[test, model]
    return archived_record_run(test, model, frozen)


def untested_reason(test, model, frozen=FROZEN):
    if model == ASTRA:
        path = frozen / "conversions" / test / "runs" / model / "run.json"
        # Astra has no arm scheduled on the excluded conversions or controls.
        inventory = os.environ.get("RAWSCI_RUN_INVENTORY")
        if inventory and frozen == FROZEN and (test, model) not in run_inventory(inventory):
            return "GPT-6.3 Astra was not scheduled on this benchmark."
        if not inventory and not path.is_file():
            return "No completed GPT-6.3 Astra record run."
        archive = record_run_status(test, model, frozen)
        if archive["eligible"]:
            return ""
        if archive["state"] == "completed":
            return "The archived run does not meet sampled record coverage or prompt integrity requirements."
        return "No completed GPT-6.3 Astra record run."
    reason = ""
    if model == "gemini-3.8-flash" and test in PENDING:
        reason = "Gemini 3.8 Flash was retired from the client before these runs."
    if test == "w6-bend" and model == "gemini-4-neon":
        reason = "The run was stopped after calls averaged 1.6 h and 9 of 19 attempts failed."
    if test == "w6-bend" and model == "gemini-4-hydrogen":
        reason = "Gemini 4 Hydrogen was not run on BEND."
    path = frozen / "conversions" / test / "card.json"
    if not reason and model.startswith("gemini-") and path.is_file():
        card = json.loads(path.read_text())
        if any(observation.get("kind") == "image" for observation in card.get("observations", ())):
            reason = "The Gemini client accepts text only."
            if model == "gemini-3.8-flash":
                return reason
    if reason:
        archive = record_run_status(test, model, frozen)
        if archive["eligible"]:
            return ""
        if archive["state"] == "completed":
            return "The archived run does not meet sampled record coverage or prompt integrity requirements."
    return reason


def required_views(test, model):
    if model == ASTRA:
        return ("record",)
    return ("record", "metadata") if test in REPLACEMENTS.values() or test == CASMI or (
        test in GROUP_B and model in {"claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"}
    ) else ("record",)


def retired_flash_benchmarks():
    results = EXPERIMENT / "results.json"
    scored = json.loads(results.read_text())["tests"] if results.is_file() else {}
    return {test for test in PENDING
            if "gemini-3.8-flash" not in scored.get(test, {}).get("zero", {})
            and untested_reason(test, "gemini-3.8-flash")}


def run_gaps(frozen=FROZEN):
    gaps = {}
    for test in PENDING:
        for model in PRIOR_FRONTIER:
            if untested_reason(test, model, frozen):
                continue
            run = frozen / "conversions" / test / "runs" / model
            try:
                meta = json.loads((run / "run.json").read_text())
                predictions = (run / "predictions.jsonl").read_bytes()
            except FileNotFoundError as error:
                gaps.setdefault(test, []).append(f"Required data file not found: {error.filename}")
                continue
            rows = [json.loads(line) for line in predictions.splitlines()]
            keys = {(r["view"], r["item_id"]) for r in rows if not r.get("error")}
            schedule = [json.loads(line) for line in (run.parents[1] / "prompts.jsonl").read_bytes().splitlines()]
            expected = {(r["view"], r["item_id"]) for r in schedule if r["view"] in required_views(test, model)}
            if meta["state"] != "completed" or not expected <= keys:
                gaps.setdefault(test, []).append(f"{run}: {meta['state']}, {len(expected - keys)} missing units")
    return gaps


def corrected_manifest(frozen=FROZEN):
    manifest = json.loads((frozen / "kept_v2_manifest.json").read_text())
    gaps = run_gaps(frozen)
    added = [test for test in PENDING if test not in EXCLUSIONS and test not in gaps]
    for key in ("main_51", "main_36"):
        if not (set(EXCLUSIONS) - set(SENSITIVITY_ONLY)) <= set(manifest[key]):
            raise ValueError(f"Unexpected source membership for {key} in {frozen}")
        retained = [test for test in manifest[key] if test not in EXCLUSIONS and test not in REPLACEMENTS]
        manifest[key] = list(dict.fromkeys([*retained, *added]))
    for key, values in manifest.items():
        if key.startswith("excluded_") or key == "dropped_redundant_24":
            manifest[key] = [test for test in values if test not in added]
    manifest["excluded_adjudicated_conversion"] = list(EXCLUSIONS)
    manifest["excluded_replaced_conversion"] = list(REPLACEMENTS)
    manifest["excluded_incomplete_runs"] = sorted(set(gaps) - set(EXCLUSIONS))
    return manifest
