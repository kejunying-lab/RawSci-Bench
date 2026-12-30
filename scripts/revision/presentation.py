"""Render revision prompts against the matching frozen archive without rewriting it."""

import csv
import json
import hashlib


def require(ok, message):
    if not ok:
        raise ValueError(message)


def convert(rb, root, card, prompts, grading, checks):
    task = card["id"]
    target = root / "tasks" / task
    if not (target / "card.json").is_file():
        return card, prompts, grading, checks
    manifest = rb.load_json(root / "preflight.json")
    spec = next(x for x in manifest["verified"] if x["task"] == task)
    if card.get("presentation"):
        require(
            all(checks[k] == spec[k] for k in ("prompts_sha256", "grading_sha256", "card_sha256")),
            f"{task}: unknown revision",
        )
        return card, prompts, grading, checks
    require(checks["prompts_sha256"] == spec["original_prompts"], f"{task}: wrong release")
    revised = rb.load_json(target / "card.json")
    updated = rb.load_json(target / "checks.json")
    require(rb.sha_file(target / "card.json") == spec["card_sha256"], "revised card changed")
    if (target / "prompts.jsonl").exists():
        rows = [json.loads(line) for line in (target / "prompts.jsonl").read_bytes().splitlines()]
        key = rb.load_json(target / "grading.json")
    else:
        # Recreate the two non-redistributable bundles from local observations.
        require(task in ("w6-tape", "w6-rxnmapper-v2"), "missing revision bundle")
        lengths = {}
        rows = []
        key = dict(grading, version=revised["version"])
        for r in prompts:
            if r["view"] == "record":
                lengths[r["item_id"]] = len(rb.parse_observations(card, r)[0][0])
        for r in prompts:
            uid = r["item_id"]
            before, after = rb.prompt_edges(card, uid)
            length = lengths[uid] if task == "w6-tape" else None
            prefix, suffix = rb.prompt_edges(revised, uid, length=length)
            row = dict(
                r, version=revised["version"], prompt=prefix + r["prompt"][len(before) : -len(after)] + suffix
            )
            if length is not None:
                row["sequence_length"] = length
            rows.append(row)
    source = lambda k: {u["source_id"]: u for u in k["units"].values()}
    require(
        len(key["units"]) == len(grading["units"]) and source(key) == source(grading), "revised sample drift"
    )
    for name, raw in [("prompts", rb.jsonl_bytes(rows)), ("grading", rb.json_bytes(key))]:
        require(
            rb.sha_bytes(raw) == spec[name + "_sha256"] == updated[name + "_sha256"],
            f"{task}: {name} mismatch",
        )
    return revised, rows, key, updated


def external_unit(row):
    if not row["version"].endswith(".R2.20261224"):
        return row["item_id"]
    payload = json.dumps([row["task_id"], row["version"], row["item_id"]]).encode()
    return "r" + hashlib.sha256(payload).hexdigest()[:20]


def references(root):
    result = {}
    with (root / "specialists/published_specialists.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["included"] == "True":
                result.setdefault(r["test"], []).append(float(r["score"]))
    return result
