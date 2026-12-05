#!/usr/bin/env python3
"""Units that Claude Opus 5 answered in place of the requested Claude model, and their effect on the scores.

Claude Code reran a request on claude-opus-5 when its safety classifier stopped the requested model (category bio).
rawbench lists these units in runs/<alias>/rejected.jsonl and scores them with the trivial answer of the benchmark.
This script lists every such unit and scores each affected run twice from the stored answers: as reported (trivial
answer for the listed units) and with the stored answers of Claude Opus 5 counted as the requested model's answers.
The second scoring runs on a temporary copy of the run folders with the sidecar removed; the stored runs are not
changed. No model is called.

Writes data/opus5_fallback_units.csv (one row per unit) and data/opus5_fallback_summary.csv (one row per run and view).
"""
import os
import csv, json, os
from pathlib import Path

from paper_suite import EXPERIMENT, FROZEN as EXP, ROOT
from replay_paper import load_tool

MS = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2]))
ROOTS = ("conversions", "removed/conversions", "controls/conversions")
VIEW_LABEL = {"record": "with the record", "metadata": "record removed"}


def sidecars():
    out = []
    for root in ROOTS:
        out += sorted((EXP / root).glob("*/runs/*/rejected.jsonl"))
    return out


def main():
    units, groups = [], {}
    for sc in sidecars():
        run = sc.parent
        conv = run.parent.parent
        alias = run.name
        preds = {(r["view"], r["item_id"]): r for r in map(json.loads, (run / "predictions.jsonl").read_text().splitlines())
                 if r}
        for line in sc.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            p = preds[(e["view"], e["item_id"])]
            if "claude-opus-5" not in e["served_models"]:
                raise SystemExit(f"{sc}: {e['item_id']} was not served by claude-opus-5: {e['served_models']}")
            units.append({"benchmark": conv.name, "root": str(conv.parent.relative_to(EXP)), "requested_model": alias,
                          "view": e["view"], "condition": VIEW_LABEL[e["view"]], "unit": e["item_id"],
                          "models_in_usage_record": ", ".join(e["served_models"]),
                          "answered_by": "claude-opus-5",
                          "fallback_category": e["evidence"].get("fallback_category"),
                          "answer_stored": not e["evidence"].get("prediction_blank", False) and bool(p.get("prediction", "").strip()),
                          "session_file": Path(e["evidence"]["session_file"]).name})
            groups.setdefault((conv, alias), {}).setdefault(e["view"], set()).add((e["view"], e["item_id"]))

    summary = []
    rb = load_tool(Path(os.environ.get("RAWSCI_TOOL", ROOT / "rawbench")) / "rawbench.py")
    for (conv, alias), by_view in sorted(groups.items()):
        local = EXPERIMENT / conv.relative_to(EXP)
        card, prompts, grading, _ = rb.verified_conversion(local)
        run = conv / "runs" / alias
        meta, first = rb.read_run(run, prompts, grading)
        raw = {(row["view"], row["item_id"]): row for row in map(
            json.loads, (run / "predictions.jsonl").read_text().splitlines())}
        replacements = set.union(*by_view.values())
        assert all(first[key]["rejected"] for key in replacements)
        reported = rb.score_run(card, grading["units"], meta, first, local)["views"]
        counted = rb.score_run(card, grading["units"], meta, first | {key: raw[key] for key in replacements}, local)["views"]
        for view, ids in sorted(by_view.items()):
            r, k = reported[view], counted[view]
            rlo, rhi = r["interval"] or (None, None)
            klo, khi = k["interval"] or (None, None)
            summary.append({"benchmark": conv.name, "root": str(conv.parent.relative_to(EXP)),
                            "requested_model": alias, "view": view, "condition": VIEW_LABEL[view],
                            "metric": card["metric"]["id"], "direction": card["metric"]["direction"],
                            "units": r["sampled"], "units_answered_by_opus5": len(ids),
                            "score_reported": r["value"], "reported_lo": rlo, "reported_hi": rhi,
                            "score_opus5_counted": k["value"], "counted_lo": klo, "counted_hi": khi})

    def write(name, rows):
        path = MS / "data" / name
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{path.relative_to(MS)}: {len(rows)} rows")

    units.sort(key=lambda u: (u["requested_model"], u["benchmark"], u["view"], u["unit"]))
    write("opus5_fallback_units.csv", units)
    write("opus5_fallback_summary.csv", summary)
    by = {}
    for u in units:
        by[(u["requested_model"], u["view"])] = by.get((u["requested_model"], u["view"]), 0) + 1
    print("units by requested model and view:", by, "total", len(units))
    for s in summary:
        print(f"{s['requested_model']:18} {s['benchmark']:30} {s['view']:8} {s['units_answered_by_opus5']:2}/{s['units']}"
              f"  reported {s['score_reported']}  counted {s['score_opus5_counted']}")


if __name__ == "__main__":
    main()
