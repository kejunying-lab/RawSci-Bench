#!/usr/bin/env python3
"""Experiment 1: paired comparisons on the same test units.

For every test and every pair of runs that both exist and are completed, scores the
difference (second minus first) on the units both runs answered, with the tool's own
scorer and its unit bootstrap (seed 20261123). Three kinds of pair:
  generation  older model -> newer model of one family, record view, exp1 runs
  examples    zero-shot -> eight worked examples, same model, record view
  record      record removed -> record given, same model (exp1 metadata view, else the
              earlier run's metadata view in rawbench-work/conversions)
A difference counts when its 95% interval excludes zero. Lower-is-better metrics are
turned so that a positive difference always means the second run did better.
Writes exp1/pairs.json and prints the tables. Reads stored answers only; calls no model.
"""
import importlib.util, json, os, sys
from pathlib import Path

X = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
W = X.parent
os.environ["RAWBENCH_WORK"] = str(W)
spec = importlib.util.spec_from_file_location("rb", Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)

# LENIENT=1: also accept an answer line wrapped in Markdown emphasis or code marks ("**ANSWER: 0.55**"),
# for every model alike. A sensitivity check on the protocol's strict parser; output goes to pairs_lenient.json.
LENIENT = os.environ.get("LENIENT") == "1"
MARKED = __import__("re").compile(r"^[ \t>#*_`-]*ANSWER[ \t*_`]*:[ \t*_`]*(.*?)[ \t*_`]*$", __import__("re").I | __import__("re").M)
if LENIENT:
    strict_parse = rb.parse_answer

    def lenient_parse(response, target, metric=None, candidates=()):
        if target["type"] != "structured" and response:
            response = MARKED.sub(lambda m: "ANSWER: " + m.group(1), response)
        value = strict_parse(response, target, metric, candidates)
        if value is None and target["type"] == "structured" and response:
            # reasoning written before the answer: take the last fenced block
            fences = list(rb.CODE_FENCE.finditer(response))
            if fences:
                value = rb.decode_structured(fences[-1].group(0), target)
        return value

    rb.parse_answer = lenient_parse

MANIFEST = json.loads((X / "kept_v2_manifest.json").read_text()) if (X / "kept_v2_manifest.json").is_file() else None
MAIN_SET = set(MANIFEST["main_36"]) if MANIFEST else None
FAMILIES = {"Claude Opus": ["claude-opus-4-5", "claude-opus-5", "claude-opus-5-5"],
            "GPT Sol": ["gpt-5.6-sol", "gpt-6-sol", "gpt-6.2-sol"]}
NEWEST = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
SHOTS = "-k8"
PROSPECTIVE = {"w4-neon-prospective", "w4-tu-continuation", "w7-protein-post-contacts"}  # reported on their own


def load(folder):
    card, prompts, grading, checks = rb.verified_conversion(folder)
    return {"folder": folder, "card": card, "prompts": prompts, "grading": grading, "units": grading["units"]}


def answers(conv, run_dir, view):
    """Accepted answers of one view, built as rb.score_run builds them."""
    path = run_dir / "run.json"
    if not path.is_file() or json.loads(path.read_text())["state"] != "completed":
        return None
    meta, rows = rb.read_run(run_dir, conv["prompts"], conv["grading"])
    if meta.get("state") != "completed":
        return None
    card, units = conv["card"], conv["units"]
    group = {unit: row for (key, unit), row in rows.items() if key == view}
    if len(group) < len(units):
        return None
    parsed, accepted = rb.scoring_answers(card, units, group)
    if ("scorer" in card["metric"] and not any(answer is not None for answer in parsed.values())
            and not any(row.get("rejected") for row in group.values())):
        return None
    # Paired comparisons use the units with an answer from the model in both conditions (Methods, Statistics).
    # A unit that the requested model declined (listed in rejected.jsonl) has no answer, so it leaves the pair;
    # its trivial answer counts only in the score of a single condition.
    accepted = {unit: answer for unit, answer in accepted.items() if not group.get(unit, {}).get("rejected")}
    return accepted or None


def difference(conv, first, second):
    """second minus first on the common units, turned so positive means second is better."""
    card, units = conv["card"], conv["units"]
    gold = rb.stored_keys(card, units)
    native = "scorer" in card["metric"]
    common = first.keys() & second.keys()
    pair = [u for u in units if u in common] if native else sorted(common)
    if native:
        est = rb.native_run_scorer(conv["folder"], card["metric"], units, gold)(pair, second, first)
    else:
        est = rb.builtin_estimate(card, units, gold, pair, second, first)
    if est["value"] is None:
        return None
    sign = 1 if card["metric"]["direction"] == "higher" else -1
    lo, hi = est["interval"] or (None, None)
    if sign < 0 and lo is not None:
        lo, hi = -hi, -lo
    d = sign * est["value"]
    verdict = "n/a" if lo is None else ("better" if lo > 0 else "worse" if hi < 0 else "no difference")
    return {"diff": d, "lo": lo, "hi": hi, "units": len(pair), "verdict": verdict}


def main():
    changes = json.loads(Path('./workers/round_2026-12-03/w1/parser_changes.json').read_text())
    affected = set(('w6-scgpt-hpancreas-allgenes', 'g4-german-covid-nowcast-revisions', 'w3-bh-hte-ood', 'w6-trialbench', 'chemllmbench-iupac', 'w8-bprna-new', 'w8-bprna-ts0-macro', 'w6-completerxn', 'w6-bend', 'w8-ogbg-molhiv', 'g3-w2-hint-phase-i', 'ecg200', 'w8-casmi-2016-cat1-resumed')) | {row['test'].removesuffix('-k8') for row in changes if row['score_eligible']}
    def keep_cid(name):
        if name in PROSPECTIVE:
            return False
        base = name[:-len(SHOTS)] if name.endswith(SHOTS) else name
        return base in MAIN_SET and base in affected

    tests = {p.name: load(p) for p in sorted((X / "conversions").iterdir())
             if (p / "card.json").is_file() and keep_cid(p.name)}
    earlier = {p.name: p for p in sorted((W / "conversions").iterdir()) if (p / "runs").is_dir()}
    out = {"generation": {}, "examples": {}, "record": {}}
    for cid, conv in tests.items():
        if cid.endswith(SHOTS) or cid in PROSPECTIVE:
            continue
        runs = conv["folder"] / "runs"
        for family, ladder in FAMILIES.items():
            # Generations are compared on the benchmarks chosen for the oldest release of the line (Methods); later
            # reference runs of a middle release on other benchmarks do not enter the comparison.
            if answers(conv, runs / ladder[0], "record") is None:
                continue
            for i, older in enumerate(ladder):
                for newer in ladder[i + 1:]:
                    a, b = answers(conv, runs / older, "record"), answers(conv, runs / newer, "record")
                    if a is not None and b is not None:
                        r = difference(conv, a, b)
                        if r:
                            out["generation"].setdefault(f"{older} -> {newer}", {})[cid] = r
        for model in NEWEST:
            zero = answers(conv, runs / model, "record")
            if zero is None:
                continue
            shots_folder = X / "conversions" / (cid + SHOTS)
            if shots_folder.is_dir():
                k8 = tests[cid + SHOTS]
                assert k8["units"] == conv["units"], cid
                shot = answers(k8, shots_folder / "runs" / model, "record")
                if shot is not None:
                    r = difference(conv, zero, shot)
                    if r:
                        out["examples"].setdefault(model, {})[cid] = r
            removed, source = answers(conv, runs / model, "metadata"), "exp1"
            copy = X / "removed" / "conversions" / cid  # record-removed view run in a copy (client updated)
            if removed is None and (copy / "runs" / model).is_dir():
                rc = load(copy)
                assert rc["units"] == conv["units"], cid
                removed, source = answers(rc, copy / "runs" / model, "metadata"), "removed copy"
            if removed is None and cid in earlier:
                old = load(earlier[cid])
                if old["prompts"] == conv["prompts"]:
                    removed, source = answers(old, earlier[cid] / "runs" / model, "metadata"), "earlier"
            if removed is not None:
                r = difference(conv, removed, zero)
                if r:
                    out["record"].setdefault(model, {})[cid] = {**r, "removed_from": source}
    nowcast = 'g4-german-covid-nowcast-revisions'
    for model, records in out['record'].items():
        if nowcast not in records:
            continue
        views = json.loads((X / 'conversions' / nowcast / 'scores.json').read_text())['models'][model]
        est = views['record_minus_metadata']
        lo, hi = (-est['interval'][1], -est['interval'][0]) if est['interval'] else (None, None)
        records[nowcast] = {'diff': -est['value'], 'lo': lo, 'hi': hi, 'units': est['units'],
                            'verdict': 'n/a' if lo is None else 'better' if lo > 0 else 'worse' if hi < 0 else 'no difference',
                            'removed_from': 'exp1 with frozen forecast for missing values'}
    archive = (Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))) / ('pairs_lenient.json' if LENIENT else 'pairs.json')
    previous = json.loads(archive.read_text())['pairs']
    for kind, groups in previous.items():
        for label, pairs in groups.items():
            unaffected = {key: row for key, row in pairs.items()
                          if key in MAIN_SET and key not in affected}
            if unaffected:
                out[kind][label] = dict(sorted((unaffected | out[kind].get(label, {})).items()))
    summary = {kind: {name: {v: sum(r["verdict"] == v for r in rows.values())
                             for v in ("better", "no difference", "worse")} | {"tests": len(rows)}
                      for name, rows in groups.items()} for kind, groups in out.items()}
    (X / ("pairs_lenient.json" if LENIENT else "pairs.json")).write_text(json.dumps({"pairs": out, "summary": summary}, indent=1) + "\n")
    for kind, groups in out.items():
        print(f"\n== {kind}: positive = second run better")
        for name, rows in groups.items():
            s = summary[kind][name]
            print(f"  {name}: tests {s['tests']}  better {s['better']}  no difference {s['no difference']}  worse {s['worse']}")
            for cid, r in rows.items():
                print(f"      {cid[:36]:36} {r['diff']:+9.3f} [{'' if r['lo'] is None else format(r['lo'], '+9.3f')}, {'' if r['hi'] is None else format(r['hi'], '+9.3f')}] n={r['units']:2}  {r['verdict']}"
                      + (f"  ({r['removed_from']})" if "removed_from" in r else ""))


if __name__ == "__main__":
    main()
