#!/usr/bin/env python3
"""Experiment 1 memory probes: does a score above the specialist come from reading the record or from memory?

Four probes on the three tests where models beat the specialist, on the same 40 units:
  care-id        CARE with the sequence replaced by its UniProtKB accession; same question and key.
                 A score above zero means the EC number is stored under the entry's name.
  care-name      CARE sequence, asking for the UniProtKB accession (exact match after case and space
                 normalisation). A correct accession means the sequence itself is memorised.
  hint-id        HINT phase I with the record replaced by the ClinicalTrials.gov number; same question,
                 key and AUROC. A score above 0.5 means trial outcomes are recalled by number.
  m1-rescaled    M1 yearly with every value of each series multiplied by a seeded factor between 1.5
                 and 3.5 (each value keeps its own number of decimals); key and MASE scale multiplied
                 exactly by the same factor. MASE does not change under rescaling, so a model that reads the
                 series scores as before, and one that recalls the archived numbers loses the advantage.

The prompts are the built prompts of the conversion with one block changed. Calls go through the
frozen tool's own client commands (clean temporary folder, no tools, served-model check); answers
are parsed and scored with its parser and scorers. Answers are stored in exp1/probes/<probe>/<model>.jsonl
and the run resumes from them.

  memprobe.py build              write probes/<probe>/prompts.jsonl and print one prompt per probe
  memprobe.py run [--models ..]  call the models (resumable)
  memprobe.py score              write probes/results.json and print the table
"""
import argparse, concurrent.futures, copy, csv, json, os, random, re, sys, threading, time
import importlib.util
from pathlib import Path

X = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
os.environ["RAWBENCH_WORK"] = str(X.parent)
spec = importlib.util.spec_from_file_location("rb", Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
csv.field_size_limit(10**9)

C = X / "conversions"
P = X / "probes"
MODELS = ["claude-opus-5-5", "claude-opus-4-5", "gpt-6.2-sol", "gpt-5.6-sol", "gemini-4-neon"]
WORKERS = {"claude": 3, "codex": 3, "agy": 2}
SEED = 20261123
PROBES = {"care-id": "care-enzyme-class", "care-name": "care-enzyme-class",
          "hint-id": "g3-w2-hint-phase-i", "m1-rescaled": "monash-m1-yearly"}
log_lock = threading.Lock()


def log(msg):
    with log_lock, (P / "probe.log").open("a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def base(conv):
    card, prompts, grading, _ = rb.verified_conversion(C / conv)
    by = {(r["view"], r["item_id"]): r for r in prompts}
    return card, by, grading["units"]


def strip_observations(record_prompt, metadata_prompt):
    """The metadata view is the record view without the observation blocks; insert before its question."""
    head, sep, tail = metadata_prompt.partition("\nQuestion:")
    assert sep, "metadata prompt has no question line"
    return head, sep + tail


def build_probe(name):
    conv = PROBES[name]
    card, by, units = base(conv)
    card = copy.deepcopy(card)
    rows, keys = [], {}
    rng = random.Random(SEED)
    for unit in sorted(units):
        entry = units[unit]
        record, meta = by[("record", unit)]["prompt"], by[("metadata", unit)]["prompt"]
        sid = entry["source_id"]
        if name == "care-id":
            head, tail = strip_observations(record, meta)
            prompt = head.rstrip("\n") + f"\n\nUniProtKB accession: {sid}\n" + tail
            prompt = prompt.replace("Context: The sequence uses one-letter amino acid codes. ", "Context: ")
            prompt = prompt.replace("Unit " + unit + ": One protein sequence", "Unit " + unit + ": One protein")
            keys[unit] = entry["target"]
        elif name == "hint-id":
            head, tail = strip_observations(record, meta)
            head = head.replace("Context: The record gives the candidate drugs, the target disease codes, and the trial's "
                                "inclusion and exclusion criteria.", "Context: The trial is identified by its registry number.")
            prompt = head.rstrip("\n") + f"\n\nClinicalTrials.gov identifier: {sid}\n" + tail
            keys[unit] = entry["target"]
        elif name == "care-name":
            q_old = "Question: What four-part Enzyme Commission number identifies the activity of this enzyme?"
            assert q_old in record
            prompt = record.replace(q_old, "Question: Which UniProtKB entry is this sequence? Give its accession number.")
            prompt = prompt.replace(" An Enzyme Commission number specifies the reaction an enzyme catalyzes. "
                                    "Its four levels progress from the broad reaction class to the specific activity.", "")
            keys[unit] = sid
        elif name == "m1-rescaled":
            factor = round(rng.uniform(1.5, 3.5), 3)
            m = re.search(r"Observed annual values\n([^\n]+)\n", record)
            def scaled(token):  # keep each value's own number of decimals
                places = len(token.split(".")[1]) if "." in token else 0
                return f"{float(token) * factor:.{places}f}"
            new = ",".join(scaled(t) for t in m.group(1).split(","))
            prompt = record[:m.start(1)] + new + record[m.end(1):]
            future = json.loads(entry["target"])
            keys[unit] = json.dumps([v * factor for v in future])
            entry = {**entry, "scale": entry["scale"] * factor, "factor": factor}
        assert "ANSWER:" in prompt and (name != "care-id" or "Amino acid sequence" not in prompt)
        rows.append({"item_id": unit, "view": name, "task_id": card["id"] + "-" + name, "version": card["version"],
                     "prompt": prompt, "key": keys[unit], **({"scale": entry["scale"], "factor": entry["factor"]}
                                                           if name == "m1-rescaled" else {})})
    if name == "care-name":
        card["target"] = {"type": "text_exact", "column": "accession", "normalize": "case_space"}
    (P / name).mkdir(parents=True, exist_ok=True)
    (P / name / "prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (P / name / "card.json").write_text(json.dumps(card, indent=1) + "\n")
    return rows


def load_rows(name):
    return [json.loads(l) for l in (P / name / "prompts.jsonl").read_text().splitlines()]


def answered(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("prediction") is not None and not r.get("error"):
                done[r["item_id"]] = r
    return done


def run(models):
    cancel = threading.Event()
    jobs = []
    for name in PROBES:
        rows = load_rows(name)
        for model in models:
            path = P / name / f"{model}.jsonl"
            done = answered(path)
            jobs += [(name, model, path, r) for r in rows if r["item_id"] not in done]
    log(f"run: {len(jobs)} calls for {models}")
    by_client = {}
    for j in jobs:
        by_client.setdefault(rb.MODELS[j[1]], []).append(j)
    paused = set()
    write_lock = threading.Lock()

    def one(job):
        name, model, path, row = job
        if model in paused:
            return
        for attempt in range(3):
            out = rb.invoke(model, rb.model_command(model), row, cancel)
            if out.get("pause"):
                paused.add(model)
                log(f"PAUSED {model}: {out['pause']}")
                return
            if out["prediction"] is not None and not out["error"]:
                break
            log(f"retry {name} {model} {row['item_id']}: {out['error']}")
        with write_lock, path.open("a") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    def client_pool(client, items):
        with concurrent.futures.ThreadPoolExecutor(WORKERS[client]) as pool:
            list(pool.map(one, items))
        log(f"{client} finished {len(items)} calls")

    threads = [threading.Thread(target=client_pool, args=(c, items)) for c, items in by_client.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log("run finished; paused=" + ",".join(sorted(paused)))


def paired_mean(a, b, replicates=2000):
    """Mean of b - a over common units with the tool's unit bootstrap."""
    common = sorted(a.keys() & b.keys())
    diffs = [b[u] - a[u] for u in common]
    value = sum(diffs) / len(diffs)
    rng = random.Random(rb.BOOTSTRAP_SEED)
    draws = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(replicates))
    return {"diff": value, "lo": rb.percentile(draws, 0.025), "hi": rb.percentile(draws, 0.975), "units": len(common)}


def original_answers(conv, card, model):
    folder = C / conv
    _, prompts, grading, _ = rb.verified_conversion(folder)
    run_dir = folder / "runs" / model
    if not (run_dir / "run.json").is_file():
        return None
    meta, rows = rb.read_run(run_dir, prompts, grading)
    if meta.get("state") != "completed":
        return None
    out = {}
    for (view, unit), row in rows.items():
        if view == "record" and not row["tool_use"] and not row.get("excluded"):
            out[unit] = rb.parse_prediction(row, card["target"], card["metric"],
                                            grading["units"][unit].get("candidates", ()))
    return out


def score():
    results = {}
    for name, conv in PROBES.items():
        card0, _, units0 = base(conv)
        card = json.loads((P / name / "card.json").read_text())
        rows = {r["item_id"]: r for r in load_rows(name)}
        target, metric = card["target"], card["metric"]
        keep_bad = rb.includes_unparseable(target)
        keys = {u: rb.decode_target(r["key"], target, metric, stored=True) for u, r in rows.items()}
        units = {u: {**units0[u], "scale": rows[u].get("scale", units0[u].get("scale")), "group": None} for u in rows}
        results[name] = {}
        for model in MODELS:
            got = answered(P / name / f"{model}.jsonl")
            if len(got) < len(rows):
                results[name][model] = {"answered": len(got), "complete": False}
                continue
            flagged = sum(r["tool_use"] for r in got.values())
            parsed = {u: rb.parse_answer(r["prediction"], target, metric) for u, r in got.items() if not r["tool_use"]}
            accepted = {u: a for u, a in parsed.items() if keep_bad or a is not None}
            items = sorted(accepted)
            est = rb.builtin_estimate(card, units, keys, items, accepted)
            res = {"answered": len(got), "complete": True, "tool_flagged": flagged,
                   "unparseable": sum(a is None for a in parsed.values()), "value": est["value"],
                   "interval": est["interval"], "units": est["units"]}
            orig = original_answers(conv, card0, model)
            if orig is not None and name != "care-name":
                okeep = {u: a for u, a in orig.items() if keep_bad or a is not None}
                res["original_value"] = rb.builtin_estimate(card0, units0, rb.stored_keys(card0, units0),
                                                           sorted(okeep), okeep)["value"]
                common = sorted(okeep.keys() & accepted.keys())
                if name == "m1-rescaled":
                    keys0 = rb.stored_keys(card0, units0)
                    per0 = {u: rb.row_metric(metric, keys0[u], okeep[u], units0[u]["scale"]) for u in common}
                    per1 = {u: rb.row_metric(metric, keys[u], accepted[u], units[u]["scale"]) for u in common}
                    per0 = {u: v for u, v in per0.items() if v is not None}
                    per1 = {u: v for u, v in per1.items() if v is not None}
                    res["probe_minus_original"] = paired_mean(per0, per1)
                    with (P / "m1_units.csv").open("a" if (P / "m1_units.csv").exists() and model != MODELS[0] else "w") as fh:
                        if model == MODELS[0]:
                            fh.write("model,unit,mase_original,mase_rescaled,factor\n")
                        for u in sorted(per0.keys() & per1.keys()):
                            fh.write(f"{model},{u},{per0[u]},{per1[u]},{rows[u]['factor']}\n")
                else:
                    d = rb.builtin_estimate(card, units, keys, common, accepted, okeep)
                    res["probe_minus_original"] = {"diff": d["value"], "lo": (d["interval"] or [None, None])[0],
                                                   "hi": (d["interval"] or [None, None])[1], "units": d["units"]}
            results[name][model] = res
    (P / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    f = lambda v: "   -  " if v is None else f"{v:7.3f}"
    for name, by in results.items():
        print(f"\n== {name}")
        for model, r in by.items():
            if not r.get("complete"):
                print(f"  {model:16} answered {r['answered']}/40")
                continue
            d = r.get("probe_minus_original")
            print(f"  {model:16} probe {f(r['value'])} {r['interval']}  original {f(r.get('original_value'))}  "
                  + (f"probe-original {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] n={d['units']}" if d else "")
                  + f"  unparseable {r['unparseable']} flagged {r['tool_flagged']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "run", "score"])
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    P.mkdir(exist_ok=True)
    if a.command == "build":
        for name in PROBES:
            rows = build_probe(name)
            print(f"===== {name} ({len(rows)} prompts) key={rows[0]['key']}\n{rows[0]['prompt'][:1500]}\n")
    elif a.command == "run":
        run(a.models.split(","))
    else:
        score()


if __name__ == "__main__":
    main()
