#!/usr/bin/env python3
"""Tables for the Raw Data Bench manuscript, built from the stored experiment outputs.

Sources (all under the vault work folder; nothing here calls a model):
  exp1/export.json          card facts, written by rawbench export (run exp1/analyze.py first)
  exp1/results.json         per test and model: score, 95% interval, position, skill (analyze.py)
  exp1/pairs.json           paired differences on the same units, strict answer parsing (compare_pairs.py)
  exp1/pairs_lenient.json   the same with answer lines in Markdown emphasis accepted (LENIENT=1)
  exp1/probes/results.json  memory checks (memprobe.py score)
Writes CSV files to ../data and prints the numbers the text quotes.
"""
import os
import csv, json, statistics
from pathlib import Path

from paper_suite import COMPARATOR_UPDATES, EXPERIMENT as EXP, NOWCAST, PENDING, SPECIALISTS, TRUTH, TRUTH_FIELDS

OUT = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "data"
OUT.mkdir(exist_ok=True)
NEWEST = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
# Domain of each record type as in the grid of Fig. 1b, so that tables, Fig. 2a and the grid agree
_LANDSCAPE = (Path(os.environ.get("RAWSCI_CATALOGUE", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "catalogue")) / "evaluation-site/landscape.json")
_DOMAINS = ["Sequences", "Molecules and materials", "Cells and omics", "Signals and images", "Health records and society",
            "Earth, space and physical systems"]
GRID_DOMAIN = {r["id"]: _DOMAINS[r["domain"]] for r in json.loads(_LANDSCAPE.read_text())["coverage"]["rows"]}
# Two epidemiological benchmarks whose record type belongs to another row of the grid
DOMAIN_OF = {"w6-flusight": "Health records and society", "g4-german-covid-nowcast-revisions": "Health records and society"}
PROSPECTIVE = {"w4-neon-prospective", "w4-tu-continuation", "w7-protein-post-contacts"}  # reported on their own
MANIFEST = json.loads((EXP / "kept_v2_manifest.json").read_text()) if (EXP / "kept_v2_manifest.json").is_file() else None
MAIN_SET = set(MANIFEST["main_36"]) if MANIFEST else None
ALL = ["claude-opus-4-5", "claude-opus-5", "claude-opus-5-5", "gpt-5.6-sol", "gpt-6-sol", "gpt-6.2-sol", "gemini-4-neon"]


def write(name, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    cards = {c["id"]: c for c in json.loads((EXP / "export.json").read_text())["conversions"]
             if not c["id"].endswith("-k8") and c["id"] not in PROSPECTIVE and (MAIN_SET is None or c["id"] in MAIN_SET)}
    res = json.loads((EXP / "results.json").read_text())["tests"]
    pairs = json.loads((EXP / "pairs.json").read_text())["pairs"]
    lenient = json.loads((EXP / "pairs_lenient.json").read_text())["pairs"]
    probes = json.loads((EXP / "probes" / "results.json").read_text())
    strongest = json.loads((EXP / "specialists_strongest.json").read_text())["tests"]
    truth = {r["conversion"]: r for r in csv.DictReader(TRUTH.open())}
    protocols = {r["test"]: r for r in csv.DictReader((SPECIALISTS / "benchmark_protocol.csv").open())}
    for cid, c in cards.items():  # strongest published specialist on the same split and metric
        if cid in strongest:
            e = strongest[cid]
            c["bars"]["specialist"] = {"name": e["name"], "score": e["score"], "url": e["url"], "locator": e["locator"],
                                       "snippet": e["snippet"]}
        elif cid in PENDING:
            c["bars"]["specialist"] = None

    # Classify comparator type so domain-trained specialists are distinguished from fine-tuned LLMs and zero-shot VLMs.
    def comp_type(name):
        if not name:
            return "none"
        low = name.lower()
        if any(k in low for k in ("l-qwen", "llm-prop")):
            return "fine-tuned LLM"
        if "biomedclip" in low:
            return "zero-shot VLM"
        if "classical" in low or "gradient boosting" in low or "knn" in low or "arima" in low:
            return "classical"
        return "domain-trained"

    tests = []
    for cid, c in sorted(cards.items(), key=lambda kv: (kv[1]["domain"], kv[0])):
        s = c["bars"].get("specialist") or {}
        t = res.get(cid, {})
        # True same-unit specialist prediction column exists only when the card's original specialist matches the reported one.
        orig_card = json.loads((EXP / "conversions" / cid / "card.json").read_text())
        orig_sp = (orig_card.get("bars") or {}).get("specialist") or {}
        same_unit_spec = bool(orig_sp.get("predictions_column")) and (orig_sp.get("name") == s.get("name"))
        comparability = c.get("comparability")
        if cid in COMPARATOR_UPDATES and comparability == "same units" and not same_unit_spec:
            comparability = "same split, sampled"
        if cid in PENDING:
            protocol = protocols.get(cid, {}).get("protocol")
            if protocol == "same units":
                comparability = "same units"
            elif protocol == "same split" and not same_unit_spec:
                comparability = "same split, sampled"
        tests.append({"test": cid, "title": c["title"], "domain": DOMAIN_OF.get(cid) or GRID_DOMAIN.get(c["record_type"], c["domain"]),
                      "record_type": c["record_type"],
                      "operation": c["question"], "channel": "+".join(c.get("channels") or []),
                      "metric": "Mean seven-quantile WIS" if cid == NOWCAST else c["metric"].get("name") or c["metric"]["id"],
                      "direction": c["metric"]["direction"],
                      "test_units_total": c["split"].get("test_units_total"), "units_sampled": c["split"].get("sample"),
                      "floor": t.get("floor"), "specialist": s.get("score"), "specialist_name": s.get("name"),
                      "comparator_type": comp_type(s.get("name")), "same_unit_specialist": same_unit_spec,
                      "specialist_locator": s.get("locator"), "comparability": comparability,
                      "source": c["source"]["name"], "source_url": c["source"]["url"],
                      **{field: truth.get(cid, {}).get(field, "") for field in TRUTH_FIELDS}})
    write("tests.csv", tests)

    image_pairs = EXP / "neon_image_record_removal.json"
    image = json.loads(image_pairs.read_text()) if image_pairs.is_file() else None
    neon_metadata = []
    care_shot = []
    scores = []
    for cid, t in res.items():
        for kind in ("zero", "shots", "removed"):
            for model, m in t[kind].items():
                row = {"test": cid, "condition": {"zero": "record", "shots": "record with 8 examples",
                                                          "removed": "record removed"}[kind],
                               "model": model, "score": m["score"], "lo": m["lo"], "hi": m["hi"],
                               "exact_lo": m.get("exact_lo"), "exact_hi": m.get("exact_hi"),
                               "units": m["units"], "answered": m.get("answered"), "parsed": m.get("parsed"),
                               "unparseable": m["unparseable"], "rejected": m.get("rejected", 0), "position": m["position"], "skill": m["skill"],
                               "above_floor": m["above_floor"]}
                if image and kind == "removed" and model == image["model"] and cid in image["tests"]:
                    neon_metadata.append(row)
                elif image and kind == "shots" and model == image["model"] and cid == "care-enzyme-class":
                    care_shot.append(row)
                else:
                    scores.append(row)
    if image:
        order = {test: i for i, test in enumerate(image["tests"])}
        retained = [row for row in scores if row["condition"] != "record"]
        records = [row for row in scores if row["condition"] == "record"]
        scores = retained + care_shot + records + sorted(neon_metadata, key=lambda row: order[row["test"]])
    write("scores.csv", scores)

    for kind, data in (("pairs_strict.csv", pairs), ("pairs_lenient.csv", lenient)):
        rows = []
        for comparison, groups in data.items():
            for name, by in groups.items():
                for cid, r in by.items():
                    rows.append({"comparison": comparison, "pair": name, "test": cid, "diff_better_positive": r["diff"],
                                 "lo": r["lo"], "hi": r["hi"], "units": r["units"], "verdict": r["verdict"],
                                 "removed_from": r.get("removed_from", "")})
        if image:
            for cid, pair in image["pairs"][kind].items():
                rows.append({"comparison": "record", "pair": image["model"], "test": cid,
                             "diff_better_positive": pair["diff"], "lo": pair["lo"], "hi": pair["hi"],
                             "units": pair["units"], "verdict": pair["verdict"],
                             "removed_from": pair["removed_from"]})
        write(kind, rows)

    rows = []
    for probe, by in probes.items():
        for model, r in by.items():
            if not r.get("complete"):
                continue
            d = r.get("probe_minus_original") or {}
            rows.append({"probe": probe, "model": model, "score": r["value"], "lo": (r["interval"] or [None, None])[0],
                         "hi": (r["interval"] or [None, None])[1], "record_score": r.get("original_value"),
                         "probe_minus_record": d.get("diff"), "diff_lo": d.get("lo"), "diff_hi": d.get("hi"),
                         "unparseable": r["unparseable"]})
    write("memory_checks.csv", rows)

    pro = EXP / "prospective.json"  # prospective NEON test (exp1/prospective.py)
    if pro.exists():
        p = json.loads(pro.read_text())
        rows = [{"model": "baseline (persistence)", "crps": p["baseline"][0], "lo": p["baseline"][1], "hi": p["baseline"][2]}]
        for model, e in p["models"].items():
            row = {"model": model, "crps": e["score"][0], "lo": e["score"][1], "hi": e["score"][2], "skill": e["skill"]}
            for k in ("vs_baseline", "vs_removed"):
                if k in e:
                    row |= {f"{k}_diff": e[k]["diff"], f"{k}_lo": e[k]["lo"], f"{k}_hi": e[k]["hi"], f"{k}_verdict": e[k]["verdict"]}
            if "removed" in e:
                row["removed_crps"] = e["removed"][0]
            row["retrospective_skill"] = (e.get("retrospective") or {}).get("skill")
            c = e.get("clustered")  # skill intervals resampling sites
            if c:
                row |= {"skill_after": c["after"][0], "skill_after_lo": c["after"][1], "skill_after_hi": c["after"][2],
                        "skill_before": c["before"][0], "skill_before_lo": c["before"][1], "skill_before_hi": c["before"][2],
                        "skill_diff": c["difference"][0], "skill_diff_lo": c["difference"][1], "skill_diff_hi": c["difference"][2]}
            rows.append(row)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        for r in rows:
            for k in keys:
                r.setdefault(k, None)
        write("prospective.csv", rows)

    con = EXP / "continuation.json"  # question against continuation prompt on the Tu and Chen cuts (exp1/continuation.py)
    if con.exists():
        cj = json.loads(con.read_text())
        crow = [{"model": m, "question": e["question"][0], "question_lo": e["question"][1], "question_hi": e["question"][2],
                 "continuation": e["continuation"][0], "continuation_lo": e["continuation"][1],
                 "continuation_hi": e["continuation"][2], "diff": e["difference"]["diff"], "diff_lo": e["difference"]["lo"],
                 "diff_hi": e["difference"]["hi"], "verdict": e["difference"]["verdict"]} for m, e in cj["models"].items()]
        write("continuation.csv", crow)
        for r in crow:
            print(f"continuation {r['model']:16} question {r['question']:.3f}  continuation {r['continuation']:.3f}  "
                  f"diff {r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] {r['verdict']}")
        print("prospective", p["units"], "units; baseline", round(p["baseline"][0], 3))
        for r in rows[1:]:
            print(f"  {r['model']:16} CRPS {r['crps']:.3f}  skill {r['skill']:.2f} (retrospective {r['retrospective_skill']})"
                  f"  vs baseline {r['vs_baseline_verdict']}  vs removed {r.get('vs_removed_verdict')}")

    ctl = EXP / "controls.json"  # coordinates against residue identities on the structure test (exp1/controls.py)
    if ctl.exists():
        cd = json.loads(ctl.read_text())
        crows = [{"model": m, "identities": e["identities"][0], "identities_lo": e["identities"][1],
                  "identities_hi": e["identities"][2], "coordinates": e["coordinates"][0],
                  "coordinates_lo": e["coordinates"][1], "coordinates_hi": e["coordinates"][2],
                  "diff": e["difference"]["diff"], "diff_lo": e["difference"]["lo"], "diff_hi": e["difference"]["hi"],
                  "verdict": e["difference"]["verdict"]} for m, e in cd["models"].items()]
        if crows:
            write("controls.csv", crows)
            for r in crows:
                print(f"control {r['model']:16} identities {r['identities']:.3f}  coordinates {r['coordinates']:.3f}  "
                      f"diff {r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] {r['verdict']}")

    # numbers quoted in the text
    print("tests", len(tests), "by domain", {d: sum(t["domain"] == d for t in tests) for d in sorted({t["domain"] for t in tests})})
    print("with specialist", sum(t["specialist"] is not None for t in tests))
    for model in ALL:
        z = [t["zero"][model] for t in res.values() if model in t["zero"]]
        if not z:
            continue
        pos = [m["position"] for m in z if m["position"] is not None]
        print(f"{model:16} tests {len(z):2}  above floor {sum(m['above_floor'] is True for m in z)}/{sum(m['above_floor'] is not None for m in z)}"
              f"  reach specialist {sum(p >= 1 for p in pos)}/{len(pos)}  median position {statistics.median(pos) if pos else None:.3f}"
              f"  median skill {statistics.median([m['skill'] for m in z if m['skill'] is not None]):.3f}  unparseable {sum(m['unparseable'] for m in z)}")
    for comparison, groups in lenient.items():
        for name, by in groups.items():
            v = [r["verdict"] for r in by.values()]
            print(f"lenient {comparison:10} {name:36} n={len(v):2} better {v.count('better')} none {v.count('no difference')} worse {v.count('worse')}")
    for comparison, groups in pairs.items():
        for name, by in groups.items():
            v = [r["verdict"] for r in by.values()]
            print(f"strict  {comparison:10} {name:36} n={len(v):2} better {v.count('better')} none {v.count('no difference')} worse {v.count('worse')}")


if __name__ == "__main__":
    main()


def specialist_strength():
    """Per test: the specialist's own skill against the best newest model's position, and the comparison by interval."""
    import math
    tests = {r["test"]: r for r in csv.DictReader((OUT / "tests.csv").open())}
    rec = [r for r in csv.DictReader((OUT / "scores.csv").open()) if r["condition"] == "record" and r["model"] in NEWEST]
    f = lambda x: None if x in ("", None) else float(x)
    rows = []
    for cid, t in tests.items():
        sp, fl = f(t["specialist"]), f(t["floor"])
        if sp is None or fl is None:
            continue
        higher = t["direction"] == "higher"
        best = 1.0 if higher else 0.0
        spec_skill = (sp - fl) / (best - fl)
        cand = [r for r in rec if r["test"] == cid]
        if not cand:
            continue
        top = max(cand, key=lambda r: f(r["score"]) if higher else -f(r["score"]))
        v, lo, hi = f(top["score"]), f(top["lo"]), f(top["hi"])
        elo, ehi = f(top.get("exact_lo")), f(top.get("exact_hi"))
        # Use exact Clopper-Pearson interval for binary accuracy proportions to avoid degenerate [1, 1] bootstrap bounds.
        if elo is not None and ehi is not None:
            lo, hi = elo, ehi
        if abs(sp - fl) < 0.05 * max(abs(sp), abs(fl), 1e-12):
            verdict = "specialist at baseline"
        elif lo is None:
            verdict = "above" if (v > sp if higher else v < sp) else "below"
            verdict += " (no interval)"
        elif (lo > sp) if higher else (hi < sp):
            verdict = "above"
        elif (hi < sp) if higher else (lo > sp):
            verdict = "below"
        else:
            verdict = "indistinguishable"
        rows.append({"test": cid, "comparator_type": t.get("comparator_type"), "same_unit_specialist": t.get("same_unit_specialist"),
                     "specialist_skill": spec_skill, "best_newest_model": top["model"], "best_score": v,
                     "lo": lo, "hi": hi, "best_position": f(top["position"]), "versus_specialist": verdict})
    write("best_vs_specialist.csv", rows)
    pts = [(r["specialist_skill"], r["best_position"]) for r in rows if r["best_position"] is not None]

    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = ranks([p[0] for p in pts]), ranks([p[1] for p in pts])
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    rho = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    print("\nbest newest model against specialist:", {v: sum(r["versus_specialist"] == v for r in rows) for v in sorted({r["versus_specialist"] for r in rows})})
    for r in sorted(rows, key=lambda r: r["specialist_skill"]):
        print(f"  {r['test'][:32]:32} specialist skill {r['specialist_skill']:.3f}  best {r['best_newest_model']:16} position {r['best_position']}  {r['versus_specialist']}")
    print(f"Spearman rho, specialist skill vs best position: {rho:.3f} (n={len(pts)})")


specialist_strength()


def table1():
    """Table 1 of the manuscript: the 21 tests, written as Markdown to ../data/table1.md."""
    tests = list(csv.DictReader((OUT / "tests.csv").open()))
    metric_name = {"crps_quantile": "Quantile CRPS", "mase": "MASE", "mae": "Mean absolute error", "auroc": "AUROC",
                   "accuracy": "Accuracy", "f1": "F1", "balanced_accuracy": "Balanced accuracy",
                   "list_spearman": "Mean within-domain Spearman's ρ", "pair_f1": "Base-pair F1",
                   "position_accuracy": "Position accuracy", "top_k_accuracy": "Top-k accuracy"}
    best = {r["test"]: r for r in csv.DictReader((OUT / "best_vs_specialist.csv").open())}
    rec = [r for r in csv.DictReader((OUT / "scores.csv").open()) if r["condition"] == "record" and r["model"] in NEWEST]
    label = {"claude-opus-5-5": "Claude Opus 5.5", "gpt-6.2-sol": "GPT-6.2 Sol", "gemini-4-neon": "Gemini 4 Neon"}
    fmt = lambda v: "" if v in ("", None) else (f"{float(v):.3g}" if abs(float(v)) < 100 else f"{float(v):,.0f}")
    # Reference numbers of each test's source and, where it is reported elsewhere, of its specialist
    source_ref = {"care-enzyme-class": 1, "g3-w2-hint-phase-i": 2, "monash-m1-yearly": 3, "w3-micro-bench": 4, "ecg200": 5,
                  "llm4mat-mp-fepa": 6, "longebench-nhanes-mortality": 7, "w3-longevity-dnam": 7, "chemllmbench-iupac": 8,
                  "genomic-benchmarks-mouse-enhancers": 9, "matbench-bulk-modulus": 10, "matbench-discovery-stability": 11,
                  "g4-german-covid-nowcast": 12, "w3-archiveii": 13, "w3-bh-hte-ood": 14, "w3-massspecgym": 15,
                  "w3-geo-bench-bigearthnet": 16, "w3-pathmnist": 17, "w3-neon-aquatics": 18, "w3-stargazer-easy": 19,
                  "w4-tu-next-residue": 29}
    specialist_ref = {"g3-w2-hint-phase-i": 20, "care-enzyme-class": 21, "monash-m1-yearly": 22,
                      "genomic-benchmarks-mouse-enhancers": 23, "matbench-discovery-stability": 24,
                      "w3-geo-bench-bigearthnet": 25}
    keys = json.loads((OUT.parent / "manuscript" / "reference_keys.json").read_text())  # final reference numbers
    num = lambda old: keys[f"r{old}"]
    source_ref = {t: num(n) for t, n in source_ref.items()}
    specialist_ref = {t: (f"{num(n)}, {keys['olmoearth']}" if n == 25 else num(n)) for t, n in specialist_ref.items()}
    source_ref |= {"w5-neuro-bci2b": keys["bci2b"], "w5-protein-proteinshake": keys["proteinshake"],
                   "w5-protein-stability": keys["tsuboyama"]}
    specialist_ref |= {"w5-neuro-bci2b": keys["hmtnet"], "w5-protein-proteinshake": keys["pst"],
                       "w5-protein-stability": keys["esmtherm"]}
    lines = ["| Test | Domain | Record | Operation | Metric | Baseline | Specialist | Best language model |",
             "|---|---|---|---|---|---|---|---|"]
    for t in tests:
        cand = [r for r in rec if r["test"] == t["test"]]
        higher = t["direction"] == "higher"
        top = max(cand, key=lambda r: float(r["score"]) if higher else -float(r["score"])) if cand else None
        spec = (f"{t['specialist_name']}" + (f" [{specialist_ref[t['test']]}]" if t["test"] in specialist_ref else "")
                + f" {fmt(t['specialist'])}") if t["specialist"] else "none published"
        sref = f" [{source_ref[t['test']]}]" if t["test"] in source_ref else ""
        lines.append(f"| {t['title']}{sref} | {t['domain']} | {t['record_type'].replace('_', ' ')} | {t['operation']} | "
                     f"{metric_name.get(t['metric'], t['metric'])}{'' if higher else ' (lower is better)'} | {fmt(t['floor'])} | {spec} | "
                     f"{label[top['model']] + ' ' + fmt(top['score']) if top else ''} |")
    (OUT / "table1.md").write_text("\n".join(lines) + "\n")

    pc = EXP / "post_contacts.json"
    if pc.is_file():
        pcd = json.loads(pc.read_text())
        pc_rows = []
        b = pcd["sequence_blind_24_48"]
        pc_rows.append({"model": "sequence_blind_24_48", "real_f1": b["f1"][0], "real_f1_lo": b["f1"][1], "real_f1_hi": b["f1"][2],
                        "real_precision": b["pooled_precision"], "real_recall": b["pooled_recall"],
                        "prec_L5": b["precision_at_L_over_5"][0], "prec_L": b["precision_at_L"][0],
                        "tp_total": b["tp_total"], "pred_total": b["pred_total"],
                        "shuffled_f1": None, "shuffled_precision": None,
                        "real_minus_shuffled": None, "real_minus_shuffled_lo": None, "real_minus_shuffled_hi": None, "verdict": None,
                        "novel_le80_f1": None, "matched_gt80_f1": None})
        for mname, me in pcd["models"].items():
            r = me["real"]
            sh = me.get("shuffled") or {}
            ds = me.get("real_minus_shuffled") or {}
            bh = me.get("by_homolog") or {}
            pc_rows.append({
                "model": mname, "real_f1": r["f1"][0], "real_f1_lo": r["f1"][1], "real_f1_hi": r["f1"][2],
                "real_precision": r["pooled_precision"], "real_recall": r["pooled_recall"],
                "prec_L5": r["precision_at_L_over_5"][0], "prec_L": r["precision_at_L"][0],
                "tp_total": r["tp_total"], "pred_total": r["pred_total"],
                "shuffled_f1": sh["f1"][0] if sh else None, "shuffled_precision": sh.get("pooled_precision"),
                "real_minus_shuffled": ds.get("diff"), "real_minus_shuffled_lo": ds.get("lo"), "real_minus_shuffled_hi": ds.get("hi"),
                "verdict": ds.get("verdict"),
                "novel_le80_f1": bh["novel_le80_f1"][0] if bh else None,
                "matched_gt80_f1": bh["matched_gt80_f1"][0] if bh else None,
            })
        write("post_contacts.csv", pc_rows)


table1()
