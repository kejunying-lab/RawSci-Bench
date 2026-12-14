#!/usr/bin/env python3
"""Generate transparent supplementary tables for the 36+2 benchmark set.

Writes to manuscript/data/:
  1. strong_baselines.csv       - M1 naive persistence & drift on sampled 40 series; NEON 7-day & linear-drift baselines
  2. client_budgets.csv         - Per-model token and latency budgets across the 36 main tests (harmonized total input)
  3. dropped_23_sensitivity.csv - Scores on the 23 redundant/excluded tasks (sensitivity transparency)
  4. common_summary.csv         - Per-model summary across 36 main, 33 common text, domain-only specialists, and 59 pooled
  5. paired_specialist.csv      - Same-unit paired specialist comparisons where the reported specialist has stored predictions
  6. channel_controls.csv       - Targeted channel-ablation controls (ProteinShake, Micro-Bench, DNAm, hPancreas)
Calls no model.
"""
import csv, importlib.util, json, os, statistics
from pathlib import Path

EXP = (Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1")))
OUT = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "data"
OUT.mkdir(exist_ok=True)
MANIFEST = json.loads((EXP / "kept_v2_manifest.json").read_text())
MAIN_36 = MANIFEST.get("main_51") or MANIFEST["main_36"]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
from paper_suite import ASTRA, PRIOR_FRONTIER, untested_reason
NEWEST = ["claude-opus-5-5", "claude-fable-5-2", "gpt-6.2-sol", "gpt-6.2-astra", "gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash"] + [ASTRA]

IMAGES = {
    "w3-geo-bench-bigearthnet", "w8-geobench-eurosat-rgb", "w8-galaxy10-decals",
    "w3-pathmnist", "w8-isic2018-task3", "w9-medmnist-blood", "w9-medmnist-pneumonia", "w9-medmnist-organa",
    "w10-brain-tumor-mri",
}

os.environ["RAWBENCH_WORK"] = str(EXP.parent)
spec = importlib.util.spec_from_file_location("rb", Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_pairs as cp  # noqa: E402


def write_csv(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def strong_baselines():
    rows = []
    # 1. M1 yearly: naive persistence (last observed value) & linear drift on the exact 40 sampled series
    m1_dir = EXP / "conversions" / "monash-m1-yearly"
    grading = json.loads((m1_dir / "grading.json").read_text())
    recs = {r["id"]: r for r in csv.DictReader((m1_dir / "records.csv").open())}
    naive_mase, drift_mase, mean_mase = [], [], []
    for u, entry in sorted(grading["units"].items()):
        r = recs[entry["source_id"]]
        hist = [float(x) for x in r["history"].split(",")]
        fut = json.loads(r["future"])
        scale = float(r["scale"])
        h = len(fut)
        p_naive = [hist[-1]] * h
        slope = (hist[-1] - hist[0]) / max(len(hist) - 1, 1)
        p_drift = [hist[-1] + (k + 1) * slope for k in range(h)]
        mu = statistics.fmean(hist)
        p_mean = [mu] * h
        naive_mase.append(statistics.fmean(abs(a - b) for a, b in zip(fut, p_naive)) / scale)
        drift_mase.append(statistics.fmean(abs(a - b) for a, b in zip(fut, p_drift)) / scale)
        mean_mase.append(statistics.fmean(abs(a - b) for a, b in zip(fut, p_mean)) / scale)
    for label, vals in [("training_mean_sample40", mean_mase), ("naive_persistence_last_value", naive_mase), ("linear_drift", drift_mase)]:
        rows.append({"test": "monash-m1-yearly", "metric": "mase", "baseline": label, "score": round(statistics.fmean(vals), 4), "units": len(vals)})

    # 2. NEON prospective: 7-day recent-observation ensemble & 30-day linear drift with residual spread
    neon_dir = EXP / "conversions" / "w4-neon-prospective"
    card = json.loads((neon_dir / "card.json").read_text())
    n_grading = json.loads((neon_dir / "grading.json").read_text())
    n_units = n_grading["units"]
    n_keys = rb.stored_keys(card, n_units)
    n_recs = {r["id"]: r for r in csv.DictReader((neon_dir / "records.csv").open())}

    ens7_ans, drift_ans = {}, {}
    for u, entry in sorted(n_units.items()):
        r = n_recs[entry["source_id"]]
        obs = []
        for line in r["history"].splitlines():
            parts = line.strip().split(",")
            if len(parts) == 2:
                try:
                    obs.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    pass
        vals = [v for _, v in obs]
        last7 = vals[-7:] if len(vals) >= 7 else vals
        ens7_ans[u] = [list(last7) for _ in range(30)]
        xs = [d for d, _ in obs]
        mx, my = statistics.fmean(xs), statistics.fmean(vals)
        denom = sum((x - mx) ** 2 for x in xs) or 1.0
        slope = sum((x - mx) * (y - my) for x, y in obs) / denom
        intercept = my - slope * mx
        resids = sorted(y - (intercept + slope * x) for x, y in obs)
        qs = [resids[min(len(resids) - 1, int(q * len(resids)))] for q in (0.1, 0.3, 0.5, 0.7, 0.9)]
        drift_ans[u] = [[intercept + slope * d + q for q in qs] for d in range(30)]

    for label, ans in [("recent_7d_ensemble", ens7_ans), ("linear_drift_5member_spread", drift_ans)]:
        val, _ = rb.native_result(neon_dir, card["metric"], n_units, n_keys, list(n_units), ans)
        rows.append({"test": "w4-neon-prospective", "metric": "crps", "baseline": label, "score": round(val, 4), "units": len(n_units)})

    write_csv("strong_baselines.csv", rows)
    print("=== strong_baselines.csv ===")
    for r in rows:
        print(" ", r)


def client_budgets():
    rows = []
    for model in NEWEST:
        out_toks, reas_toks, total_in_toks, cached_toks, secs, vis_chars = [], [], [], [], [], []
        n_calls = 0
        for cid in MAIN_36:
            if untested_reason(cid, model):
                continue
            pf = EXP / "conversions" / cid / "runs" / model / "predictions.jsonl"
            if not pf.is_file():
                continue
            for r in rb.read_predictions(pf.parent):
                if r.get("view") != "record":
                    continue
                n_calls += 1
                u = r.get("usage") or {}
                secs.append(r.get("seconds", 0.0))
                vis_chars.append(len(r.get("prediction") or ""))
                # Harmonize total input tokens across clients:
                # Claude reports non-cached input_tokens separately from cache_creation_input_tokens and cache_read_input_tokens.
                if "cache_read_input_tokens" in u or "cache_creation_input_tokens" in u:
                    it = (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
                    ct = u.get("cache_read_input_tokens") or 0
                else:
                    it = u.get("input_tokens") or u.get("prompt_tokens") or u.get("prompt_token_count")
                    ct = u.get("cached_input_tokens") or u.get("cached_content_token_count")
                ot = u.get("output_tokens") or u.get("completion_tokens") or u.get("candidates_token_count")
                rt = u.get("reasoning_output_tokens") or u.get("thoughts_token_count") or u.get("reasoning_tokens")
                if isinstance(ot, (int, float)): out_toks.append(ot)
                if isinstance(rt, (int, float)): reas_toks.append(rt)
                if isinstance(it, (int, float)): total_in_toks.append(it)
                if isinstance(ct, (int, float)): cached_toks.append(ct)
        def med(xs): return round(statistics.median(xs), 1) if xs else None
        def mx(xs): return round(max(xs), 1) if xs else None
        rows.append({
            "model": model, "record_calls": n_calls,
            "median_seconds": med(secs), "max_seconds": mx(secs),
            "median_visible_chars": med(vis_chars),
            "median_total_input_tokens": med(total_in_toks), "median_cached_tokens": med(cached_toks),
            "median_output_tokens": med(out_toks), "median_reasoning_tokens": med(reas_toks),
            "max_reasoning_tokens": mx(reas_toks),
        })
    write_csv("client_budgets.csv", rows)
    print("\n=== client_budgets.csv ===")
    for r in rows:
        print(" ", r)


def dropped_sensitivity():
    path = EXP / "results_dropped_23.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text())["tests"]
    rows = []
    for cid, t in sorted(data.items()):
        row = {"test": cid, "title": t["title"], "record_type": t["record_type"], "operation": t["operation"],
               "metric": t["metric"], "direction": t["direction"], "floor": t["floor"], "specialist": t["specialist"]}
        for m in NEWEST:
            z = t["zero"].get(m)
            row[f"{m}_score"] = round(z["score"], 4) if z else None
            row[f"{m}_position"] = round(z["position"], 3) if (z and z["position"] is not None) else None
            row[f"{m}_above_floor"] = z["above_floor"] if z else None
        rows.append(row)
    write_csv("dropped_23_sensitivity.csv", rows)
    print(f"\n=== dropped_23_sensitivity.csv: {len(rows)} rows ===")


def common_summary():
    main_res = json.loads((EXP / "results.json").read_text())["tests"]
    drop_res = json.loads((EXP / "results_dropped_23.json").read_text())["tests"] if (EXP / "results_dropped_23.json").is_file() else {}
    pooled_res = {**main_res, **drop_res}
    tests_meta = {r["test"]: r for r in csv.DictReader((OUT / "tests.csv").open())} if (OUT / "tests.csv").is_file() else {}

    def summarize(label, subset_dict):
        out = []
        for m in NEWEST:
            rows_m = [(cid, t["zero"][m]) for cid, t in subset_dict.items() if m in t["zero"]]
            if not rows_m:
                continue
            skills = [r["skill"] for _, r in rows_m if r["skill"] is not None]
            poss = [r["position"] for _, r in rows_m if r["position"] is not None]
            above_fl = sum(r["above_floor"] is True for _, r in rows_m)
            fl_def = sum(r["above_floor"] is not None for _, r in rows_m)
            out.append({
                "cohort": label, "model": m, "tests": len(rows_m),
                "above_floor": above_fl, "floor_defined": fl_def,
                "median_skill": round(statistics.median(skills), 3) if skills else None,
                "median_position": round(statistics.median(poss), 3) if poss else None,
                "position_defined": len(poss),
                "reach_specialist_point": sum(p >= 1.0 for p in poss),
            })
        return out

    common33 = {cid: t for cid, t in main_res.items() if cid not in IMAGES}
    domain_only = {cid: t for cid, t in main_res.items() if tests_meta.get(cid, {}).get("comparator_type") == "domain-trained"}
    rows = []
    rows += summarize("main_suite", main_res)
    rows += summarize("text_benchmarks", common33)
    shared = {cid: t for cid, t in main_res.items() if set(NEWEST) <= t["zero"].keys()}
    rows += summarize("all_eight_models", shared)
    rows += summarize("domain_trained_specialists", domain_only)
    rows += summarize("all_converted_benchmarks", pooled_res)
    write_csv("common_summary.csv", rows)
    print("\n=== common_summary.csv ===")
    for r in rows:
        print(f"  {r['cohort']:26s} | {r['model']:16s} | n={r['tests']:2d} | above_fl={r['above_floor']:2d}/{r['floor_defined']:2d} | med_skill={r['median_skill']} | med_pos={r['median_position']} ({r['position_defined']})")


def paired_specialist():
    strongest = json.loads((EXP / "specialists_strongest.json").read_text())["tests"]
    rows = []
    for cid in MAIN_36:
        folder = EXP / "conversions" / cid
        card = json.loads((folder / "card.json").read_text())
        orig_sp = (card.get("bars") or {}).get("specialist") or {}
        pred_col = orig_sp.get("predictions_column")
        if not pred_col:
            continue
        rep_name = strongest[cid]["name"] if cid in strongest else orig_sp.get("name")
        if orig_sp.get("name") != rep_name:
            # Skip upgraded comparators whose stored prediction column belongs to a different earlier model (e.g. HINT/CLEAN).
            continue
        conv = cp.load(folder)
        units = conv["units"]
        recs = {r["id"]: r for r in csv.DictReader((folder / "records.csv").open(encoding="utf-8-sig"))}
        spec_ans = {u: rb.decode_prediction_cell(recs[entry["source_id"]][pred_col], card, entry)
                    for u, entry in units.items()}
        keys = rb.stored_keys(card, units)
        spec_sample = rb.measured_bar(folder, card, units, keys, spec_ans)
        for m in NEWEST:
            if untested_reason(cid, m):
                continue
            ans = cp.answers(conv, folder / "runs" / m, "record")
            if ans is None:
                continue
            d = cp.difference(conv, spec_ans, ans)
            if not d:
                continue
            # Also get model point score
            sc = json.loads((folder / "scores.json").read_text()).get("models", {}).get(m, {}).get("views", {}).get("record", {})
            rows.append({
                "test": cid, "specialist": rep_name, "published_full_split": orig_sp.get("score"),
                "specialist_on_sample": round(spec_sample, 4), "model": m,
                "model_on_sample": round(sc.get("value"), 4) if sc.get("value") is not None else None,
                "model_minus_spec_better_pos": round(d["diff"], 4),
                "lo": round(d["lo"], 4) if d["lo"] is not None else None,
                "hi": round(d["hi"], 4) if d["hi"] is not None else None,
                "units": d["units"], "verdict": d["verdict"],
            })
    write_csv("paired_specialist.csv", rows)
    print(f"\n=== paired_specialist.csv: {len(rows)} model-test rows across {len({r['test'] for r in rows})} matched tests ===")
    for cid in sorted({r["test"] for r in rows}):
        sub = [r for r in rows if r["test"] == cid]
        s = ", ".join(f"{r['model'][:3]}:{r['model_on_sample']}({r['verdict']})" for r in sub)
        print(f"  {cid:30s} | spec_sample={sub[0]['specialist_on_sample']} (pub {sub[0]['published_full_split']}) | {s}")


def channel_controls():
    pairs_spec = [
        ("proteinshake_coords_vs_seq", "w5-protein-proteinshake", "w5-protein-proteinshake-seq", "Coordinates + identities vs residue identities only"),
        ("microbench_image_vs_choices", "w3-micro-bench", "w3-micro-bench-choices", "Image + choices vs text choices only"),
        ("dnam_full_vs_donor", "w3-longevity-dnam", "w3-longevity-dnam-donor", "Full methylation + annotations vs donor header only"),
        ("hpancreas_full_vs_nomarker", "w6-scgpt-hpancreas", "w6-scgpt-hpancreas-nomarker", "Top-100 genes vs 4 canonical hormones (GCG/INS/PPY/SST) masked"),
        ("uspto_mit_canonical_vs_rand", "w8-uspto-mit", "w8-uspto-mit-rand", "Canonical patent SMILES vs randomized atom-order + shuffled-component SMILES"),
    ]
    rows = []
    for name, full_cid, ctl_cid, desc in pairs_spec:
        full_dir = EXP / "conversions" / full_cid
        ctl_dir = EXP / "controls" / "conversions" / ctl_cid
        if not (ctl_dir / "card.json").is_file():
            continue
        full_conv = cp.load(full_dir)
        ctl_conv = cp.load(ctl_dir)
        ctl_by_sid = {str(v["source_id"]): u for u, v in ctl_conv["units"].items()}
        for m in PRIOR_FRONTIER:
            a_raw = cp.answers(ctl_conv, ctl_dir / "runs" / m, "record")
            b = cp.answers(full_conv, full_dir / "runs" / m, "record")
            if a_raw is None or b is None:
                continue
            # Align control answers onto full_conv unit IDs via source_id
            a = {u: a_raw[ctl_by_sid[str(full_conv["units"][u]["source_id"])]] for u in full_conv["units"]}
            d = cp.difference(full_conv, a, b)
            keys = rb.stored_keys(full_conv["card"], full_conv["units"])
            ctl_score = rb.measured_bar(full_dir, full_conv["card"], full_conv["units"], keys, a)
            full_score = rb.measured_bar(full_dir, full_conv["card"], full_conv["units"], keys, b)
            rows.append({
                "control": name, "test": full_cid, "description": desc, "model": m,
                "metric": full_conv["card"]["metric"].get("name") or full_conv["card"]["metric"]["id"],
                "direction": full_conv["card"]["metric"]["direction"],
                "control_score": round(ctl_score, 4), "full_score": round(full_score, 4),
                "full_minus_control_better_pos": round(d["diff"], 4) if d else None,
                "lo": round(d["lo"], 4) if (d and d["lo"] is not None) else None,
                "hi": round(d["hi"], 4) if (d and d["hi"] is not None) else None,
                "verdict": d["verdict"] if d else None,
            })
    write_csv("channel_controls.csv", rows)
    print(f"\n=== channel_controls.csv: {len(rows)} rows ===")
    for r in rows:
        print(f"  {r['control']:30s} | {r['model']:16s} | ctl={r['control_score']:.3f} -> full={r['full_score']:.3f} | diff(better+)={r['full_minus_control_better_pos']:+.3f} [{r['lo']}, {r['hi']}] ({r['verdict']})")


def specialist_spectrum():
    spec_path = EXP / "specialists_spectrum.json"
    if not spec_path.is_file():
        return
    spec = json.loads(spec_path.read_text())["tests"]
    tests = {r["test"]: r for r in csv.DictReader((OUT / "tests.csv").open())}
    sc = {(r["test"], r["model"]): r for r in csv.DictReader((OUT / "scores.csv").open()) if r["condition"] == "record"}

    def beats(val, target, higher):
        return val >= target if higher else val <= target

    def matches_ci(r, target, higher):
        lo = float(r["lo"]) if r.get("lo") else None
        hi = float(r["hi"]) if r.get("hi") else None
        if lo is None or hi is None:
            return False
        return hi >= target if higher else lo <= target

    def classify_tier(r, ti, sp):
        higher = ti["direction"] == "higher"
        val = float(r["score"])
        sota = float(ti["specialist"])
        if beats(val, sota, higher):
            return "beats_sota"
        if matches_ci(r, sota, higher):
            return "matches_sota"
        if sp.get("median") and beats(val, sp["median"]["score"], higher):
            return "beats_median"
        if sp.get("entry") and beats(val, sp["entry"]["score"], higher):
            return "beats_entry"
        return "below_entry"

    task_rows = []
    for cid, sp in spec.items():
        if cid not in tests:
            continue
        ti = tests[cid]
        higher = ti["direction"] == "higher"
        cands = [(m, sc[(cid, m)]) for m in NEWEST if (cid, m) in sc]
        if not cands:
            continue
        best_m, best_r = max(cands, key=lambda kv: float(kv[1]["score"])) if higher else min(cands, key=lambda kv: float(kv[1]["score"]))
        ent = sp.get("entry") or {}
        med = sp.get("median") or {}
        task_rows.append({
            "test": cid,
            "n_published": sp.get("n_published"),
            "entry_name": ent.get("name", ""),
            "entry_score": ent.get("score", ""),
            "median_name": med.get("name", ""),
            "median_score": med.get("score", ""),
            "sota_name": ti["specialist_name"],
            "sota_score": ti["specialist"],
            "best_model": best_m,
            "best_score": round(float(best_r["score"]), 4),
            "best_tier": classify_tier(best_r, ti, sp),
            "source": sp.get("source", ""),
        })
    write_csv("specialist_spectrum.csv", task_rows)

    summary_rows = []
    for label, pool in [("best_of_7", NEWEST)] + [(m, [m]) for m in NEWEST]:
        n_ent = beat_ent = ci_ent = 0
        n_med = beat_med = ci_med = 0
        n_sota = beat_sota = ci_sota = 0
        pos_ent, pos_med, pos_sota = [], [], []
        tiers = {"beats_sota": 0, "matches_sota": 0, "beats_median": 0, "beats_entry": 0, "below_entry": 0}
        for cid, sp in spec.items():
            if cid not in tests:
                continue
            ti = tests[cid]
            higher = ti["direction"] == "higher"
            cands = [sc[(cid, m)] for m in pool if (cid, m) in sc]
            if not cands:
                continue
            r = max(cands, key=lambda x: float(x["score"])) if higher else min(cands, key=lambda x: float(x["score"]))
            val, fl, sota = float(r["score"]), float(ti["floor"]), float(ti["specialist"])
            tiers[classify_tier(r, ti, sp)] += 1
            n_sota += 1
            if beats(val, sota, higher): beat_sota += 1
            if matches_ci(r, sota, higher): ci_sota += 1
            if abs(sota - fl) > 1e-9: pos_sota.append((val - fl) / (sota - fl))
            if sp.get("entry"):
                e = sp["entry"]["score"]
                n_ent += 1
                if beats(val, e, higher): beat_ent += 1
                if matches_ci(r, e, higher): ci_ent += 1
                if abs(e - fl) > 1e-9: pos_ent.append((val - fl) / (e - fl))
            if sp.get("median"):
                md = sp["median"]["score"]
                n_med += 1
                if beats(val, md, higher): beat_med += 1
                if matches_ci(r, md, higher): ci_med += 1
                if abs(md - fl) > 1e-9: pos_med.append((val - fl) / (md - fl))
        summary_rows.append({
            "model": label, "n_tasks": n_sota,
            "beat_entry": beat_ent, "ci_entry": ci_ent, "n_entry": n_ent,
            "med_pos_entry": round(statistics.median(pos_ent), 3) if pos_ent else None,
            "beat_median": beat_med, "ci_median": ci_med, "n_median": n_med,
            "med_pos_median": round(statistics.median(pos_med), 3) if pos_med else None,
            "beat_sota": beat_sota, "ci_sota": ci_sota, "n_sota": n_sota,
            "med_pos_sota": round(statistics.median(pos_sota), 3) if pos_sota else None,
            **tiers,
        })
    write_csv("specialist_spectrum_summary.csv", summary_rows)
    print(f"\n=== specialist_spectrum.csv ({len(task_rows)} tasks) & summary ({len(summary_rows)} rows) ===")


if __name__ == "__main__":
    if not os.environ.get('RAWSCI_FRONTIER_ONLY'):
        strong_baselines()
    client_budgets()
    dropped_sensitivity()
    common_summary()
    paired_specialist()
    if not os.environ.get('RAWSCI_FRONTIER_ONLY'):
        channel_controls()
    specialist_spectrum()
