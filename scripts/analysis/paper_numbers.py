#!/usr/bin/env python3
"""Every number the Nature manuscript cites, computed from the tables and the verified specialist lists.

Inputs
- data/*.csv (analysis/build_tables.py, from the stored experiment outputs)
- workers/nature-2026-11-27/specialist-lists/output/published_specialists.csv and benchmark_protocol.csv
  (every published specialist score per benchmark, verified against its source)
- site/build_site.py constants DENSE_TASKS and TASK_REGIME (record class and knowledge class)

Outputs
- data/paper_numbers.json   machine-readable
- data/paper_numbers.md     the same numbers as short statements, grouped as the Results are
- data/standing.csv         one row per model and benchmark: score, published specialists outranked

No model is called and nothing is simulated. Run: python3 analysis/paper_numbers.py [--published FILE] [--out DIR]
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from paper_suite import ARTIFACTS, EXPERIMENT, FROZEN, configure_common, retired_flash_benchmarks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "figures" / "code"))
import rawsci_common as rc  # noqa: E402
configure_common(rc)


def frac(a, b):
    return f"{int(a)} of {int(b)}"


def standing_summary(st: pd.DataFrame) -> dict:
    """Counts over the benchmarks with a published list for one model (or the best of several)."""
    st = st[st["n_published"] > 0]
    return {
        "benchmarks_with_list": int(len(st)),
        "outranks_all": int((st["share"] == 1).sum()),
        "outranks_half_or_more": int((st["share"] >= 0.5).sum()),
        "outranks_at_least_one": int((st["share"] > 0).sum()),
        "outranks_none": int((st["share"] == 0).sum()),
        "median_share": round(float(st["share"].median()), 3) if len(st) else None,
        "specialists_outranked": int(st["n_outranked"].sum()),
        "specialists_published": int(st["n_published"].sum()),
    }


def best_rows(st: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark, the model row with the best score (ties to the order of rc.FRONTIER)."""
    t = rc.table("tests.csv").set_index("test")
    order = {m: i for i, m in enumerate(rc.FRONTIER)}
    st = st.copy()
    st["_good"] = [r["score"] if t.loc[r["test"], "direction"] == "higher" else -r["score"] for _, r in st.iterrows()]
    st["_rank"] = st["model"].map(order).fillna(99)
    st = st.sort_values(["test", "_good", "_rank"], ascending=[True, False, True])
    # GroupBy.first skips nulls column by column, potentially borrowing another model's CI.
    return st.drop_duplicates("test", ignore_index=True).drop(columns=["_good", "_rank"])


def interval_counts(rows):
    complete = rows.loc[rows["n_published"] > 0].dropna(subset=["share_lo", "share_hi"])
    return len(complete), [int((complete[key] >= .5).sum()) for key in ("share_lo", "share_hi")]


def check_suite():
    """Check the current suite and score definitions against their regenerated inputs."""
    t = rc.tests().set_index("test")
    manifest = json.loads((EXPERIMENT / "kept_v2_manifest.json").read_text())
    assert set(t.index) == set(manifest["main_36"]) and t.index.is_unique
    scores = rc.scores("record")
    assert set(scores["test"]) <= set(t.index)
    for _, score in scores.iterrows():
        for field, calculate in (("skill", rc.skill), ("position", rc.position)):
            if pd.notna(score[field]):
                calculated = calculate(t.loc[score["test"]], score["score"])
                assert abs(calculated - score[field]) <= 2e-3, (score["test"], score["model"], field)
    paired = rc.table("paired_specialist.csv")
    assert set(paired["test"]) <= set(t.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--published", default=None)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--out", default=str(rc.DATA))
    a = ap.parse_args()
    if a.published:
        rc.PUBLISHED = Path(a.published)
    if a.protocol:
        rc.PROTOCOL = Path(a.protocol)
    out = Path(a.out)
    check_suite()
    N: dict = {}
    L: list[str] = []

    def say(section, text):
        L.append((section, text))

    # ---- suite -----------------------------------------------------------------------------------
    t = rc.tests()
    N["suite"] = {
        "benchmarks": int(len(t)),
        "by_domain": {str(k): int(v) for k, v in t.groupby("domain", observed=True).size().items()},
        "record_types": int(t["record_type"].nunique()),
        "by_channel_class": {k: int(v) for k, v in t["channel_class"].value_counts().items()},
        "by_regime": {k: int(v) for k, v in t["regime"].value_counts().items()},
        "by_regime_and_class": {f"{r}/{c}": int(v) for (r, c), v in t.groupby(["regime", "channel_class"]).size().items()},
        "by_operation": {k: int(v) for k, v in t["operation"].value_counts().items()},
        "image_benchmarks": int((t["channel"] == "image").sum()),
        "text_benchmarks": int((t["channel"] == "text").sum()),
        "units_sampled": {str(k): int(v) for k, v in t["units_sampled"].value_counts().items()},
        "units_total_sampled": int(t["units_sampled"].sum()),
    }
    say("Suite", f"{len(t)} benchmarks in six domains: " + ", ".join(f"{k} {v}" for k, v in N["suite"]["by_domain"].items())
        + f"; {N['suite']['record_types']} record types; {N['suite']['by_channel_class'].get('sparse')} sparse or symbolic and "
        f"{N['suite']['by_channel_class'].get('dense')} dense; {N['suite']['text_benchmarks']} text and {N['suite']['image_benchmarks']} image benchmarks; "
        f"units sampled per benchmark {N['suite']['units_sampled']} ({N['suite']['units_total_sampled']} units in all).")
    cards, bootstrap = [], Counter()
    for benchmark in t["test"]:
        folder = FROZEN / "conversions" / benchmark
        card = json.loads((folder / "card.json").read_text())
        cards.append(card)
        metric = card["metric"]
        if "scorer" in metric:
            reps = metric["scorer"].get("bootstrap", 200)
            label = f"{reps} native scorer replicates" if reps else "no resampling"
        else:
            label = "2,000 group replicates" if "group_by" in metric else "2,000 unit replicates"
        bootstrap[label] += 1
    N["conversion_protocol"] = {
        "stratified_sampling": sum(bool(c["split"].get("strata")) for c in cards),
        "sampling_seeds": dict(Counter(str(c["split"].get("seed", "")) for c in cards)),
        "builtin_metrics": dict(Counter(c["metric"]["id"] for c in cards if "scorer" not in c["metric"])),
        "native_scorers": sum("scorer" in c["metric"] for c in cards),
        "floor_strategies": dict(Counter(c["bars"]["floor"].get("answers", {}).get("strategy", "fixed")
                                         for c in cards)),
        "bootstrap": dict(bootstrap),
    }

    # ---- coverage and answers ----------------------------------------------------------------------
    s = rc.scores("record", rc.FRONTIER)
    s = s[s["test"].isin(t["test"])]
    N["coverage"] = {m: int((s["model"] == m).sum()) for m in rc.FRONTIER}
    N["frontier_model_count"] = len(rc.FRONTIER)
    N["answers_frontier_record"] = int(s["answered"].sum())
    allc = rc.table("scores.csv")
    allc = allc[allc["test"].isin(t["test"])]
    N["answers_by_condition_all_models"] = {k: int(v) for k, v in allc.groupby("condition")["answered"].sum().items()}
    N["answers_all"] = int(allc["answered"].sum())
    say("Suite", "Benchmarks with a record score: " + ", ".join(f"{rc.MODEL_LABEL[m]} {n}" for m, n in N["coverage"].items())
        + f". Answers of the eight models with the record: {N['answers_frontier_record']:,}; answers of all models and conditions: {N['answers_all']:,} "
        f"({N['answers_by_condition_all_models']}).")

    # ---- above the trivial baseline -------------------------------------------------------------
    N["above_baseline"] = {}
    for m in rc.FRONTIER:
        sm = s[s["model"] == m]
        defined = sm["above_floor"].notna() & sm["lo"].notna() & sm["hi"].notna()
        above = sm.loc[defined, "above_floor"].astype(str).str.lower().eq("true").sum()
        N["above_baseline"][m] = {"above": int(above), "with_interval": int(defined.sum()),
                                  "median_skill": round(float(sm["skill"].median()), 3) if sm["skill"].notna().any() else None}
    say("Above baseline", "Interval excludes the trivial baseline on: " + "; ".join(
        f"{rc.MODEL_LABEL[m]} {frac(v['above'], v['with_interval'])} (median skill {v['median_skill']})" for m, v in N["above_baseline"].items()))
    common = set(t["test"])
    for m in rc.FRONTIER:
        common &= set(s.loc[s["model"] == m, "test"])
    N["common_benchmarks_all_seven"] = len(common)
    N["common_benchmark_ids"] = sorted(common)
    N["median_skill_common"] = {}
    N["above_baseline_common"] = {}
    common_scores = s[s["test"].isin(common)]
    baseline_ok = common_scores["above_floor"].notna() & common_scores["lo"].notna() & common_scores["hi"].notna()
    by_test = common_scores[baseline_ok].groupby("test").size()
    common_defined = set(by_test[by_test == len(rc.FRONTIER)].index)
    for model in rc.FRONTIER:
        sub = common_scores[common_scores["model"] == model]
        skill = sub["skill"].median() if sub["skill"].notna().any() else None
        N["median_skill_common"][model] = round(float(skill), 3) if skill is not None else None
        N["above_baseline_common"][model] = {
            "above": int(sub[sub["test"].isin(common_defined)]["above_floor"].astype(str).str.lower().eq("true").sum()),
            "with_interval": len(common_defined),
        }
    say("Above baseline", f"Median skill on the {len(common)} benchmarks all eight took: " + ", ".join(
        f"{rc.MODEL_LABEL[m]} {v}" for m, v in N["median_skill_common"].items()))

    # ---- standing among published specialists -----------------------------------------------------
    pub = rc.published()
    st = rc.standing()
    st.to_csv(out / "standing.csv", index=False)
    N["published"] = {
        "specialist_scores": int(len(pub)),
        "benchmarks_with_list": int(pub["test"].nunique()),
        "per_benchmark_min": int(pub.groupby("test").size().min()),
        "per_benchmark_median": float(pub.groupby("test").size().median()),
        "per_benchmark_max": int(pub.groupby("test").size().max()),
        "benchmarks_without_list": sorted(set(t["test"]) - set(pub["test"])),
    }
    say("Specialists", f"{N['published']['specialist_scores']} published specialist scores on {N['published']['benchmarks_with_list']} benchmarks "
        f"({N['published']['per_benchmark_min']} to {N['published']['per_benchmark_max']} per benchmark, median {N['published']['per_benchmark_median']:g}); "
        f"no list for {N['published']['benchmarks_without_list']}.")
    N["standing"] = {m: standing_summary(st[st["model"] == m]) for m in rc.FRONTIER}
    best = best_rows(st)
    N["standing"]["best_of_seven"] = standing_summary(best)
    without_retired_flash = best[~best["test"].isin(retired_flash_benchmarks())]
    N["standing_without_retired_flash_benchmarks"] = standing_summary(without_retired_flash)
    N["standing_on_common_seven"] = standing_summary(best[best["test"].isin(common)])
    N["standing_common_by_model"] = {
        m: standing_summary(st[(st["model"] == m) & st["test"].isin(common)]) for m in rc.FRONTIER
    }
    N["standing_coverage"] = {
        "all_available": len(best), "without_retired_flash_benchmarks": len(without_retired_flash),
        "common_seven": len(common),
    }
    for key in ("standing_without_retired_flash_benchmarks", "standing_on_common_seven"):
        v = N[key]
        name = "Common to all eight" if key == "standing_on_common_seven" else "Without retired Flash benchmarks"
        say("Specialists", f"{name}: {v['outranks_all']} all, "
            f"{v['outranks_half_or_more']} upper half, {v['outranks_at_least_one']} any "
            f"of {v['benchmarks_with_list']} benchmarks with a list.")
    for scope, subset in (("without_retired_flash_benchmarks", without_retired_flash),
                          ("common_seven", best[best["test"].isin(common)])):
        N[f"best_model_counts_{scope}"] = {rc.MODEL_LABEL[k]: int(v) for k, v in subset["model"].value_counts().items()}
        N[f"standing_by_class_{scope}"] = {
            f"{column}/{label}": standing_summary(group)
            for column in ("channel_class", "regime") for label, group in subset.groupby(column)
        }
        count, ends = interval_counts(subset)
        N[f"standing_{scope}_interval_ends"] = ends
        N[f"standing_{scope}_with_interval"] = count
    for key, v in N["standing"].items():
        name = rc.MODEL_LABEL.get(key, "Best of eight")
        say("Specialists", f"{name}: outranks every published specialist on {frac(v['outranks_all'], v['benchmarks_with_list'])}, "
            f"at least half on {v['outranks_half_or_more']}, at least one on {v['outranks_at_least_one']}, none on {v['outranks_none']}; "
            f"median share outranked {v['median_share']}; {v['specialists_outranked']} of {v['specialists_published']} published scores outranked.")
    N["best_model_counts"] = {rc.MODEL_LABEL[k]: int(v) for k, v in best["model"].value_counts().items()}
    say("Specialists", f"Best model per benchmark (ties to the first in the order of the figures): {N['best_model_counts']}.")

    # by record class and knowledge class
    N["standing_by_class"] = {}
    for col in ("channel_class", "regime"):
        for cls, sub in best.groupby(col):
            v = standing_summary(sub)
            N["standing_by_class"][f"best_of_seven/{cls}"] = v
            say("Record class", f"Best of eight, {cls}: outranks all on {frac(v['outranks_all'], v['benchmarks_with_list'])}, at least half on "
                f"{v['outranks_half_or_more']}, at least one on {v['outranks_at_least_one']}, none on {v['outranks_none']}; median share {v['median_share']}.")
        for m in rc.FRONTIER:
            for cls, sub in st[st["model"] == m].groupby(col):
                N["standing_by_class"][f"{m}/{cls}"] = standing_summary(sub)
    for (r, c), sub in best.groupby(["regime", "channel_class"]):
        v = standing_summary(sub)
        N["standing_by_class"][f"best_of_seven/{r}/{c}"] = v
        say("Record class", f"Best of eight, {r} and {c}: all {frac(v['outranks_all'], v['benchmarks_with_list'])}, half or more "
            f"{v['outranks_half_or_more']}, at least one {v['outranks_at_least_one']}; median share {v['median_share']}.")
    sparse = best[best["channel_class"] == "sparse"]
    v = standing_summary(sparse)
    N["sparse_upper_half"] = {"upper_half": v["outranks_half_or_more"], "all_sparse": len(sparse),
                              "with_list": v["benchmarks_with_list"],
                              "more_than_half_of_all_sparse": 2 * v["outranks_half_or_more"] > len(sparse)}
    names = lambda ids: ", ".join(rc.NAMES[i] for i in ids)
    N["lists"] = {
        "outranks_all": sorted(best.loc[best["share"] == 1, "test"]),
        "outranks_none": sorted(best.loc[(best["share"] == 0) & (best["n_published"] > 0), "test"]),
    }
    say("Specialists", "Best of eight outranks every published specialist on: " + names(N["lists"]["outranks_all"]) + ".")
    say("Specialists", "Best of eight outranks no published specialist on: " + names(N["lists"]["outranks_none"]) + ".")

    # sensitivity: also count the published rows excluded for a difference of input, split or protocol
    raw = rc._published()
    raw = raw[raw["test"].isin(t["test"])]
    other = set(rc.protocol().query("protocol == 'different protocol'")["test"])
    included = raw["included"] & raw["score"].notna() & ~raw["test"].isin(other)
    assert int(included.sum()) == len(pub)
    N["published"]["excluded_rows"] = int((~included).sum())
    extra = raw[(~included) & raw["score"].notna()
                & ~raw["kind"].astype(str).str.contains("trivial|general-purpose", case=False)
                & ~raw["exclusion_reason"].astype(str).str.contains(r"rule 5|duplicate", case=False)]
    tt = rc.table("tests.csv").set_index("test")
    rows = []
    for _, r in best.iterrows():
        d = tt.loc[r["test"], "direction"]
        ex = extra.loc[extra["test"] == r["test"], "score"].to_numpy(float)
        inc = pub.loc[pub["test"] == r["test"], "score"].to_numpy(float)
        allv = np.concatenate([inc, ex])
        if len(allv) == 0:
            continue
        k = int((r["score"] >= allv).sum()) if d == "higher" else int((r["score"] <= allv).sum())
        if str(r.get("standing_eligible")).lower() == "false":
            k = 0
        rows.append({"test": r["test"], "n_outranked": k, "n_published": len(allv), "share": k / len(allv)})
    sens = pd.DataFrame(rows)
    N["standing_sensitivity_all_rows"] = {"excluded_rows_added": int(len(extra)), **standing_summary(sens)}
    v = N["standing_sensitivity_all_rows"]
    say("Sensitivity", f"With the {v['excluded_rows_added']} published rows that the eligibility rule excludes for a difference of input, split or "
        f"protocol also counted: best of eight outranks all on {frac(v['outranks_all'], v['benchmarks_with_list'])}, at least half on "
        f"{v['outranks_half_or_more']}, at least one on {v['outranks_at_least_one']}, none on {v['outranks_none']}; median share {v['median_share']}.")
    # the interval ends of the best model's share
    count, ends = interval_counts(best)
    N["standing"]["best_of_seven"]["half_or_more_at_interval_ends"] = ends
    N["standing"]["best_of_seven"]["with_interval"] = count
    say("Specialists", f"At the unfavourable and favourable ends of its 95% interval, the best of eight "
        f"matches at least half of the specialists on {ends[0]} and {ends[1]} of {count} benchmarks with a list and interval.")

    # protocol of the specialist evaluations
    try:
        pr = rc.protocol()
        pr = pr[pr["test"].isin(t["test"])]
        N["protocol"] = {k: int(v) for k, v in pr["protocol"].value_counts().items()}
        say("Specialists", f"Relation of the specialists' evaluation to the sampled units: {N['protocol']}.")
    except FileNotFoundError:
        pass

    # same-unit paired comparisons with the strongest specialist's released predictions
    ps = rc.table("paired_specialist.csv")
    ps = ps[ps["model"].isin(rc.FRONTIER)]
    N["same_unit"] = {"benchmarks": int(ps["test"].nunique()), "rows": int(len(ps)),
                      "verdicts": {k: int(v) for k, v in ps["verdict"].value_counts().items()}}
    say("Same units", f"Paired with the strongest specialist's released predictions on the sampled units: {N['same_unit']['benchmarks']} benchmarks, "
        f"{N['same_unit']['rows']} model and benchmark pairs, verdicts {N['same_unit']['verdicts']}.")

    # ---- record removal -----------------------------------------------------------------------------
    pairs = rc.table("pairs_strict.csv")
    rr = pairs[(pairs["comparison"] == "record") & pairs["test"].isin(t["test"])]
    N["record_removal"] = {}
    tot = {"pairs": 0, "with_interval": 0, "lower": 0, "no_difference": 0, "higher": 0, "point_favours_removal": 0}
    for m, sub in rr.groupby("pair"):
        ci = sub[sub["verdict"].isin(["better", "no difference", "worse"])]
        v = {"pairs": int(len(sub)), "with_interval": int(len(ci)), "lower": int((ci["verdict"] == "better").sum()),
             "no_difference": int((ci["verdict"] == "no difference").sum()), "higher": int((ci["verdict"] == "worse").sum()),
             "point_favours_removal": int((sub["diff_better_positive"] < 0).sum())}
        N["record_removal"][m] = v
        for k in tot:
            tot[k] += v[k]
        say("Record removal", f"{rc.MODEL_LABEL.get(m, m)}: lower without the record on {frac(v['lower'], v['with_interval'])} benchmarks with an interval, "
            f"no detectable change on {v['no_difference']}, higher on {v['higher']}; {v['pairs']} paired benchmarks, point estimate favours removal on {v['point_favours_removal']}.")
    N["record_removal"]["total"] = tot
    say("Record removal", f"All three models: lower on {frac(tot['lower'], tot['with_interval'])}, no detectable change on {tot['no_difference']}, higher on {tot['higher']}; "
        f"{tot['pairs']} pairs, point estimate favours removal on {tot['point_favours_removal']}.")

    # ---- controls -----------------------------------------------------------------------------------
    cc = rc.table("channel_controls.csv")
    N["channel_controls"] = json.loads(cc.to_json(orient="records"))
    for (ctrl, test), sub in cc.groupby(["control", "test"]):
        inside = "in the suite" if test in set(t["test"]) else "outside the suite"
        say("Controls", f"{ctrl} ({test}, {inside}; {sub['description'].iloc[0]}): " + "; ".join(
            f"{rc.MODEL_LABEL.get(r['model'], r['model'])} full {r['full_score']:.3g}, control {r['control_score']:.3g}, difference {r['full_minus_control_better_pos']:+.3g} "
            f"[{r['lo']:+.3g}, {r['hi']:+.3g}], {r['verdict']}" for _, r in sub.iterrows()))
    mc = rc.table("memory_checks.csv")
    N["memory_checks"] = json.loads(mc.to_json(orient="records"))
    for probe, sub in mc.groupby("probe"):
        say("Controls", f"{probe}: " + "; ".join(
            f"{rc.MODEL_LABEL.get(r['model'], r['model'])} {r['score']:.3g} [{r['lo']:.3g}, {r['hi']:.3g}]"
            + (f" against {r['record_score']:.3g} with the record (difference {r['probe_minus_record']:+.3g} [{r['diff_lo']:+.3g}, {r['diff_hi']:+.3g}])" if pd.notna(r["record_score"]) else "")
            for _, r in sub.iterrows()))
    pro = rc.table("prospective.csv")
    N["prospective"] = json.loads(pro.to_json(orient="records"))
    say("After training", "Water temperature, CRPS: " + "; ".join(f"{rc.MODEL_LABEL.get(r['model'], r['model'])} {r['crps']:.3f}" + (f" (skill {r['skill']:.2f})" if pd.notna(r["skill"]) else "") for _, r in pro.iterrows()))
    pc = rc.table("post_contacts.csv")
    N["post_contacts"] = json.loads(pc.to_json(orient="records"))
    say("After training", "Protein contacts: " + "; ".join(
        f"{rc.MODEL_LABEL.get(r['model'], r['model'])} precision {r['real_precision']:.3f} ({int(r['tp_total'])} of {int(r['pred_total'])}), top L/5 precision {r['prec_L5']:.3f}, F1 {r['real_f1']:.3f}"
        + (f", shuffled precision {r['shuffled_precision']:.4f}" if pd.notna(r["shuffled_precision"]) else "") for _, r in pc.iterrows()))

    # ---- generations --------------------------------------------------------------------------------
    sa = rc.table("scores.csv")
    sa = sa[(sa["condition"] == "record") & sa["test"].isin(t["test"])]
    N["generations"] = {}
    for fam, line in (("Claude", rc.CLAUDE_LINE + ["claude-fable-5-2"]), ("GPT", rc.GPT_LINE + ["gpt-6.2-astra"])):
        sets = [set(sa.loc[sa["model"] == m, "test"]) for m in line]
        shared = set.intersection(*sets)
        med = {m: round(float(sa[(sa["model"] == m) & sa["test"].isin(shared)]["skill"].median()), 3) for m in line}
        N["generations"][fam] = {"shared_benchmarks": len(shared), "median_skill": med}
        say("Generations", f"{fam} line on its {len(shared)} shared benchmarks, median skill: " + ", ".join(f"{rc.MODEL_LABEL[m]} {v}" for m, v in med.items()))
    gen = pairs[pairs["comparison"] == "generation"]
    N["generation_pairs"] = {}
    for pair, sub in gen.groupby("pair"):
        sub = sub[sub["test"].isin(t["test"])]
        v = {k: int((sub["verdict"] == k).sum()) for k in ("better", "no difference", "worse")}
        v["benchmarks"] = int(len(sub))
        N["generation_pairs"][pair] = v
        say("Generations", f"{pair}: better on {v['better']}, no detectable change on {v['no difference']}, worse on {v['worse']} of {v['benchmarks']}.")

    # ---- reference: Claude Opus 5, the model that answered the units declined by the Claude models -----
    # Reference run outside the eight-model frontier pool.
    REF = "claude-opus-5"
    sr = rc.scores("record", [REF])
    sr = sr[sr["test"].isin(t["test"])]
    if len(sr):
        defined = sr["above_floor"].notna() & sr["lo"].notna() & sr["hi"].notna()
        above = int(sr.loc[defined, "above_floor"].astype(str).str.lower().eq("true").sum())
        st_ref = rc.standing([REF])
        both = sorted(set(sr["test"]) & set(s.loc[s["model"] == "claude-opus-5-5", "test"]))
        med_both = {m: round(float(rc.scores("record", [m]).set_index("test").loc[both, "skill"].median()), 3)
                    for m in (REF, "claude-opus-5-5", "claude-fable-5-2")}
        with_reference = pd.concat([st, st_ref])
        best_with_reference = best_rows(with_reference[with_reference["n_published"] > 0])
        fb = rc.table("opus5_fallback_summary.csv")
        fb = fb[(fb["view"] == "record") & fb["benchmark"].isin(t["test"])]
        sri = sr.set_index("test")
        declined = {}
        for bench, sub in fb.groupby("benchmark"):
            declined[bench] = {"opus5_reference": None if bench not in sri.index else round(float(sri.loc[bench, "score"]), 4),
                               "requested": {r["requested_model"]: {"units_answered_by_opus5": int(r["units_answered_by_opus5"]),
                                                                    "score_reported": round(float(r["score_reported"]), 4),
                                                                    "score_opus5_counted": round(float(r["score_opus5_counted"]), 4)}
                                             for _, r in sub.iterrows()}}
        N["reference_opus5"] = {
            "benchmarks": int(len(sr)), "above": above, "with_interval": int(defined.sum()),
            "median_skill": round(float(sr["skill"].median()), 3),
            "median_skill_shared_with_opus_5_5": {"benchmarks": len(both), **med_both},
            "standing": standing_summary(st_ref),
            "best_of_eight": {**standing_summary(best_with_reference),
                              "benchmarks_where_opus5_is_best": sorted(best_with_reference.loc[best_with_reference["model"] == REF, "test"])},
            "declined_benchmarks": declined,
        }
        R5 = N["reference_opus5"]
        say("Reference model", f"Claude Opus 5 (reference model) with the record on {R5['benchmarks']} benchmarks: "
            f"interval excludes the trivial baseline on {frac(above, defined.sum())}, median skill {R5['median_skill']}; "
            f"on the {len(both)} benchmarks shared with Claude Opus 5.5, median skill " + ", ".join(
                f"{rc.MODEL_LABEL[m]} {v}" for m, v in med_both.items()) + ".")
        say("Reference model", "Claude Opus 5 among published specialists: all on {outranks_all}, at least half on "
            "{outranks_half_or_more}, at least one on {outranks_at_least_one} of {benchmarks_with_list}; "
            "{specialists_outranked} of {specialists_published} published scores matched or exceeded.".format(**R5["standing"]))
        say("Reference model", "Best of nine including Claude Opus 5: all on {outranks_all}, at least half on "
            "{outranks_half_or_more}, at least one on {outranks_at_least_one}; {specialists_outranked} published scores; ".format(
                **R5["best_of_eight"]) + f"Claude Opus 5 best on {R5['best_of_eight']['benchmarks_where_opus5_is_best']}.")
        say("Reference model", "Declined benchmarks: " + "; ".join(
            f"{rc.NAMES.get(b, b)}: Claude Opus 5 {v['opus5_reference']}, " + ", ".join(
                f"{rc.MODEL_LABEL[m]} {r['score_reported']} as reported ({r['units_answered_by_opus5']} units by Claude Opus 5), "
                f"{r['score_opus5_counted']} with them counted" for m, r in v["requested"].items())
            for b, v in declined.items()))

    # ---- budgets ------------------------------------------------------------------------------------
    cb = rc.table("client_budgets.csv")
    N["budgets"] = json.loads(cb[["model", "record_calls", "median_seconds", "max_seconds", "median_output_tokens"]].to_json(orient="records"))
    say("Budgets", "; ".join(f"{rc.MODEL_LABEL.get(r['model'], r['model'])}: median {r['median_seconds']} s and {r['median_output_tokens']:g} output tokens per call"
                             for _, r in cb.iterrows() if pd.notna(r["median_output_tokens"])))
    costs = rc.table("model_costs.csv")
    costs = costs[costs["cohort"] == "with_record"]
    N["record_cost"] = {
        "archived_calls": int(costs["calls"].sum()),
        "calls_with_cost": int(costs["calls_with_cost"].sum()),
        "observed_list_price_subtotal_usd": round(float(costs["observed_cost_subtotal_usd"].sum()), 2),
        "by_model": json.loads(costs[["model", "calls", "calls_with_cost", "median_cost_usd",
                                      "observed_cost_subtotal_usd", "median_benchmark_total_usd"]].to_json(orient="records")),
    }
    reference_costs = rc.table("opus5_reference_costs.csv")
    N["opus5_reference_costs"] = json.loads(reference_costs[
        reference_costs["benchmark"].str.startswith("all ")
    ].to_json(orient="records"))

    supplement = ARTIFACTS / "supplement_numbers.json"
    if supplement.is_file():
        N["round_supplement"] = {key: value for key, value in json.loads(supplement.read_text()).items()
                                 if key != "effort"}
    if out.resolve() == rc.DATA.resolve():
        runpy.run_path(str(HERE / "list_sensitivity_2026-12-03/build.py"), run_name="__main__")
        N["standing_sensitivity"] = json.loads(pd.read_csv(out / "standing_sensitivity.csv").to_json(orient="records"))
    metrics = pd.read_csv(EXPERIMENT / "metrics_by_domain.csv")
    N["metrics_by_domain"] = {str(domain): dict(group["kind of metric"].value_counts())
                              for domain, group in metrics.groupby("domain")}
    N["metrics_by_domain"] = {domain: {str(kind): int(n) for kind, n in groups.items()}
                              for domain, groups in N["metrics_by_domain"].items()}
    fallback = rc.table("opus5_fallback_units.csv")
    fallback = fallback[fallback["benchmark"].isin(t["test"])]
    N["declined_units"] = {f"{model}/{view}": int(n) for (model, view), n in
                           fallback.groupby(["requested_model", "view"]).size().items()}
    (out / "paper_numbers.json").write_text(json.dumps(N, indent=1, default=str, allow_nan=False) + "\n")
    md = ["# Numbers for the manuscript", "",
          "Written by `analysis/paper_numbers.py`. Every statement is computed from `data/*.csv` and the verified",
          "list of published specialist scores. Cite numbers from here and nowhere else.", ""]
    last = None
    for sec, text in L:
        if sec != last:
            md += ["", f"## {sec}", ""]
            last = sec
        md.append(f"- {text}")
    (out / "paper_numbers.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out/'paper_numbers.json'}, {out/'paper_numbers.md'}, {out/'standing.csv'}")


if __name__ == "__main__":
    main()
