#!/usr/bin/env python3
"""Figures 2 to 4 of the Raw Data Bench manuscript, drawn from the tables in ../data.

Inputs: data/tests.csv, data/scores.csv, data/pairs_strict.csv, data/memory_checks.csv,
data/best_vs_specialist.csv (analysis/build_tables.py) and the per-series M1 errors written by
exp1/memprobe.py score (probes/m1_units.csv). Skill = (score - baseline) / (best - baseline).
Run analysis/build_tables.py first. Writes fig2.pdf, fig3.pdf, fig4.pdf and review PNGs here.
"""
import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nature_figure_utils import (retro_style, figsize_nature, trim_axes, set_domain, add_panel_labels,
                                 label_panel_group, nature_legend, ref_line, save_figure, smart_annotate,
                                 ERRORBAR, INK, GRAY, BLUE, SAGE, PLUM, GOLD, RUST, tighten_to_data,
                                 allow_dead_margin)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
M1_UNITS = Path(os.environ.get("RAWSCI_EXPERIMENT", HERE.parent / "experiment/exp1")) / "probes/m1_units.csv"
NAMES = {"care-enzyme-class": "CARE enzyme class", "chemllmbench-iupac": "IUPAC naming",
         "ecg200": "ECG200 heartbeat", "g3-w2-hint-phase-i": "HINT phase I trials",
         "g4-german-covid-nowcast": "COVID-19 nowcast", "genomic-benchmarks-mouse-enhancers": "Mouse enhancers",
         "llm4mat-mp-fepa": "Formation energy", "longebench-nhanes-mortality": "Ten-year mortality",
         "matbench-bulk-modulus": "Bulk modulus", "matbench-discovery-stability": "Crystal stability",
         "monash-m1-yearly": "M1 annual series", "w3-archiveii": "RNA structure",
         "w3-bh-hte-ood": "Reaction success", "w3-geo-bench-bigearthnet": "Land cover",
         "w3-longevity-dnam": "Methylation age", "w3-massspecgym": "MassSpecGym",
         "w3-micro-bench": "Micro-Bench", "w3-neon-aquatics": "Water temperature",
         "w3-pathmnist": "PathMNIST", "w3-stargazer-easy": "Radial velocity",
         "w4-tu-next-residue": "Next amino acid", "w5-neuro-bci2b": "Imagined hand movement",
         "w5-protein-proteinshake": "Enzyme class from structure",
         "w5-protein-stability": "Unfolding free energy",
         "w8-archiveii-full": "RNA structure (ArchiveII)",
         "w6-rxnmapper-v2": "Reaction atom mapping",
         "w6-completerxn": "Reaction completion",
         "w8-uspto-50k": "Retrosynthesis (USPTO-50k)",
         "w6-scgpt-hpancreas": "Pancreas cell types",
         "w8-physionet-2012-mortality": "ICU mortality (PhysioNet)",
         "w6-flusight": "Flu hospitalizations",
         "w6-nmrarena": "NMR structure elucidation",
         "w6-eternabench": "RNA chemical mapping",
         "w8-proteingym-substitutions": "ProteinGym mutations",
         "w8-deepstarr-dev": "Enhancer activity (DeepSTARR)",
         "w6-moleculeace-ar": "Activity cliffs (MoleculeACE)",
         "w6-tdc-caco2": "Caco-2 permeability",
         "w6-ptb-xl": "12-lead ECG (PTB-XL)",
         "w6-neuro-sleep-edf20": "Sleep EEG (Sleep-EDF)",
         "w8-bci-iv-2a": "22-ch EEG (BCI-IV-2a)",
         "w8-uci-har": "IMU activity (UCI-HAR)",
         "w8-isic2018-task3": "Dermoscopy (ISIC 2018)",
         "w8-galaxy10-decals": "Galaxy morphology (Galaxy10)",
         "w8-geobench-eurosat-rgb": "Land use (EuroSAT)",
         "w8-jarvis-dft": "Formation energy (JARVIS-DFT)",
         "w8-uspto-mit": "Forward synthesis (USPTO-MIT)",
         "w8-nine-species-yeast": "Peptide MS/MS (Yeast)",
         "w8-scgpt-ms": "Brain scRNA-seq (MS)",
         "w8-scgpt-myeloid": "Myeloid scRNA-seq",
         "w8-cafa3-mfo-nk": "Protein GO (CAFA3)",
         "w6-tape": "Secondary structure (CB513)",
         "w8-bernett-human-ppi": "Human PPI (Bernett)",
         "w8-flip-meltome-mixed": "Melting temp (Meltome)",
         "w6-gue": "Core promoter (GUE)",
         "w6-peer": "GFP fluorescence (PEER)",
         "w9-tdc-ames": "Ames mutagenicity (TDC)",
         "w9-tdc-lipophilicity": "Lipophilicity logD (TDC)",
         "w9-tdc-herg": "Cardiac hERG (TDC)",
         "w9-proteingym-clinical": "Clinical variants (ProteinGym)",
         "w9-medmnist-blood": "Blood cells (BloodMNIST)",
         "w9-medmnist-pneumonia": "Chest X-ray (Pneumonia)",
         "w9-medmnist-organa": "Abdominal CT (OrganAMNIST)",
         "w10-abide-fmri-asd": "Brain fMRI (ABIDE ASD)",
         "w10-brain-tumor-mri": "Brain tumor MRI (Cheng)",
         "w10-bonn-epilepsy-eeg": "Epilepsy EEG (Bonn)"}
DOMAINS = ["Sequences", "Molecules and materials", "Cells and omics", "Signals and images",
           "Health records and society", "Earth, space and physical systems"]
MODEL_LABEL = {"claude-fable-5-2": "Claude Fable 5.2", "claude-opus-5-5": "Claude Opus 5.5",
               "gpt-6.2-sol": "GPT-6.2 Sol", "gemini-4-neon": "Gemini 4 Neon",
               "claude-opus-4-5": "Claude Opus 4.5", "claude-opus-5": "Claude Opus 5", "gpt-5.6-sol": "GPT-5.6 Sol",
               "gpt-6-sol": "GPT-6 Sol"}
NEWEST = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
PLOT_MODELS = ["claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
COLOR = {"claude-fable-5-2": RUST["400"], "claude-opus-5-5": GOLD["400"], "gpt-6.2-sol": BLUE["400"], "gemini-4-neon": SAGE["300"],
         "claude-opus-4-5": GOLD["400"], "gpt-5.6-sol": BLUE["400"]}
MARK = {"claude-fable-5-2": "^", "claude-opus-5-5": "o", "gpt-6.2-sol": "s", "gemini-4-neon": "D",
        "claude-opus-4-5": "o", "gpt-5.6-sol": "s"}


def rows(name):
    return list(csv.DictReader((DATA / name).open()))


def num(x):
    return None if x in ("", None) else float(x)


TESTS = {r["test"]: r for r in rows("tests.csv")}


def span(cid):
    t = TESTS[cid]
    best = 1.0 if t["direction"] == "higher" else 0.0
    return best - num(t["floor"])


def to_skill(cid, v):
    return None if v is None else (v - num(TESTS[cid]["floor"])) / span(cid)


def order():
    out = []
    for d in DOMAINS:
        out += sorted([c for c, t in TESTS.items() if t["domain"] == d], key=lambda c: NAMES.get(c, c))
    return out


def fig2():
    scores = [r for r in rows("scores.csv") if r["condition"] == "record" and r["model"] in PLOT_MODELS]
    pairs = [r for r in rows("pairs_strict.csv") if r["comparison"] == "record"]
    spec_band = {r["test"]: r for r in rows("specialist_spectrum.csv")} if (DATA / "specialist_spectrum.csv").is_file() else {}
    tests = order()
    y = {c: len(tests) - 1 - i for i, c in enumerate(tests)}
    fig, axd = plt.subplot_mosaic([["a", "c"], ["a", "d"]], figsize=figsize_nature("double", aspect=0.95),
                                  layout="constrained",
                                  gridspec_kw=dict(width_ratios=[1.18, 1], height_ratios=[1.25, 0.75]))
    ax, cx, dx = axd["a"], axd["c"], axd["d"]
    off = {"claude-fable-5-2": 0.27, "claude-opus-5-5": 0.09, "gpt-6.2-sol": -0.09, "gemini-4-neon": -0.27}
    for c in tests:
        spec = num(TESTS[c]["specialist"])
        med_sp = num((spec_band.get(c) or {}).get("median_score"))
        s0 = to_skill(c, spec) if spec is not None else None
        sm = to_skill(c, med_sp) if med_sp is not None else None
        if sm is not None and s0 is not None:
            ax.plot([sm, s0], [y[c], y[c]], color=GRAY["200"], lw=3.6, solid_capstyle="butt", zorder=1)
        if sm is not None:
            ax.plot([sm, sm], [y[c] - 0.34, y[c] + 0.34], color=GRAY["400"], lw=1.0, solid_capstyle="butt", zorder=2)
        if s0 is not None:
            ax.plot([s0, s0], [y[c] - 0.38, y[c] + 0.38], color=INK, lw=1.3, solid_capstyle="butt", zorder=3)
    for m in PLOT_MODELS:
        first = True
        for r in scores:
            if r["model"] != m or r["test"] not in y:
                continue
            c = r["test"]
            r_lo = num(r.get("exact_lo")) if num(r.get("exact_lo")) is not None else num(r["lo"])
            r_hi = num(r.get("exact_hi")) if num(r.get("exact_hi")) is not None else num(r["hi"])
            v, lo, hi = to_skill(c, num(r["score"])), to_skill(c, r_lo), to_skill(c, r_hi)
            yy = y[c] + off[m]
            if lo is not None:
                lo, hi = sorted((lo, hi))
                ax.plot([max(lo, -1), hi], [yy, yy], color=COLOR[m], lw=0.65, clip_on=False)
            filled = r["above_floor"] == "True"
            ax.scatter([max(v, -1)], [yy], s=11, marker=MARK[m], facecolors=COLOR[m] if filled else "white",
                       edgecolors=COLOR[m], linewidths=0.75, zorder=4, clip_on=False,
                       label=MODEL_LABEL[m] if first else None)
            first = False
    ax.plot([], [], color=GRAY["400"], lw=1.0, label="Median specialist")
    ax.plot([], [], color=INK, lw=1.3, label="SOTA specialist")
    ax.set_yticks([y[c] for c in tests], [NAMES[c] for c in tests])
    ax.set_xlabel("Skill (0, baseline; 1, best possible)")

    # Panel b: Best of the 4 plotted frontier models vs SOTA specialist, color-coded by Beats SOTA / Beats Median / Below Median
    by_test_scores = {}
    for r in scores:
        by_test_scores.setdefault(r["test"], []).append(r)
    pts = []
    for c in tests:
        spec = num(TESTS[c]["specialist"])
        if spec is None or c not in by_test_scores:
            continue
        s_skill = to_skill(c, spec)
        higher = TESTS[c]["direction"] == "higher"
        b_row = max(by_test_scores[c], key=lambda r: num(r["score"])) if higher else min(by_test_scores[c], key=lambda r: num(r["score"]))
        b_val = num(b_row["score"])
        b_skill = to_skill(c, b_val)
        med_sp = num((spec_band.get(c) or {}).get("median_score"))
        beats_sota = (b_val >= spec) if higher else (b_val <= spec)
        beats_med = med_sp is not None and ((b_val >= med_sp) if higher else (b_val <= med_sp))
        tier = "sota" if beats_sota else ("median" if beats_med else "below")
        pts.append((c, s_skill, b_skill, tier))

    cx.plot([0, 1], [0, 1], color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=1)
    tier_cfg = [
        ("below", "white", INK, "Below median spec"),
        ("median", BLUE["300"], BLUE["500"], "Beats median spec"),
        ("sota", RUST["300"], RUST["500"], "Beats SOTA spec"),
    ]
    for tk, fc, ec, lbl in tier_cfg:
        sub = [p for p in pts if p[3] == tk]
        if sub:
            cx.scatter([p[1] for p in sub], [p[2] for p in sub], s=18, facecolors=fc, edgecolors=ec,
                       linewidths=0.75, zorder=3 if tk == "below" else 4, clip_on=False, label=lbl)
    cx.set_xlabel("SOTA specialist skill")
    cx.set_box_aspect(0.92)
    dx.set_box_aspect(0.42)
    cx.set_ylabel("Best frontier LLM skill")
    short_b = {"care-enzyme-class": "CARE", "w6-nmrarena": "NMRArena",
               "w3-stargazer-easy": "Stargazer"}
    place = {"care-enzyme-class": (6, 1, "left"), "w6-nmrarena": (5, 2, "left"),
             "w3-stargazer-easy": (-7, -3, "right")}
    for c, sx_v, sy_v, tk in pts:
        if c in short_b:
            dxo, dyo, ha = place[c]
            cx.annotate(short_b[c], (sx_v, sy_v), xytext=(dxo, dyo), textcoords="offset points",
                        ha=ha, va="center", fontsize=7.0, color=INK)
    nature_legend(cx, loc="upper left")
    verdicts = ["better", "no difference", "worse"]
    shade = {"better": INK, "no difference": GRAY["200"], "worse": RUST["300"]}
    for i, m in enumerate(NEWEST):
        v = [p["verdict"] for p in pairs if p["pair"] == m]
        left = 0
        for k in verdicts:
            n = v.count(k)
            if n:
                dx.barh([i], [n], left=left, color=shade[k], edgecolor="none", height=0.6,
                        label=("Lower without record" if k == "better" else "No detectable change" if k == "no difference" else "Higher without record") if i == 0 else None)
                dx.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=6,
                        color="white" if k == "better" else INK)
            left += n
    dx.set_yticks(range(len(NEWEST)), [MODEL_LABEL[m] for m in NEWEST])
    dx.invert_yaxis()
    dx.set_xlabel("Tests")
    trim_axes(fig)
    for d in DOMAINS[1:]:
        members = [c for c in tests if TESTS[c]["domain"] == d]
        if members:
            ax.axhline(y[members[0]] + 0.5, color=GRAY["200"], lw=0.4, zorder=0)
    ref_line(ax, x=0)
    set_domain(ax, xlim=(-1, 1))
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-0.7, len(tests) - 0.3)
    dx.set_xticks([0, 15, 30, 45, len(tests)])
    set_domain(dx, xlim=(0, len(tests) + 2))
    nature_legend(ax, title="Model", loc="lower left")
    nature_legend(dx, title="Removing the record", loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    add_panel_labels(fig, {"a": ax, "b": cx, "c": dx})
    save_figure(fig, str(HERE / "fig2.pdf"), axes_dict=axd, review_png=str(HERE / "fig2_review.png"))


def prospective_panel(ex):
    """Water temperature: skill on the earlier windows (2024 to October 2026) and on windows measured after every
    model's stated training cutoff (targets from 29 July and 1 October 2026), with 95% bootstrap intervals."""
    pro = {r["model"]: r for r in rows("prospective.csv")}
    models = [m for m in NEWEST if m in pro]
    for i, m in enumerate(models):
        y = len(models) - 1 - i
        old = [num(pro[m][k]) for k in ("skill_before", "skill_before_lo", "skill_before_hi")]
        new = [num(pro[m][k]) for k in ("skill_after", "skill_after_lo", "skill_after_hi")]
        ex.plot([old[0], new[0]], [y + 0.12, y - 0.12], color=GRAY["300"], lw=0.8, zorder=1)
        ex.errorbar([old[0]], [y + 0.12], xerr=[[old[0] - old[1]], [old[2] - old[0]]], fmt="none", ecolor=COLOR[m],
                    **ERRORBAR["forest"])
        ex.scatter([old[0]], [y + 0.12], s=18, facecolors="white", edgecolors=COLOR[m], linewidths=0.8, zorder=3,
                   clip_on=False)
        ex.errorbar([new[0]], [y - 0.12], xerr=[[new[0] - new[1]], [new[2] - new[0]]], fmt="none", ecolor=COLOR[m],
                    **ERRORBAR["forest"])
        ex.scatter([new[0]], [y - 0.12], s=18, color=COLOR[m], edgecolors=INK, linewidths=0.3, zorder=3,
                   clip_on=False)
    ex.set_yticks(range(len(models)), [MODEL_LABEL[m] for m in reversed(models)])
    ex.set_ylim(-0.55, len(models) - 0.45)
    ex.set_xlabel("Water temperature skill (0, persistence)")
    handles = [plt.Line2D([], [], marker="o", ls="none", ms=4, markerfacecolor="white", markeredgecolor=INK, mew=0.8),
               plt.Line2D([], [], marker="o", ls="none", ms=4, markerfacecolor=INK, markeredgecolor=INK, mew=0.3)]
    nature_legend(ex, loc="center left", bbox_to_anchor=(1.01, 0.5), handles=handles,
                  labels=["Earlier windows", "After training cutoff"])
    return ex


def fig3():
    mem = rows("memory_checks.csv")
    order_m = ["claude-opus-4-5", "claude-opus-5-5", "gpt-5.6-sol", "gpt-6.2-sol", "gemini-4-neon"]
    col = {"claude-opus-4-5": GOLD["200"], "claude-opus-5-5": GOLD["400"], "gpt-5.6-sol": BLUE["200"],
           "gpt-6.2-sol": BLUE["400"], "gemini-4-neon": SAGE["300"]}
    fig, axd = plt.subplot_mosaic([["a", "c"], ["b", "d"], ["e", "e"]], figsize=figsize_nature("double", aspect=0.7),
                                  layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.1], height_ratios=[1.05, 1.2, 0.5]))

    def dumbbell(ax, probe, xlabel):
        for i, m in enumerate(order_m):
            r = [x for x in mem if x["probe"] == probe and x["model"] == m]
            if not r:
                continue
            r = r[0]
            ax.plot([num(r["record_score"]), num(r["score"])], [i, i], color=GRAY["300"], lw=0.8, zorder=1)
            ax.scatter([num(r["record_score"])], [i], s=18, color=col[m], edgecolors=INK, linewidths=0.3, zorder=3, clip_on=False,
                       label="With record" if i == 0 else None)
            ax.errorbar([num(r["score"])], [i], xerr=[[num(r["score"]) - num(r["lo"])], [num(r["hi"]) - num(r["score"])]],
                        fmt="none", ecolor=col[m], **ERRORBAR["forest"])
            ax.scatter([num(r["score"])], [i], s=18, facecolors="white", edgecolors=col[m], linewidths=0.8, zorder=3, clip_on=False,
                       label="Identifier only" if i == 0 else None)
        ax.set_yticks(range(len(order_m)), [MODEL_LABEL[m] for m in order_m])
        ax.set_xlabel(xlabel)

    dumbbell(axd["a"], "care-id", "CARE accuracy")
    dumbbell(axd["c"], "hint-id", "HINT AUROC")
    axd["c"].set_yticks(range(len(order_m)), [""] * len(order_m))
    bx = axd["b"]
    named = [x for x in mem if x["probe"] == "care-name"]
    vals = [next(num(x["score"]) for x in named if x["model"] == m) for m in order_m]
    counts = [round(v * 40) for v in vals]
    bx.barh(range(len(order_m)), counts, color=[col[m] for m in order_m], edgecolor="none", alpha=0.85, height=0.6)
    bx.set_yticks(range(len(order_m)), [MODEL_LABEL[m] for m in order_m])
    bx.set_xlabel("CARE sequences named by exact accession ($n$ = 40)")
    dx = axd["d"]
    units = list(csv.DictReader(M1_UNITS.open()))
    for m in order_m:
        u = [r for r in units if r["model"] == m]
        if not u:
            continue
        dx.scatter([float(r["mase_original"]) for r in u], [float(r["mase_rescaled"]) for r in u], s=7, color=col[m],
                   alpha=0.6, edgecolors="none", clip_on=False, label=MODEL_LABEL[m])
    dx.set_xscale("log")
    dx.set_yscale("log")
    dx.set_xlabel("MASE, original series")
    dx.set_ylabel("MASE, rescaled series")
    trim_axes(fig)
    lo = min(dx.get_xlim()[0], dx.get_ylim()[0])
    hi = max(dx.get_xlim()[1], dx.get_ylim()[1])
    dx.plot([lo, hi], [lo, hi], color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=0)
    ref_line(axd["c"], x=0.5)
    ex = prospective_panel(axd["e"])
    set_domain(ex, xlim=(0, 0.7))
    nature_legend(axd["a"], title="CARE and HINT")
    nature_legend(dx, title="Model")
    add_panel_labels(fig, axd)
    save_figure(fig, str(HERE / "fig3.pdf"), axes_dict=axd, review_png=str(HERE / "fig3_review.png"))


def fig4():
    scores = {(r["test"], r["model"]): r for r in rows("scores.csv") if r["condition"] == "record"}
    shots = {(r["test"], r["model"]): r for r in rows("scores.csv") if r["condition"] == "record with 8 examples"}
    fams = {"Claude Opus": ["claude-opus-4-5", "claude-opus-5", "claude-opus-5-5"],
            "GPT Sol": ["gpt-5.6-sol", "gpt-6-sol", "gpt-6.2-sol"]}
    fig, axd = plt.subplot_mosaic([["a1", "a2"], ["b", "b"]], figsize=figsize_nature("double", aspect=0.78),
                                  layout="constrained", gridspec_kw=dict(height_ratios=[0.85, 1.15]))
    for key, (fam, ladder) in zip(("a1", "a2"), fams.items()):
        ax = axd[key]
        common = [c for c in TESTS if all((c, m) in scores for m in ladder)]
        hue = GOLD["400"] if fam.startswith("Claude") else BLUE["400"]
        mat = np.array([[to_skill(c, num(scores[(c, m)]["score"])) for m in ladder] for c in common])
        for row in mat:
            ax.plot(range(3), np.clip(row, -1, 1), color=GRAY["300"], lw=0.6, zorder=1)
        ax.plot(range(3), np.median(mat, axis=0), color=hue, lw=1.4, marker="o", ms=4, zorder=3,
                label=f"Median ($n$ = {len(common)})")
        ax.set_xticks(range(3), [MODEL_LABEL[m].replace("Claude ", "").replace(" Sol", "") for m in ladder])
        ax.set_xlabel(fam)
    axd["a1"].set_ylabel("Skill")
    bx = axd["b"]
    tests = [c for c in order() if any((c, m) in shots for m in NEWEST)]
    yb = {c: len(tests) - 1 - i for i, c in enumerate(tests)}
    off = {"claude-opus-5-5": 0.22, "gpt-6.2-sol": 0.0, "gemini-4-neon": -0.22}
    for m in NEWEST:
        labeled = False
        for c in tests:
            if (c, m) not in shots or (c, m) not in scores:
                continue
            z, s = to_skill(c, num(scores[(c, m)]["score"])), to_skill(c, num(shots[(c, m)]["score"]))
            yy = yb[c] + off[m]
            bx.annotate("", xy=(max(s, -1), yy), xytext=(max(z, -1), yy),
                        arrowprops=dict(arrowstyle="-|>", color=COLOR[m], lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0))
            bx.scatter([max(z, -1)], [yy], s=10, color=COLOR[m], marker=MARK[m], zorder=3, clip_on=False,
                       label=MODEL_LABEL[m] if not labeled else None)
            labeled = True
    bx.set_yticks([yb[c] for c in tests], [NAMES[c] for c in tests])
    bx.set_xlabel("Skill, no examples to eight examples")
    trim_axes(fig)
    ymin_all = min(
        float(np.clip(to_skill(c, num(scores[(c, m)]["score"])), -1, 1))
        for fam, ladder in fams.items()
        for c in TESTS if all((c, m) in scores for m in ladder)
        for m in ladder
    )
    yl_lo = max(-1.0, min(-0.15, round(ymin_all - 0.08, 2)))
    for k in ("a1", "a2"):
        set_domain(axd[k], ylim=(yl_lo, 1.0))
        ref_line(axd[k], y=0)
    axd["a2"].set_yticklabels([])
    ref_line(bx, x=0)
    nature_legend(bx, title="Model")
    label_panel_group(fig, [axd["a1"], axd["a2"]], "a")
    add_panel_labels(fig, {"b": bx})
    save_figure(fig, str(HERE / "fig4.pdf"), axes_dict=axd, review_png=str(HERE / "fig4_review.png"))


if __name__ == "__main__":
    retro_style()
    for f in (fig2, fig3, fig4):
        try:
            f()
            print(f.__name__, "saved")
        except Exception as e:  # report the gate finding and continue with the next figure
            print(f.__name__, "FAILED:", str(e)[:3000])
