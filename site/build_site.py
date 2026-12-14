#!/usr/bin/env python3
"""Build the dynamic Raw Data Bench results site (site/index.html) from stored experiment tables.

Numbers come from the stored experiment tables, verified specialist lists, benchmark catalogue,
and live run state under exp1/.
"""
import os
import csv
import json
import math
import re
import statistics
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
VERIFIED = Path(os.environ.get("RAWSCI_SPECIALISTS", ROOT / "benchmarks/specialists"))
ASSETS = (Path(os.environ.get("RAWSCI_CATALOGUE", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[1])) / "catalogue")))
EXP = (Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[1])) / "experiment/exp1")))

NAMES = {
    "care-enzyme-class": "CARE enzyme class",
    "chemllmbench-iupac": "IUPAC naming",
    "ecg200": "ECG200 heartbeat",
    "g3-w2-hint-phase-i": "HINT phase I trials",
    "g4-german-covid-nowcast": "COVID-19 nowcast",
    "genomic-benchmarks-mouse-enhancers": "Mouse enhancers",
    "llm4mat-mp-fepa": "Formation energy",
    "longebench-nhanes-mortality": "Ten-year mortality",
    "matbench-bulk-modulus": "Bulk modulus",
    "matbench-discovery-stability": "Crystal stability",
    "monash-m1-yearly": "M1 annual series",
    "w3-archiveii": "RNA structure",
    "w3-bh-hte-ood": "Reaction success",
    "w3-geo-bench-bigearthnet": "Land cover",
    "w3-longevity-dnam": "Methylation age",
    "w3-massspecgym": "MassSpecGym",
    "w3-micro-bench": "Micro-Bench",
    "w3-neon-aquatics": "Water temperature",
    "w3-pathmnist": "PathMNIST",
    "w3-stargazer-easy": "Radial velocity",
    "w4-tu-next-residue": "Next amino acid",
    "w5-neuro-bci2b": "Imagined hand movement",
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
    "w6-neuro-sleep-edf20": "Sleep staging EEG (Sleep-EDF)",
    "w8-bci-iv-2a": "22-ch motor EEG (BCI-IV-2a)",
    "w8-uci-har": "IMU activity (UCI-HAR)",
    "w8-isic2018-task3": "Dermoscopy lesions (ISIC 2018)",
    "w8-galaxy10-decals": "Galaxy morphology (Galaxy10)",
    "w8-geobench-eurosat-rgb": "Satellite land use (EuroSAT)",
    "w8-jarvis-dft": "Crystal formation energy (JARVIS-DFT)",
    "w8-uspto-mit": "Forward synthesis (USPTO-MIT)",
    "w8-nine-species-yeast": "Yeast peptide MS/MS (Nine-Species)",
    "w8-scgpt-ms": "Brain scRNA-seq (scGPT MS)",
    "w8-scgpt-myeloid": "Myeloid scRNA-seq (scGPT)",
    "w8-cafa3-mfo-nk": "Protein GO function (CAFA3)",
    "w6-tape": "Secondary structure Q3 (CB513)",
    "w8-bernett-human-ppi": "Human PPI (Bernett)",
    "w8-flip-meltome-mixed": "Melting temperature (FLIP Meltome)",
    "w6-gue": "Core promoter DNA (GUE)",
    "w6-peer": "GFP fluorescence (PEER)",
    "w9-tdc-ames": "Ames mutagenicity (TDC)",
    "w9-tdc-lipophilicity": "Lipophilicity logD (TDC)",
    "w9-tdc-herg": "Cardiac hERG block (TDC)",
    "w9-proteingym-clinical": "Clinical variants (ProteinGym)",
    "w9-medmnist-blood": "Blood cell microscopy (BloodMNIST)",
    "w9-medmnist-pneumonia": "Chest X-ray pneumonia (MedMNIST)",
    "w9-medmnist-organa": "Abdominal CT organs (OrganAMNIST)",
    "w10-abide-fmri-asd": "Brain fMRI autism (ABIDE)",
    "w10-brain-tumor-mri": "Brain tumor MRI (Cheng)",
    "w10-bonn-epilepsy-eeg": "Epilepsy seizure EEG (Bonn)",
}
DOMAINS = [
    "Sequences",
    "Molecules and materials",
    "Cells and omics",
    "Signals and images",
    "Health records and society",
    "Earth, space and physical systems",
]
REGIMES = [
    {
        "id": "zero_entity",
        "short": "Zero-entity signal",
        "label": "Zero-entity / de novo signal",
        "desc": "No named genes, drugs, historical dates, or canonical literature families can answer the item: anonymous series, unknown mass or stellar spectra, synthetic RNAs, unannotated DNA, obscure microbial sequences (raw sequence pretraining, not papers), and all dense waveforms and raw images.",
    },
    {
        "id": "domain_rules",
        "short": "Domain rules",
        "label": "Domain rules and structural priors",
        "desc": "First-principles spectroscopy, chemical mechanism, ADMET, crystal, folding, or surveillance rules act directly on the record without named biological entities; USPTO-MIT is verified under RDKit SMILES randomization, while public compound, family, or date overlap remains possible on unrandomized tasks.",
    },
    {
        "id": "literature",
        "short": "Entity / literature",
        "label": "Entity- and literature-coupled records",
        "desc": "Raw records with named human genes, named ICU clinical tests, or well-studied protein families that also appear in biomedical pretraining corpora (CARE shows 7/40 exact UniProt recall; ProteinShake ignores 3D coordinates; scGPT hPancreas retains 0.850 to 0.925 after masking four hormone markers).",
    },
]
CHANNELS = [
    {"id": "sparse", "short": "Sparse / symbolic", "label": "Sparse, discrete or symbolic tokens"},
    {"id": "dense", "short": "Dense / image", "label": "Dense continuous waveforms and raw images"},
]
REGIME_BY_ID = {r["id"]: r for r in REGIMES}
CHANNEL_BY_ID = {c["id"]: c for c in CHANNELS}
DENSE_TASKS = {
    "w6-ptb-xl", "w5-neuro-bci2b", "w8-bci-iv-2a", "w6-neuro-sleep-edf20", "w10-bonn-epilepsy-eeg", "w8-uci-har",
    "w9-medmnist-blood", "w9-medmnist-pneumonia", "w9-medmnist-organa", "w3-pathmnist", "w10-brain-tumor-mri",
    "w8-isic2018-task3", "w8-galaxy10-decals", "w3-geo-bench-bigearthnet", "w8-geobench-eurosat-rgb",
}
TASK_REGIME = {
    # 1. Zero-entity / de novo signal (22: 9 sparse + 13 dense)
    "monash-m1-yearly": "zero_entity",
    "w8-nine-species-yeast": "zero_entity",
    "w3-massspecgym": "zero_entity",
    "w3-stargazer-easy": "zero_entity",
    "w6-eternabench": "zero_entity",
    "w8-deepstarr-dev": "zero_entity",
    "genomic-benchmarks-mouse-enhancers": "zero_entity",
    "w6-gue": "zero_entity",
    "w4-tu-next-residue": "zero_entity",
    "w6-ptb-xl": "zero_entity",
    "w5-neuro-bci2b": "zero_entity",
    "w8-bci-iv-2a": "zero_entity",
    "w6-neuro-sleep-edf20": "zero_entity",
    "w10-bonn-epilepsy-eeg": "zero_entity",
    "w10-brain-tumor-mri": "zero_entity",
    "w8-uci-har": "zero_entity",
    "w9-medmnist-blood": "zero_entity",
    "w9-medmnist-pneumonia": "zero_entity",
    "w9-medmnist-organa": "zero_entity",
    "w3-pathmnist": "zero_entity",
    "w8-isic2018-task3": "zero_entity",
    "w8-galaxy10-decals": "zero_entity",
    "w3-geo-bench-bigearthnet": "zero_entity",
    "w8-geobench-eurosat-rgb": "zero_entity",
    # 2. Domain rules & structural priors (17, all sparse)
    "w6-nmrarena": "domain_rules",
    "w8-uspto-mit": "domain_rules",
    "w6-rxnmapper-v2": "domain_rules",
    "w8-uspto-50k": "domain_rules",
    "w9-tdc-lipophilicity": "domain_rules",
    "w9-tdc-ames": "domain_rules",
    "w9-tdc-herg": "domain_rules",
    "w6-tdc-caco2": "domain_rules",
    "w6-moleculeace-ar": "domain_rules",
    "matbench-bulk-modulus": "domain_rules",
    "matbench-discovery-stability": "domain_rules",
    "w8-jarvis-dft": "domain_rules",
    "w8-archiveii-full": "domain_rules",
    "w6-tape": "domain_rules",
    "w5-protein-stability": "domain_rules",
    "w6-flusight": "domain_rules",
    "g4-german-covid-nowcast": "domain_rules",
    "w10-abide-fmri-asd": "domain_rules",
    # 3. Entity & literature-coupled (12, all sparse)
    "w6-scgpt-hpancreas": "literature",
    "w8-scgpt-ms": "literature",
    "w8-scgpt-myeloid": "literature",
    "w8-physionet-2012-mortality": "literature",
    "care-enzyme-class": "literature",
    "w5-protein-proteinshake": "literature",
    "w8-cafa3-mfo-nk": "literature",
    "w8-bernett-human-ppi": "literature",
    "w9-proteingym-clinical": "literature",
    "w8-proteingym-substitutions": "literature",
    "w6-peer": "literature",
    "w8-flip-meltome-mixed": "literature",
}
# (id, display_label, short_label, family, tier)
MODEL_CATALOG = [
    ("claude-fable-5-2", "Claude Fable 5.2", "Fable 5.2", "claude", "frontier"),
    ("claude-opus-5-5", "Claude Opus 5.5", "Opus 5.5", "claude", "frontier"),
    ("gpt-6.2-astra", "GPT-6.2 Astra", "6.2 Astra", "gpt", "frontier"),
    ("gpt-6.2-sol", "GPT-6.2 Sol", "6.2 Sol", "gpt", "frontier"),
    ("gpt-6.3-astra", "GPT-6.3 Astra", "6.3 Astra", "gpt", "frontier"),
    ("gemini-4-neon", "Gemini 4 Neon", "4 Neon", "gemini", "frontier"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen", "4 Hydrogen", "gemini", "frontier"),
    ("gemini-3.8-flash", "Gemini 3.8 Flash", "3.8 Flash", "gemini", "frontier"),
    ("claude-opus-5", "Claude Opus 5", "Opus 5", "claude", "generation"),
    ("claude-opus-4-8", "Claude Opus 4.8", "Opus 4.8", "claude", "generation"),
    ("claude-opus-4-7", "Claude Opus 4.7", "Opus 4.7", "claude", "generation"),
    ("claude-opus-4-5", "Claude Opus 4.5", "Opus 4.5", "claude", "generation"),
    ("gpt-6.1-sol", "GPT-6.1 Sol", "6.1 Sol", "gpt", "generation"),
    ("gpt-6-sol", "GPT-6 Sol", "6 Sol", "gpt", "generation"),
    ("gpt-5.6-sol", "GPT-5.6 Sol", "5.6 Sol", "gpt", "generation"),
]
IMAGES = {
    "w3-micro-bench", "w3-pathmnist", "w3-geo-bench-bigearthnet",
    "w8-geobench-eurosat-rgb", "w8-galaxy10-decals", "w8-isic2018-task3",
    "w9-medmnist-blood", "w9-medmnist-pneumonia", "w9-medmnist-organa",
    "w10-brain-tumor-mri",
}
# Records shown on the hero stage: (benchmark id, tab label, record kind). Each record is the first unit of
# the "record" view in the benchmark's own prompts.jsonl, read at build time. Nothing is typed in by hand.
SPECIMENS = [
    ("w6-nmrarena", "NMR spectrum", "nmr"),
    ("w8-nine-species-yeast", "Tandem MS/MS", "msms"),
    ("w9-proteingym-clinical", "Protein variant", "protein"),
    ("w8-uspto-mit", "Reaction SMILES", "reaction"),
    ("w6-scgpt-hpancreas", "Single-cell RNA", "scrna"),
    ("w6-ptb-xl", "12-lead ECG", "ecg"),
]
SNIPPET_CHARS = 640
METRIC = {
    "crps_quantile": "Quantile CRPS",
    "mase": "MASE",
    "mae": "Mean absolute error",
    "rmse": "RMSE",
    "auroc": "AUROC",
    "accuracy": "Accuracy",
    "f1": "F1",
    "balanced_accuracy": "Balanced accuracy",
    "spearman": "Spearman's rho",
    "pearson": "Pearson's r",
    "list_spearman": "Mean within-domain Spearman's rho",
    "pair_f1": "Base-pair F1",
    "position_accuracy": "Position accuracy",
    "top_k_accuracy": "Top-k accuracy",
    "wis_relative": "Relative WIS",
}


def rows(name):
    path = DATA / name
    return list(csv.DictReader(path.open())) if path.is_file() else []


def num(x):
    return None if x in ("", None) else float(x)


def required_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
    with path.open() as handle:
        return list(csv.DictReader(handle))


def verified_specialists(tests):
    """Apply published() from figures/code/rawsci_common.py using the standard library."""
    protocols = {r["test"]: r["protocol"] for r in required_rows(VERIFIED / "benchmark_protocol.csv")}
    specialists = {}
    for row in required_rows(VERIFIED / "published_specialists.csv"):
        cid = row["test"]
        if cid not in tests or protocols.get(cid) == "different protocol":
            continue
        if row["included"].lower() not in {"true", "1", "yes"}:
            continue
        try:
            score = float(row["score"])
        except ValueError:
            continue
        if not math.isnan(score):
            specialists.setdefault(cid, []).append(dict(row, score=score))
    return specialists, protocols


def specialist_spectrum(specialists, higher):
    if not specialists:
        return {}
    scores = [row["score"] for row in specialists]
    entry, sota = (min(scores), max(scores)) if higher else (max(scores), min(scores))
    median = statistics.median(scores)
    strongest = [row for row in specialists if row["score"] == sota]

    def names(score):
        return " | ".join(dict.fromkeys(row["model"] for row in specialists if row["score"] == score)) or None

    sources = list(dict.fromkeys(row["source_url"] for row in strongest if row["source_url"]))
    return {
        "entry_score": entry, "entry_name": names(entry),
        "median_score": median, "median_name": names(median),
        "sota_score": sota, "sota_name": names(sota),
        "sota_source": sources[0] if len(sources) == 1 else None,
        "sota_kind": " | ".join(dict.fromkeys(row["kind"] for row in strongest if row["kind"])),
        "sota_locator": " | ".join(dict.fromkeys(row["locator"] for row in strongest if row["locator"])),
        "n_published": len(scores),
        "source": str((VERIFIED / "published_specialists.csv").relative_to(ROOT)),
    }


def outranked(specialists, score, higher):
    if not specialists or score is None:
        return None
    return sum(score >= r["score"] if higher else score <= r["score"] for r in specialists)


def spectrum_tier(n_out, n_published):
    if n_out is None:
        return "no_list"
    if n_out == n_published:
        return "beats_sota"
    if 2 * n_out >= n_published:
        return "beats_median"
    if n_out:
        return "beats_entry"
    return "below_entry"


def standing_summary(tiers):
    counts = {tier: tiers.count(tier) for tier in ("beats_sota", "beats_median", "beats_entry", "below_entry")}
    half = counts["beats_sota"] + counts["beats_median"]
    return {
        "benchmarks_with_list": sum(counts.values()),
        "outranks_all": counts["beats_sota"],
        "outranks_half_or_more": half,
        "outranks_at_least_one": half + counts["beats_entry"],
        "outranks_none": counts["below_entry"],
    }


def check_standing(tests, frontier_ids, class_summaries):
    path = DATA / "paper_numbers.json"
    if not path.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
    paper = json.loads(path.read_text())  # Structured companion to data/paper_numbers.md.

    def compare(label, computed, expected):
        wanted = {key: expected[key] for key in computed}
        if computed != wanted:
            raise ValueError(f"Verified specialist counts disagree with {path} for {label}: "
                             f"site {computed}; paper {wanted}")

    compare("published scores", {
        "specialist_scores": sum(t["spec_n_published"] for t in tests),
        "benchmarks_with_list": sum(t["spec_n_published"] > 0 for t in tests),
        "benchmarks_without_list": sorted(t["id"] for t in tests if not t["spec_n_published"]),
    }, paper["published"])
    for mid in frontier_ids:
        compare(mid, standing_summary([t["tiers"].get(mid) for t in tests]), paper["standing"][mid])
    best = standing_summary([t["tiers"].get(t["best_model"]) for t in tests])
    compare("best of seven", best, paper["standing"]["best_of_seven"])
    for row in class_summaries:
        key = "/".join(part for part in ("best_of_seven", row["regime"], row["channel"]) if part)
        compare(key, row["standing"], paper["standing_by_class"][key])


def run_progress(main_ids):
    """Inspect live run status on disk for each catalog model."""
    prog = {}
    archived = {(row["test"], row["model"]): int(row["answered"] or row["units"] or 0)
                for row in rows("scores.csv") if row["condition"] == "record"}
    for mid, label, short, fam, tier in MODEL_CATALOG:
        eligible = [c for c in main_ids if not (mid == "gemini-3.8-flash" and c in IMAGES)]
        done = 0
        running = 0
        for c in eligible:
            rj = EXP / "conversions" / c / "runs" / mid / "run.json"
            if not rj.is_file() and archived.get((c, mid), 0) >= 20:
                done += 1
            if rj.is_file():
                try:
                    d = json.loads(rj.read_text())
                    if d.get("state") == "completed" and (d.get("counts") or {}).get("answered", 0) >= 20:
                        done += 1
                    elif d.get("state") == "running":
                        running += 1
                except Exception:
                    pass
        prog[mid] = {"done": done, "running": running, "eligible": len(eligible)}
    return prog


def _nmr_signals(line, kind):
    """Parse one reported peak list line (H_NMR or C_NMR) into header fields and signals."""
    head = re.match(r"[HC]_NMR \((\d+(?:\.\d+)?) MHz, ([^)]+)\) δ (.*)$", line)
    if not head:
        raise ValueError(f"unrecognised {kind} peak list: {line[:60]}")
    mhz, solvent, body = float(head.group(1)), head.group(2), head.group(3)
    # split on commas outside parentheses
    items, depth, cur = [], 0, ""
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            items.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        items.append(cur.strip())
    out = []
    for it in items:
        m = re.match(r"(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?(?: \(([a-z]+)(?:, J = ([\d., ]+) Hz)?(?:, (\d+)H)?\))?$", it)
        if not m:
            raise ValueError(f"unrecognised {kind} signal: {it}")
        a, b = float(m.group(1)), (float(m.group(2)) if m.group(2) else None)
        out.append({
            "ppm": a if b is None else round((a + b) / 2, 3),
            "lo": None if b is None else min(a, b),
            "hi": None if b is None else max(a, b),
            "mult": m.group(3) or "s",
            "j": [float(x) for x in m.group(4).split(",")] if m.group(4) else [],
            "n": int(m.group(5)) if m.group(5) else None,
        })
    return {"mhz": mhz, "solvent": solvent, "signals": out}


def _specimen_viz(kind, lines, body_start):
    """Numbers a record drawing needs, parsed from the record lines of one prompt."""
    after = lambda label: lines[lines.index(label) + 1]
    if kind == "nmr":
        return {"h": _nmr_signals(after("Proton NMR"), "proton"), "c": _nmr_signals(after("Carbon-13 NMR"), "carbon")}
    if kind == "msms":
        mz, inten = json.loads(after("Fragment m/z")), json.loads(after("Fragment intensities"))
        if len(mz) != len(inten):
            raise ValueError("fragment m/z and intensity lists differ in length")
        top = max(inten)
        get = lambda key: next(l.split(":", 1)[1].strip() for l in lines if l.startswith(key + ":"))
        return {
            "precursor_mz": float(get("Precursor m/z")), "charge": int(get("Precursor charge")),
            "mz": [round(v, 2) for v in mz], "rel": [round(v / top, 4) for v in inten],
        }
    if kind == "protein":
        seq = after("Wild-type protein sequence").strip()
        sub = next(l.split(":", 1)[1].strip() for l in lines if l.startswith("Missense substitution:"))
        m = re.match(r"([A-Z])(\d+)([A-Z])$", sub)
        pos = int(m.group(2))
        if seq[pos - 1] != m.group(1):
            raise ValueError(f"substitution {sub} does not match the sequence")
        return {"seq": seq, "sub": sub, "wt": m.group(1), "pos": pos, "mut": m.group(3)}
    if kind == "reaction":
        smiles = after("Input compound SMILES").strip()
        layout = None
        lp = HERE / "specimen_mol_layout.json"
        if lp.is_file():
            saved = json.loads(lp.read_text())
            # coordinates are used only when they were computed for exactly this record
            if saved.get("smiles") == smiles:
                layout = saved["components"]
        return {"smiles": smiles, "components": layout}
    if kind == "scrna":
        genes = []
        for l in lines[lines.index("Gene expression") + 1:]:
            if "\t" not in l:
                break
            sym, val = l.split("\t")
            genes.append([sym, round(float(val), 3)])
        return {"genes": genes}
    if kind == "ecg":
        hz = int(re.search(r"sampled at (\d+) Hz", lines[1]).group(1))
        leads, i = [], body_start
        while i + 1 < len(lines) and not lines[i].startswith("Question:"):
            if lines[i].strip() and re.match(r"-?\d+(,-?\d+)+$", lines[i + 1]):
                leads.append((lines[i].strip(), [int(x) for x in lines[i + 1].split(",")]))
                i += 2
            else:
                i += 1
        n = len(leads[0][1])
        # clinical print layout: four columns of three leads, each column the next quarter of the recording
        cols, seg = 4, n // 4
        per_col = -(-len(leads) // cols)
        return {
            "hz": hz, "n_leads": len(leads), "n_samples": n, "seg": seg,
            "leads": [
                {"name": name, "col": k // per_col, "row": k % per_col, "start": (k // per_col) * seg,
                 "v": vals[(k // per_col) * seg:(k // per_col + 1) * seg]}
                for k, (name, vals) in enumerate(leads)
            ],
        }
    raise ValueError(f"unknown specimen kind {kind}")


def specimens(tests):
    """Example records for the hero stage, read verbatim from each benchmark's prompts.jsonl."""
    out = []
    for cid, tab, kind in SPECIMENS:
        if cid not in tests:
            continue
        path = ROOT / "benchmarks/tasks" / cid / "prompts.jsonl"
        if not path.is_file():
            continue
        try:
            with path.open() as fh:
                row = next(r for r in (json.loads(l) for l in fh) if r.get("view") == "record")
        except (OSError, StopIteration, json.JSONDecodeError) as err:
            raise SystemExit(f"Cannot proceed - could not read a record prompt from {path}: {err}")
        prompt = row["prompt"]
        lines = prompt.split("\n")
        q = next(i for i, l in enumerate(lines) if l.startswith("Question:"))
        body_start = next(i for i, l in enumerate(lines) if i > 1 and l.strip())
        body = "\n".join(lines[body_start:q]).strip()
        question = lines[q].split(":", 1)[1].strip()
        out.append({
            "test": cid,
            "tab": tab,
            "kind": kind,
            "item": row["item_id"],
            "unit": lines[0].split(":", 1)[1].strip(),
            "question": re.split(r"(?<=[?.])\s", question)[0],
            "prompt_chars": len(prompt),
            "record_chars": len(body),
            "snippet": body[:SNIPPET_CHARS],
            "viz": _specimen_viz(kind, lines, body_start),
        })
    return out


def data():
    tests = {r["test"]: r for r in required_rows(DATA / "tests.csv")}
    for row in required_rows(DATA / "standing.csv"):
        TASK_REGIME[row["test"]] = row["regime"]
        if row["channel_class"] == "dense":
            DENSE_TASKS.add(row["test"])
    scores = required_rows(DATA / "scores.csv")
    pairs = rows("pairs_strict.csv")
    paired_spec = rows("paired_specialist.csv")
    paired_by_test = {}
    for ps in paired_spec:
        paired_by_test.setdefault(ps["test"], []).append(ps)
    verified, protocols = verified_specialists(tests)
    spec_spectrum = []

    scored_models = {r["model"] for r in scores if r["condition"] == "record"}
    prog = run_progress(list(tests.keys()))

    # Keep models that either have scored runs OR are active frontier sweeps
    active_models = []
    for mid, label, short, fam, tier in MODEL_CATALOG:
        p = prog[mid]
        if mid in scored_models or tier == "frontier":
            status = "complete" if p["done"] >= p["eligible"] else ("running" if p["running"] > 0 else "partial")
            active_models.append({
                "id": mid,
                "label": label,
                "short": short,
                "family": fam,
                "tier": tier,
                "done": p["done"],
                "eligible": p["eligible"],
                "status": status,
                "scored": mid in scored_models,
            })

    # Frontier models are ordered as in the paper to break best-score ties.
    frontier_ids = [m["id"] for m in active_models if m["tier"] == "frontier"]
    out = []
    total_answers = 0
    for cid, t in tests.items():
        higher = t["direction"] == "higher"
        floor, top = num(t["floor"]), (1.0 if higher else 0.0)
        skill = lambda v: None if v is None or floor is None or top == floor else (v - floor) / (top - floor)
        specialists = verified.get(cid, [])
        spectrum = specialist_spectrum(specialists, higher)
        if spectrum:
            spec_spectrum.append(dict(spectrum, test=cid))
        sota = spectrum.get("sota_score")
        entry_score, median_score = spectrum.get("entry_score"), spectrum.get("median_score")
        # MassSpecGym's verified best equals the baseline, so its position is undefined.
        position_span = sota - floor if sota is not None and floor is not None else None
        reg_id = TASK_REGIME[cid]
        reg = REGIME_BY_ID[reg_id]
        ch_id = "dense" if cid in DENSE_TASKS else "sparse"
        ch = CHANNEL_BY_ID[ch_id]
        entry = {
            "id": cid,
            "name": NAMES.get(cid, t["title"]),
            "title": t["title"],
            "domain": t["domain"],
            "regime": reg_id,
            "regime_short": reg["short"],
            "regime_label": reg["label"],
            "regime_desc": reg["desc"],
            "input_channel": ch_id,
            "channel_short": ch["short"],
            "channel_label": ch["label"],
            "record": t["record_type"].replace("_", " "),
            "operation": t["operation"],
            "metric": METRIC.get(t["metric"], t["metric"]),
            "higher": higher,
            "floor": floor,
            "units": int(t["units_sampled"]) if t["units_sampled"] else None,
            "source": t["source"],
            "url": t["source_url"],
            "specialist": spectrum.get("sota_name"),
            "spec": sota,
            "entry_spec_name": spectrum.get("entry_name"),
            "entry_spec": entry_score,
            "entry_spec_skill": skill(entry_score),
            "median_spec_name": spectrum.get("median_name"),
            "median_spec": median_score,
            "median_spec_skill": skill(median_score),
            "spec_n_published": len(specialists),
            "spec_spectrum_source": spectrum.get("source"),
            "comparator_type": spectrum.get("sota_kind"),
            "locator": spectrum.get("sota_locator"),
            "spec_source_url": spectrum.get("sota_source"),
            "comparability": protocols.get(cid),
            "channel": t.get("channel") or None,
            "units_total": int(t["test_units_total"]) if t.get("test_units_total") else None,
            "tiers": {},
            "pair_stats": {},
            "spec_skill": skill(sota),
            "paired_specialist": paired_by_test.get(cid, []),
            "models": {},
            "removed": {},
            "examples": {},
        }
        for r in scores:
            if r["test"] != cid:
                continue
            v = num(r["score"])
            lo = num(r.get("exact_lo")) if num(r.get("exact_lo")) is not None else num(r["lo"])
            hi = num(r.get("exact_hi")) if num(r.get("exact_hi")) is not None else num(r["hi"])
            s = [skill(x) for x in (lo, hi)] if lo is not None and hi is not None else [None, None]
            cell = {
                "score": v,
                "lo": lo,
                "hi": hi,
                "exact": num(r.get("exact_lo")) is not None,
                "skill": skill(v),
                "position": (v - floor) / position_span if v is not None and position_span else None,
                "slo": min(s) if None not in s else None,
                "shi": max(s) if None not in s else None,
                "above": r["above_floor"] == "True",
                "unparseable": int(r["unparseable"]) if r.get("unparseable") else 0,
            }
            if r.get("answered"):
                total_answers += int(r["answered"])
            elif r.get("units"):
                total_answers += int(r["units"])
            key = {"record": "models", "record removed": "removed", "record with 8 examples": "examples"}[r["condition"]]
            entry[key][r["model"]] = cell
            if key == "models":
                cell["n_outranked"] = outranked(specialists, v, higher)
                if v is not None:
                    entry["tiers"][r["model"]] = spectrum_tier(cell["n_outranked"], len(specialists))
        candidates = [m for m in frontier_ids if m in entry["tiers"]]
        choose_best = max if higher else min
        entry["best_model"] = choose_best(candidates, key=lambda m: entry["models"][m]["score"], default=None)
        entry["pairs"] = {}
        for p in pairs:
            if p["test"] == cid and p["comparison"] in ("record", "examples"):
                entry["pairs"][f"{p['comparison']}:{p['pair']}"] = p["verdict"]
                entry["pair_stats"][f"{p['comparison']}:{p['pair']}"] = {
                    "diff": num(p["diff_better_positive"]), "lo": num(p["lo"]), "hi": num(p["hi"]),
                    "units": int(p["units"]) if p.get("units") else None, "verdict": p["verdict"],
                }
        entry["missing"] = {}
        for m in active_models:
            mid = m["id"]
            if mid in entry["models"]:
                continue
            if mid == "gemini-3.8-flash":
                entry["missing"][mid] = "the client stopped offering this model"
            elif m["status"] == "running":
                entry["missing"][mid] = "sweep running now"
            else:
                entry["missing"][mid] = "earlier 23-test wave"
        out.append(entry)
    out.sort(key=lambda e: (DOMAINS.index(e["domain"]), e["name"]))

    # Domain radar medians for primary frontier models + specialist
    radar_models = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
    for extra in ("claude-fable-5-2", "gpt-6.2-astra", "gpt-6.3-astra", "gemini-4-hydrogen", "gemini-3.8-flash"):
        if sum(1 for e in out if extra in e["models"]) >= 30:
            radar_models.append(extra)
    domain_radar = []
    for dom in DOMAINS:
        sub = [e for e in out if e["domain"] == dom]
        sp_vals = [e["spec_skill"] for e in sub if e["spec_skill"] is not None]
        rec = {"domain": dom, "count": len(sub), "specialist": round(statistics.median(sp_vals), 3) if sp_vals else None, "models": {}}
        for mid in radar_models:
            vals = [e["models"][mid]["skill"] for e in sub if mid in e["models"] and e["models"][mid]["skill"] is not None]
            rec["models"][mid] = round(statistics.median(vals), 3) if vals else None
        domain_radar.append(rec)

    def counts(kind, name):
        v = [p["verdict"] for p in pairs if p["comparison"] == kind and p["pair"] == name]
        return {
            "better": v.count("better"),
            "none": v.count("no difference"),
            "worse": v.count("worse"),
            "na": v.count("n/a"),
            "n": len(v),
        }

    removal = {m: counts("record", m) for m in ("claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon")}

    # Full multi-generation ladders using every available generation on disk
    ladders = {}
    for fam, seq in (
        ("claude", ["claude-opus-4-5", "claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-opus-5-5"]),
        ("gpt", ["gpt-5.6-sol", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.2-sol"]),
    ):
        ms = [m for m in seq if m in scored_models]
        common = [e for e in out if all(m in e["models"] for m in ms)]
        med = []
        for m in ms:
            v = [e["models"][m]["skill"] for e in common if e["models"][m]["skill"] is not None]
            med.append(round(statistics.median(v), 3) if v else None)
        ladders[fam] = {
            "models": ms,
            "tests": len(common),
            "median": med,
            "steps": [counts("generation", f"{ms[i]} -> {ms[i+1]}") for i in range(len(ms) - 1)],
            "lines": [{"name": e["name"], "domain": e["domain"], "skill": [e["models"][m]["skill"] for m in ms]} for e in common],
        }

    # catalogue grid
    land = json.loads((ASSETS / "evaluation-site" / "landscape.json").read_text())["coverage"]
    cat, lm = {}, set()
    catalogue_n = 0
    for r in csv.DictReader((ASSETS / "benchmarks_merged.csv").open()):
        catalogue_n += 1
        cells = {(r["record_type"], r["operation"])}
        for c in (r["also_cells"] or "").replace(";", ",").split(","):
            c = c.strip()
            if ":" in c:
                cells.add(tuple(c.split(":", 1)))
        for c in cells:
            cat[c] = cat.get(c, 0) + 1
        if r["general_lm_evaluated"].strip().lower() == "yes":
            lm |= cells
    cell_of = {"monash-m1-yearly": ("social", "forecast")}
    tested = {}
    for e in out:
        rt = tests[e["id"]]["record_type"]
        tested.setdefault("|".join(cell_of.get(e["id"], (rt, e["operation"]))), []).append(e["name"])
    grid = {
        "ops": land["ops"],
        "rows": [{"id": r["id"], "label": r["label"], "domain": DOMAINS[r["domain"]]} for r in land["rows"]],
        "count": {f"{a}|{b}": n for (a, b), n in cat.items()},
        "lm": sorted(f"{a}|{b}" for a, b in lm),
        "tested": tested,
    }

    def summarize_subset(sub, row_meta):
        best_pos = [e["models"][e["best_model"]]["position"] for e in sub if e["best_model"]]
        best_pos = [p for p in best_pos if p is not None]
        return {
            **row_meta,
            "n": len(sub),
            "med_pos": round(statistics.median(best_pos), 3) if best_pos else None,
            "standing": standing_summary([e["tiers"].get(e["best_model"]) for e in sub]),
        }

    regime_summary = []
    for reg in REGIMES:
        sub = [e for e in out if e["regime"] == reg["id"]]
        regime_summary.append(summarize_subset(sub, {
            "regime": reg["id"], "channel": "", "subrow": False,
            "label": reg["label"], "desc": reg["desc"],
        }))
        if reg["id"] == "zero_entity":
            regime_summary.append(summarize_subset(
                [e for e in sub if e["input_channel"] == "sparse"],
                {"regime": "zero_entity", "channel": "sparse", "subrow": True,
                 "label": "Sparse / token-native zero-entity subset",
                 "desc": "Anonymous M1 series, yeast MS/MS, MassSpecGym, Stargazer, synthetic EternaBench RNA, unlabeled DNA (DeepSTARR, Mouse enhancers, GUE), and Tu & Chen microbial proteins."},
            ))
            regime_summary.append(summarize_subset(
                [e for e in sub if e["input_channel"] == "dense"],
                {"regime": "zero_entity", "channel": "dense", "subrow": True,
                 "label": "Dense continuous waveforms and raw images",
                 "desc": "ECG, multi-channel EEG, IMU, medical scans, galaxy morphology, and satellite RGB patches."},
            ))

    channel_summary = [
        summarize_subset(
            [e for e in out if e["input_channel"] == ch["id"]],
            {"regime": "", "channel": ch["id"], "subrow": False, "label": ch["label"], "desc": ""},
        )
        for ch in CHANNELS
    ]
    check_standing(out, frontier_ids, regime_summary + channel_summary)

    return {
        "tests": out,
        "models": active_models,
        "domains": DOMAINS,
        "regimes": REGIMES,
        "channels": CHANNELS,
        "specimens": specimens(tests),
        "regime_summary": regime_summary,
        "channel_summary": channel_summary,
        "domain_radar": domain_radar,
        "radar_models": radar_models,
        "removal": removal,
        "ladders": ladders,
        "memory": rows("memory_checks.csv"),
        "prospective": rows("prospective.csv"),
        "post_contacts": rows("post_contacts.csv"),
        "continuation": rows("continuation.csv"),
        "controls": rows("controls.csv"),
        "channel_controls": [dict(r, test_name=NAMES.get(r["test"], r["test"])) for r in rows("channel_controls.csv")],
        "paired_specialist": paired_spec,
        "specialist_spectrum": spec_spectrum,
        "common_summary": rows("common_summary.csv"),
        "strong_baselines": rows("strong_baselines.csv"),
        "client_budgets": rows("client_budgets.csv"),
        "dropped": rows("dropped_23_sensitivity.csv"),
        "grid": grid,
        "catalogue_n": catalogue_n,
        "total_answers": total_answers,
        "built": date.today().isoformat(),
    }


def main():
    d = data()
    payload = json.dumps(d, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = (HERE / "template.html").read_text().replace("__DATA__", payload)
    (HERE / "index.html").write_text(html)
    print(f"index.html {len(html)} bytes; {len(d['tests'])} tests; {len(d['models'])} models tracked; {len(d['channel_controls'])} channel control rows")
    print("hero records: " + ", ".join(f"{sp['test']} {sp['item']} ({sp['prompt_chars']} chars)" for sp in d["specimens"]))
    print("Verified specialist counts match data/paper_numbers.json for the best model, each frontier model, and each displayed class")


if __name__ == "__main__":
    main()
