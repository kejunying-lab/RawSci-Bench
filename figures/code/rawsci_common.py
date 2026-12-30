"""Shared definitions for the main figures of the RawSci-Bench manuscript.

Every figure script imports this module, so one model, one record class and one comparator keep one
colour, one name and one order across Figures 1 to 5 and the Extended Data.

Sources
- Tables: ../../data/*.csv, written by ../../analysis/build_tables.py from the stored experiment outputs.
- Benchmark classes (input channel, knowledge source): the constants DENSE_TASKS and TASK_REGIME of
  ../../site/build_site.py, read here with `ast` so the site and the figures cannot disagree.
- Per-unit answers and records: EXP/conversions/<benchmark>/ (see workers/nature-2026-11-27/data_inventory.md).

Published specialist scores: `published()`, `protocol()`, `outranked()` and `standing()` read the verified
list of every published specialist per benchmark (workers/nature-2026-11-27/specialist-lists/output/).
The older entry, median and strongest values of data/specialist_spectrum.csv stay available through
`spectrum()`, `levels()` and `best_of()` and reproduce the public site; the paper's figures use the
verified list.

Nothing here is simulated. Skill and position are recomputed from the scores and checked against the
columns of data/scores.csv by `self_check()`.
"""
from __future__ import annotations
import os

import ast
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

_utils = Path(os.environ.get("RAWSCI_FIGURE_UTILS", Path(__file__).resolve().parents[2] / "scripts/vendor"))
sys.path.insert(0, str(_utils))
sys.path.insert(0, str(_utils.parent))
from revision.metrics import effective_interval  # noqa: E402
from nature_figure_utils import RUST, BLUE, GOLD, SAGE, PLUM, GRAY, INK  # noqa: E402

CODE = Path(__file__).resolve().parent
FIGURES = CODE.parent
MS = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2]))
DATA = MS / "data"
OUT = FIGURES / "out"
PROVENANCE = FIGURES / "provenance"
NOTES = FIGURES / "notes"
EXP = (Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1")))
SITE_BUILD = Path(os.environ.get("RAWSCI_SITE_CODE", MS / "site/build_site.py"))

# ---------------------------------------------------------------------------------------------------
# Paper-wide hue key. One hue, one meaning, in every figure and in the Figure 1 schematic.
#   RUST  = Claude models          BLUE = GPT models          SAGE = Gemini models
#   GRAY and ink = published specialist models and trivial baselines
#   GOLD  = the raw record (and the record classes: pale = sparse or symbolic, dark = dense)
#   PLUM  = outcome of a language model against the published specialists (darker = further above)
# ---------------------------------------------------------------------------------------------------
ROLE = {
    # the seven frontier models
    "claude-fable-5-2": RUST["400"],
    "claude-opus-5-5": RUST["300"],
    "gpt-6.2-astra": BLUE["400"],
    "gpt-6.2-sol": BLUE["300"],
    "gemini-4-neon": SAGE["400"],
    "gemini-4-hydrogen": SAGE["300"],
    "gemini-3.8-flash": SAGE["200"],
    # developers (for a family mark, a line or a legend swatch)
    "Claude": RUST["300"], "GPT": BLUE["300"], "Gemini": SAGE["300"],
    # published specialists and baselines
    "specialist-strongest": INK,
    "specialist-median": GRAY["400"],
    "specialist-entry": GRAY["300"],
    "specialist-range": GRAY["200"],
    "baseline": GRAY["300"],
    # the record
    "record": GOLD["300"],
    "record-pale": GOLD["100"],
    "record-dark": GOLD["400"],
    "record-removed": GRAY["200"],
    "sparse": GOLD["200"],          # sparse, discrete or symbolic records
    "dense": GOLD["400"],           # dense waveforms and images
    # outcome against the published specialists, best first (see outcome_level)
    "clear_sota": PLUM["500"],      # above the strongest specialist and the interval excludes its score
    "beats_sota": PLUM["400"],      # point estimate at or above the strongest specialist
    "matches_sota": PLUM["300"],    # point estimate below it, interval reaches it
    "beats_median": PLUM["200"],    # at or above the median specialist of the published list
    "beats_entry": PLUM["100"],     # at or above the entry specialist of the published list
    "below_entry": GRAY["200"],     # below the entry specialist
    "below_strongest": GRAY["100"],  # below the strongest specialist, no published list to place it in
}
# Five levels as the public site and data/specialist_spectrum_summary.csv count them.
TIER_ORDER = ["beats_sota", "matches_sota", "beats_median", "beats_entry", "below_entry"]
# The same scale with the strict level split off the top and the no-list level added, for figures.
LEVEL_ORDER = ["clear_sota", "beats_sota", "matches_sota", "beats_median", "beats_entry", "below_entry",
               "below_strongest"]
TIER_LABEL = {
    "clear_sota": "Above the strongest specialist, interval excludes its score",
    "beats_sota": "Above the strongest specialist",
    "matches_sota": "Interval reaches the strongest specialist",
    "beats_median": "Above the median specialist",
    "beats_entry": "Above the entry specialist",
    "below_entry": "Below the entry specialist",
    "below_strongest": "Below the strongest specialist, no published list",
}

# Earlier generations take a lighter shade of the developer's hue, oldest lightest.
GENERATION_SHADE = {
    "claude-opus-4-5": RUST["100"], "claude-opus-4-6": RUST["100"], "claude-opus-4-7": RUST["200"],
    "claude-opus-4-8": RUST["200"], "claude-opus-5": RUST["300"],
    "gpt-5.6-sol": BLUE["100"], "gpt-6-sol": BLUE["200"], "gpt-6.1-sol": BLUE["200"],
}

FRONTIER = ["claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-astra", "gpt-6.2-sol",
            "gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash"]
# The three models that also answered every prompt with the record removed.
WITH_REMOVED = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
CLAUDE_LINE = ["claude-opus-4-5", "claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-opus-5-5"]
GPT_LINE = ["gpt-5.6-sol", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.2-sol"]

MODEL_LABEL = {
    "claude-fable-5-2": "Claude Fable 5.2", "claude-opus-5-5": "Claude Opus 5.5",
    "gpt-6.2-astra": "GPT-6.2 Astra", "gpt-6.2-sol": "GPT-6.2 Sol",
    "gemini-4-neon": "Gemini 4 Neon", "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "claude-opus-5": "Claude Opus 5", "claude-opus-4-8": "Claude Opus 4.8",
    "claude-opus-4-7": "Claude Opus 4.7", "claude-opus-4-6": "Claude Opus 4.6",
    "claude-opus-4-5": "Claude Opus 4.5",
    "gpt-6.1-sol": "GPT-6.1 Sol", "gpt-6-sol": "GPT-6 Sol", "gpt-5.6-sol": "GPT-5.6 Sol",
}
MODEL_SHORT = {
    "claude-fable-5-2": "Fable 5.2", "claude-opus-5-5": "Opus 5.5", "gpt-6.2-astra": "6.2 Astra",
    "gpt-6.2-sol": "6.2 Sol", "gemini-4-neon": "4 Neon", "gemini-4-hydrogen": "4 Hydrogen",
    "gemini-3.8-flash": "3.8 Flash", "claude-opus-5": "Opus 5", "claude-opus-4-8": "Opus 4.8",
    "claude-opus-4-7": "Opus 4.7", "claude-opus-4-6": "Opus 4.6", "claude-opus-4-5": "Opus 4.5",
    "gpt-6.1-sol": "6.1 Sol", "gpt-6-sol": "6 Sol", "gpt-5.6-sol": "5.6 Sol",
}
# One marker per developer; filled and open or size separate the models of a developer.
MODEL_MARKER = {
    "claude-fable-5-2": "o", "claude-opus-5-5": "o", "gpt-6.2-astra": "s", "gpt-6.2-sol": "s",
    "gemini-4-neon": "D", "gemini-4-hydrogen": "D", "gemini-3.8-flash": "D",
}


def developer(model: str) -> str:
    return "Claude" if model.startswith("claude") else "GPT" if model.startswith("gpt") else "Gemini"


DOMAINS = ["Sequences", "Molecules and materials", "Cells and omics", "Signals and images",
           "Health records and society", "Earth, space and physical systems"]
DOMAIN_SHORT = {"Sequences": "Sequences", "Molecules and materials": "Molecules and materials",
                "Cells and omics": "Cells", "Signals and images": "Signals and images",
                "Health records and society": "Health", "Earth, space and physical systems": "Earth and space"}

# Display names: the measured thing first, the dataset in the legend or the Extended Data table.
NAMES = {
    "w8-proteingym-substitutions": "Mutation effects", "w9-proteingym-clinical": "Clinical variants",
    "w5-protein-stability": "Unfolding free energy", "w4-tu-next-residue": "Next amino acid",
    "care-enzyme-class": "Enzyme class", "w8-cafa3-mfo-nk": "Protein function terms",
    "w6-tape": "Secondary structure", "w8-bernett-human-ppi": "Protein interactions",
    "w8-flip-meltome-mixed": "Melting temperature", "w6-peer": "GFP fluorescence",
    "w8-archiveii-full": "RNA structure", "w6-eternabench": "RNA chemical mapping",
    "w8-deepstarr-dev": "Enhancer activity", "genomic-benchmarks-mouse-enhancers": "Mouse enhancers",
    "w6-gue": "Core promoters", "w8-jarvis-dft": "Formation energy",
    "matbench-bulk-modulus": "Bulk modulus", "matbench-discovery-stability": "Crystal stability",
    "w5-protein-proteinshake": "Enzyme class from structure", "w6-nmrarena": "NMR structure elucidation",
    "w3-massspecgym": "Molecule from MS/MS", "w8-nine-species-yeast": "Peptide from MS/MS",
    "w6-rxnmapper-v2": "Reaction atom mapping", "w8-uspto-50k": "Retrosynthesis",
    "w8-uspto-mit": "Reaction products", "w6-tdc-caco2": "Caco-2 permeability",
    "w9-tdc-lipophilicity": "Lipophilicity", "w6-moleculeace-ar": "Activity cliffs",
    "w6-scgpt-hpancreas": "Pancreas cell types", "w8-scgpt-ms": "Brain cell types",
    "w8-scgpt-myeloid": "Myeloid cell types", "w9-medmnist-blood": "Blood cell images",
    "w6-ptb-xl": "12-lead ECG", "w6-neuro-sleep-edf20": "Sleep EEG",
    "w8-bci-iv-2a": "22-channel EEG", "w5-neuro-bci2b": "3-channel EEG",
    "w10-abide-fmri-asd": "Brain connectivity (fMRI)", "w10-brain-tumor-mri": "Brain tumour MRI",
    "w10-bonn-epilepsy-eeg": "Epilepsy EEG", "w8-uci-har": "Motion sensors",
    "w3-pathmnist": "Histology images", "w8-isic2018-task3": "Dermoscopy",
    "w9-medmnist-organa": "Abdominal CT", "w8-physionet-2012-mortality": "ICU mortality",
    "monash-m1-yearly": "Annual series", "w9-medmnist-pneumonia": "Chest X-ray",
    "w9-tdc-ames": "Mutagenicity", "w9-tdc-herg": "hERG block",
    "g4-german-covid-nowcast": "COVID-19 nowcast", "w6-flusight": "Influenza forecast",
    "w3-geo-bench-bigearthnet": "Land cover", "w8-geobench-eurosat-rgb": "Land use",
    "w8-galaxy10-decals": "Galaxy morphology", "w3-stargazer-easy": "Stellar radial velocity",
    # post-cutoff controls
    "w4-neon-prospective": "Water temperature", "w7-protein-post-contacts": "Protein contacts",
}

REGIME_LABEL = {"zero_entity": "No named entity", "domain_rules": "Domain rules",
                "literature": "Named entities"}
CHANNEL_LABEL = {"sparse": "Sparse or symbolic", "dense": "Dense waveform or image"}


@lru_cache(maxsize=None)
def _site_constants() -> dict:
    """DENSE_TASKS and TASK_REGIME exactly as the public site defines them."""
    tree = ast.parse(SITE_BUILD.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("DENSE_TASKS", "TASK_REGIME"):
                out[node.targets[0].id] = ast.literal_eval(node.value)
    if set(out) != {"DENSE_TASKS", "TASK_REGIME"}:
        raise RuntimeError(f"benchmark classes not found in {SITE_BUILD}")
    return out


def channel_class(test: str) -> str:
    return "dense" if test in _site_constants()["DENSE_TASKS"] else "sparse"


def regime(test: str) -> str:
    return _site_constants()["TASK_REGIME"][test]


@lru_cache(maxsize=None)
def table(name: str) -> pd.DataFrame:
    """A table of ../../data as a DataFrame (a copy is returned so callers may edit it)."""
    path = DATA / name
    if not path.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
    return pd.read_csv(path)


def tests() -> pd.DataFrame:
    """The 54 main benchmarks with class columns, in display order (domain, then name)."""
    t = table("tests.csv").copy()
    t["name"] = t["test"].map(NAMES)
    if t["name"].isna().any():
        raise KeyError(f"no display name for {t.loc[t['name'].isna(), 'test'].tolist()}")
    t["channel_class"] = t["test"].map(channel_class)
    t["regime"] = t["test"].map(regime)
    t["domain"] = pd.Categorical(t["domain"], DOMAINS, ordered=True)
    return t.sort_values(["domain", "name"]).reset_index(drop=True)


def best_value(direction: str) -> float:
    return 1.0 if direction == "higher" else 0.0


def skill(test_row, value):
    """(value - baseline) / (best possible - baseline): 0 at the trivial baseline, 1 at a perfect score."""
    if value is None or pd.isna(value):
        return float("nan")
    floor = float(test_row["floor"])
    return (float(value) - floor) / (best_value(test_row["direction"]) - floor)


def position(test_row, value):
    """(value - baseline) / (strongest specialist - baseline): 1 at the strongest published specialist."""
    if value is None or pd.isna(value):
        return float("nan")
    floor = float(test_row["floor"])
    return (float(value) - floor) / (float(test_row["specialist"]) - floor)


def scores(condition: str = "record", models=None) -> pd.DataFrame:
    s = table("scores.csv")
    s = s[s["condition"] == condition]
    if models is not None:
        s = s[s["model"].isin(models)]
    return s.copy()


def spectrum() -> pd.DataFrame:
    """Entry, median and strongest published specialist per benchmark, with their skill."""
    sp = table("specialist_spectrum.csv").merge(table("tests.csv")[["test", "floor", "direction", "specialist"]],
                                                on="test", how="left")
    for tier in ("entry", "median", "sota"):
        sp[f"{tier}_skill"] = [skill(r, r[f"{tier}_score"]) for _, r in sp.iterrows()]
    return sp


PUBLISHED = MS / "benchmarks/specialists" / "published_specialists.csv"
PROTOCOL = MS / "benchmarks/specialists" / "benchmark_protocol.csv"


@lru_cache(maxsize=None)
def _published() -> pd.DataFrame:
    if not PUBLISHED.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {PUBLISHED}")
    d = pd.read_csv(PUBLISHED)
    d["included"] = d["included"].astype(str).str.lower().isin(["true", "1", "yes"])
    d["score"] = pd.to_numeric(d["score"], errors="coerce")
    return d


def published(included_only: bool = True) -> pd.DataFrame:
    """Every published specialist score per benchmark (verified list, one row per benchmark and model).

    Columns: test, model, score, kind, included, source_url, locator, and skill (0 at the trivial
    baseline, 1 at the best possible value). Benchmarks without a published list have no row.
    """
    d = _published().copy()
    if included_only:
        d = d[d["included"] & d["score"].notna()]
        # condition 2 of the eligibility rule: specialists evaluated under another protocol are not compared
        other = set(protocol().query("protocol == 'different protocol'")["test"])
        d = d[~d["test"].isin(other)]
    t = table("tests.csv").set_index("test")
    d = d[d["test"].isin(t.index)].copy()
    d["skill"] = [skill(t.loc[r["test"]], r["score"]) for _, r in d.iterrows()]
    return d.reset_index(drop=True)


def protocol() -> pd.DataFrame:
    """Per benchmark: number of published specialists, their weakest, median and best score, and how
    their evaluation relates to the sampled units (same split, same units, different protocol)."""
    if not PROTOCOL.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {PROTOCOL}")
    return pd.read_csv(PROTOCOL)


def outranked(test: str, value, direction: str | None = None, *, pub=None):
    """(number of published specialists that `value` equals or betters, number published) for a benchmark."""
    if pub is None:
        pub = published()
    sc = pub.loc[pub["test"] == test, "score"].to_numpy(float)
    if len(sc) == 0 or value is None or pd.isna(value):
        return (float("nan"), 0)
    if direction is None:
        direction = table("tests.csv").set_index("test").loc[test, "direction"]
    n = int((float(value) >= sc).sum()) if direction == "higher" else int((float(value) <= sc).sum())
    return (n, len(sc))


def standing(models=None) -> pd.DataFrame:
    """One row per model and benchmark: record score, the number of published specialists it equals or
    betters (`n_outranked`), the number published (`n_published`) and their ratio (`share`).
    The interval columns `share_lo` and `share_hi` apply the same count to the ends of the score's
    95% interval (unfavourable end first), using exact limits for collapsed proportions."""
    t = table("tests.csv").set_index("test")
    s = scores("record", models if models is not None else FRONTIER)
    s = s[s["test"].isin(t.index)].copy()
    pub = published()
    rows = []
    for _, r in s.iterrows():
        d = t.loc[r["test"], "direction"]
        n, m = outranked(r["test"], r["score"], d, pub=pub)
        limits = effective_interval(r["lo"], r["hi"], r.get("exact_lo"), r.get("exact_hi"))
        lo_end, hi_end = limits if d == "higher" else limits[::-1]
        a = outranked(r["test"], lo_end, d, pub=pub)[0] if pd.notna(lo_end) else float("nan")
        b = outranked(r["test"], hi_end, d, pub=pub)[0] if pd.notna(hi_end) else float("nan")
        if m and str(r.get("standing_eligible")).lower() == "false":
            # Missing or malformed sequences keep their native score but earn no tie credit.
            n = 0
            if lo_end is not None:
                a = b = 0
        rows.append((n, m, n / m if m else float("nan"), a / m if m else float("nan"), b / m if m else float("nan")))
    s[["n_outranked", "n_published", "share", "share_lo", "share_hi"]] = rows
    s["channel_class"] = s["test"].map(channel_class)
    s["regime"] = s["test"].map(regime)
    return s


def _num(x):
    return None if x is None or (isinstance(x, float) and pd.isna(x)) or x == "" else float(x)


def outcome_level(test_row, score, lo=None, hi=None, entry=None, median=None, strict: bool = False) -> str:
    """Level of one model score against the published specialists of its benchmark.

    The rule of spectrum_tier() in site/build_site.py, which produced data/specialist_spectrum.csv and its
    summary: the point estimate against the strongest specialist, then the bootstrap interval against it,
    then the median specialist, then the entry specialist. `test_row` needs direction and specialist;
    `entry` and `median` are the scores of the published list (None when the benchmark has no list).
    With strict=True the top level is split: "clear_sota" when the interval excludes the strongest
    specialist's score in the model's favour, and a benchmark without a published list returns
    "below_strongest" instead of "below_entry".
    """
    higher = test_row["direction"] == "higher"
    val, sota = float(score), float(test_row["specialist"])
    lo, hi, entry, median = _num(lo), _num(hi), _num(entry), _num(median)

    def beats(target):
        return val >= target if higher else val <= target

    if beats(sota):
        if strict and lo is not None and hi is not None and (lo > sota if higher else hi < sota):
            return "clear_sota"
        return "beats_sota"
    if lo is not None and hi is not None and (hi >= sota if higher else lo <= sota):
        return "matches_sota"
    if median is not None and beats(median):
        return "beats_median"
    if entry is not None and beats(entry):
        return "beats_entry"
    if strict and entry is None and median is None:
        return "below_strongest"
    return "below_entry"


def levels(models=None, strict: bool = False) -> pd.DataFrame:
    """One row per model and benchmark with the record score and its outcome level."""
    t = table("tests.csv").set_index("test")
    sp = table("specialist_spectrum.csv").set_index("test")
    s = scores("record", models if models is not None else FRONTIER)
    s = s[s["test"].isin(t.index)].copy()
    out = []
    for _, r in s.iterrows():
        row = t.loc[r["test"]]
        e = sp.loc[r["test"], "entry_score"] if r["test"] in sp.index else None
        m = sp.loc[r["test"], "median_score"] if r["test"] in sp.index else None
        lo, hi = effective_interval(r["lo"], r["hi"], r.get("exact_lo"), r.get("exact_hi"))
        if str(r.get("standing_eligible")).lower() == "false":
            out.append("below_entry")
        else:
            out.append(outcome_level(row, r["score"], lo, hi, e, m, strict=strict))
    s["level"] = out
    s["has_list"] = s["test"].isin(sp.index)
    return s


def best_of(models=None) -> pd.DataFrame:
    """The best record score per benchmark among `models` (default: the seven frontier models).

    Ties go to the earlier model in the order of data/client_budgets.csv, as the stored summary does.
    """
    t = table("tests.csv").set_index("test")
    order = list(table("client_budgets.csv")["model"])
    s = scores("record", models if models is not None else FRONTIER)
    s = s[s["test"].isin(t.index)].copy()
    s["_rank"] = s["model"].map({m: i for i, m in enumerate(order)}).fillna(99)
    s["_good"] = [r["score"] if t.loc[r["test"], "direction"] == "higher" else -r["score"] for _, r in s.iterrows()]
    s = s.sort_values(["test", "_good", "_rank"], ascending=[True, False, True])
    return s.drop_duplicates("test", ignore_index=True).drop(columns=["_rank", "_good"])


def self_check() -> None:
    """Stop if the helper functions do not reproduce the stored skill and position columns."""
    t = table("tests.csv").set_index("test")
    s = scores("record")
    s = s[s["test"].isin(t.index)]
    for _, r in s.iterrows():
        row = t.loc[r["test"]]
        for col, fn in (("skill", skill), ("position", position)):
            if pd.notna(r[col]):
                got = fn(row, r["score"])
                if abs(got - float(r[col])) > 2e-3:
                    raise AssertionError(f"{col} mismatch for {r['test']} {r['model']}: {got} vs {r[col]}")
    if len(tests()) != 54:
        raise AssertionError(f"expected 54 main benchmarks, found {len(tests())}")
    dense = sum(channel_class(x) == "dense" for x in t.index)
    if dense != 15:
        raise AssertionError(f"expected 15 dense benchmarks, found {dense}")
    # outcome levels must reproduce data/specialist_spectrum_summary.csv for every model and for best of seven
    summ = table("specialist_spectrum_summary.csv").set_index("model")
    lv = levels()
    lv = lv[lv["has_list"]]
    for model in FRONTIER:
        counts = lv[lv["model"] == model]["level"].value_counts()
        for tier in TIER_ORDER:
            if int(counts.get(tier, 0)) != int(summ.loc[model, tier]):
                raise AssertionError(f"{model} {tier}: {counts.get(tier, 0)} vs {summ.loc[model, tier]}")
    sp = table("specialist_spectrum.csv").set_index("test")
    b = best_of()
    b = b[b["test"].isin(sp.index)]
    got = pd.Series([outcome_level(t.loc[r["test"]], r["score"], r["lo"], r["hi"], sp.loc[r["test"], "entry_score"],
                                   sp.loc[r["test"], "median_score"]) for _, r in b.iterrows()]).value_counts()
    for tier in TIER_ORDER:
        if int(got.get(tier, 0)) != int(summ.loc["best_of_7", tier]):
            raise AssertionError(f"best of seven {tier}: {got.get(tier, 0)} vs {summ.loc['best_of_7', tier]}")


if __name__ == "__main__":
    self_check()
    tt = tests()
    print(tt.groupby("domain", observed=True).size().to_string())
    print(tt.groupby(["regime", "channel_class"]).size().to_string())
    print("self-check passed:", len(tt), "benchmarks")
