"""RawSci-Bench Figure 5: dense records and how the gap moves.

Eight panels on a hand-set millimetre grid (183 mm wide). Pale gold marks a sparse or symbolic
record and dark gold a dense waveform or image in every panel; rust, blue and sage with a circle,
a square and a diamond mark the Claude, GPT and Gemini models; grey lines are published specialists;
plum is the standing of a model among the published specialists.

Sources (read only; nothing is simulated, interpolated or typed in)
  a  native vector inset. The three records are the first unit (u001) of the sparse benchmark with
     the shortest record (w9-tdc-ames), of the first waveform benchmark in the order of the paper
     (w6-ptb-xl) and of the first image benchmark (w9-medmnist-blood), parsed from
     EXP/conversions/<id>/prompts.jsonl and attachments/.
  b  rawsci_common.standing() (data/scores.csv and the verified list of published specialists):
     the share of published specialists that the best of the seven models equals or betters, one
     mark per benchmark (54), by knowledge class and record class. Counts checked against
     data/paper_numbers.json.
  c  the same share for each model singly, counted at four levels by record class; checked against
     data/paper_numbers.json (standing_by_class).
  d  the 15 dense benchmarks, waveforms then images, each group in the order of the paper: record of
     unit u001 at its stored size (11 drawn; four are not drawn under their licences), every published
     specialist of the benchmark (rawsci_common.published(); one dash each, lists over 30 as a
     histogram) and the seven models with their bootstrap intervals (data/scores.csv) in skill units.
  e  median record length of each of the 45 text benchmarks (record prompt minus the prompt with
     the record removed, EXP/conversions/<id>/prompts.jsonl; checked against section 8 of
     workers/nature-2026-11-27/data_inventory.md) against the share of panel b.
  f  longer side of the attached image (read from the attachment of unit u001; checked against the
     same inventory table) as categorical slots, against the skill of the four models that take images,
     with the share of panel b as a tile per benchmark in the level colours of c.
  g  data/scores.csv (record rows of the Claude Opus and GPT Sol lines on their 14 shared
     benchmarks); medians checked against data/paper_numbers.json; paired verdicts of every drawn step
     and of first to last: data/pairs_strict.csv where stored, figures/provenance/fig5_generation_pairs.csv
     (written by fig5_generation_pairs.py with EXP/compare_pairs.py) for the consecutive steps.
  h  per-call seconds and output tokens of EXP/conversions/<id>/runs/<model>/predictions.jsonl
     (record view); medians per model checked against data/client_budgets.csv; quartile bars over the
     model's record calls (x) and benchmarks (skill).

Every plotted number is written to figures/provenance/fig5_values.csv.
The comparison of prompts with and without eight worked examples (4 benchmarks) is kept out of the
main figure: ed_examples() writes figures/out/ed_examples.pdf and .png.

Run: MPLBACKEND=Agg /opt/homebrew/bin/python3 -I figures/code/fig5.py
     DRAFT=1 skips the gate and writes out/fig5_draft.png (ED=1 also drafts the Extended Data file);
     FIG5_NO_TINT=<png> writes the figure with the pale gold block of panel a drawn white, for the
     density measurement without tints.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rawsci_common as R  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402
from PIL import Image  # noqa: E402

from nature_figure_utils import (  # noqa: E402
    retro_style, save_figure, figure_preflight, allow_dead_margin, allow_device, mark_pictorial,
    GRAY, GOLD, PLUM, RUST, BLUE, SAGE, INK, TYPE, LABEL_PROPS,
)

csv.field_size_limit(10 ** 9)
retro_style()
FS = TYPE["tick"]                      # 7 pt for every label; panel letters keep the house size
FS_IN = TYPE["annotation"]             # 6 pt, only for a value inside a mark or cell
plt.rcParams.update({"axes.labelsize": FS, "axes.labelpad": 2.2, "xtick.major.pad": 2.0,
                     "ytick.major.pad": 2.0, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
                     "hatch.linewidth": 0.45})
MM = 1 / 25.4
MINUS = "−"
TIMES = "×"
EXP = R.EXP
CONV = EXP / "conversions"
_spec = importlib.util.spec_from_file_location("rb", Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)
INVENTORY = R.MS / "workers" / "nature-2026-11-27" / "data_inventory.md"
NUMBERS = R.DATA / "paper_numbers.json"
M7 = list(R.FRONTIER)
HUE = {m: R.ROLE[m] for m in M7}
HUE.update(R.GENERATION_SHADE)
MARK = dict(R.MODEL_MARKER)
MS_SCALE = {"o": 1.0, "s": 0.9, "D": 0.8}
SPARSE, DENSE = R.ROLE["sparse"], R.ROLE["dense"]
CLASS_HUE = {"sparse": SPARSE, "dense": DENSE}
SPECIALIST = GRAY["300"]
LEVELS = ["all", "half", "one", "none"]
# none takes the paper-wide null grey (ROLE["below_entry"]); the segments of c are exclusive, so the key
# names share bins rather than the cumulative counts of panel b's header
LEVEL_HUE = {"all": PLUM["500"], "half": PLUM["300"], "one": PLUM["100"], "none": R.ROLE["below_entry"]}
LEVEL_LABEL = {"all": "1", "half": "0.5 to <1", "one": ">0 to <0.5", "none": "0"}
THIN = " "
GEN_PAIRS_FILE = R.PROVENANCE / "fig5_generation_pairs.csv"      # written by fig5_generation_pairs.py
LEVEL_KEY = {"all": "outranks_all", "half": "outranks_half_or_more", "one": "outranks_at_least_one",
             "none": "outranks_none"}
DRAFT = bool(os.environ.get("DRAFT"))
NO_TINT = os.environ.get("FIG5_NO_TINT")        # a PNG path: the figure with its one tinted block drawn white


# ---------------------------------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------------------------------
def need(path: Path) -> Path:
    if not Path(path).exists():
        raise SystemExit(f"Cannot proceed - required data file not found: {path}")
    return Path(path)


def read_json(path: Path):
    try:
        return json.loads(need(path).read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot proceed - could not read {path}: {exc}")


def read_jsonl(path: Path):
    try:
        return [json.loads(line) for line in need(path).read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot proceed - could not read {path}: {exc}")


def check_close(a, b, what, tol=6e-4):
    if a is None or b is None or abs(float(a) - float(b)) > tol:
        raise AssertionError(f"cross-check failed for {what}: {a} vs {b}")


def check_equal(a, b, what):
    if a != b:
        raise AssertionError(f"cross-check failed for {what}: {a} vs {b}")


def rel(path) -> str:
    """Path relative to the manuscript folder or to the experiment folder, for the provenance file."""
    p = str(path)
    for root, tag in ((str(R.MS) + "/", ""), (str(EXP) + "/", "EXP/")):
        if p.startswith(root):
            return tag + p[len(root):]
    return p


class Provenance:
    COLUMNS = ["panel", "benchmark", "model", "quantity", "value", "lo", "hi", "source_file"]

    def __init__(self):
        self.rows = []

    def add(self, panel, benchmark, model, quantity, value, lo=None, hi=None, source=""):
        self.rows.append(dict(panel=panel, benchmark=benchmark, model=model, quantity=quantity,
                              value=value, lo=lo, hi=hi, source_file=source))
        return value

    def write(self, path: Path):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=self.COLUMNS)
                w.writeheader()
                for r in self.rows:
                    w.writerow({k: ("" if r[k] is None or (isinstance(r[k], float) and np.isnan(r[k])) else r[k])
                                for k in self.COLUMNS})
        except OSError as exc:
            raise SystemExit(f"could not write provenance file {path}: {exc}")
        return path


PROV = Provenance()
SRC_SCORES = "data/scores.csv"
SRC_PUB = rel(R.PUBLISHED)
SRC_STAND = f"{SRC_SCORES}; {SRC_PUB}"


def fmt_int(v) -> str:
    return f"{int(round(v)):,}"


def fmt_tick(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s.replace("-", MINUS)


# ---------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------
R.self_check()
T = R.tests().set_index("test")                 # 54 benchmarks in the order of the paper
ORDER = list(T.index)
ST = R.standing()                               # one row per model and benchmark
PUB = R.published()                             # every published specialist score
PROTO = R.protocol().set_index("test")
N = read_json(NUMBERS)
check_equal(len(ORDER), 54, "number of benchmarks")
check_equal(len(PUB), N["published"]["specialist_scores"], "published specialist scores")
check_equal(int(PUB["test"].nunique()), N["published"]["benchmarks_with_list"], "benchmarks with a list")
for _, r in ST.iterrows():                      # skill of the shared module against the stored column
    check_close(R.skill(T.loc[r["test"]], r["score"]), r["skill"], f"skill of {r['model']} on {r['test']}", tol=2e-3)


def interval_skill(row):
    """The ends of a score's bootstrap interval in skill units (low, high), or (None, None)."""
    if pd.isna(row["lo"]) or pd.isna(row["hi"]):
        return None, None
    a, b = R.skill(T.loc[row["test"]], row["lo"]), R.skill(T.loc[row["test"]], row["hi"])
    return min(a, b), max(a, b)


def best_rows(st: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark, the model row with the best score (ties to the order of R.FRONTIER), the rule of
    analysis/paper_numbers.py."""
    order = {m: i for i, m in enumerate(M7)}
    s = st.copy()
    s["_good"] = [r["score"] if T.loc[r["test"], "direction"] == "higher" else -r["score"] for _, r in s.iterrows()]
    s["_rank"] = s["model"].map(order)
    s = s.sort_values(["test", "_good", "_rank"], ascending=[True, False, True])
    return s.groupby("test", as_index=False).first().drop(columns=["_good", "_rank"]).set_index("test").loc[ORDER]


BEST = best_rows(ST)
check_equal(len(BEST), 54, "benchmarks with a best model")


def level_of(share) -> str:
    return "all" if share == 1 else "half" if share >= 0.5 else "one" if share > 0 else "none"


def level_counts(rows: pd.DataFrame) -> dict:
    """Counts as analysis/paper_numbers.py prints them: the four levels are cumulative except `none`."""
    rows = rows[rows["n_published"] > 0]
    return {"benchmarks_with_list": int(len(rows)), "outranks_all": int((rows["share"] == 1).sum()),
            "outranks_half_or_more": int((rows["share"] >= 0.5).sum()),
            "outranks_at_least_one": int((rows["share"] > 0).sum()), "outranks_none": int((rows["share"] == 0).sum())}


for cls in ("sparse", "dense"):                 # best of seven by record class
    got, want = level_counts(BEST[BEST["channel_class"] == cls]), N["standing_by_class"][f"best_of_seven/{cls}"]
    for k in got:
        check_equal(got[k], want[k], f"best of seven, {cls}, {k}")
    check_close(BEST[(BEST["channel_class"] == cls) & (BEST["n_published"] > 0)]["share"].median(), want["median_share"],
                f"median share, {cls}", tol=6e-4)
for reg in ("literature", "domain_rules", "zero_entity"):
    got, want = level_counts(BEST[BEST["regime"] == reg]), N["standing_by_class"][f"best_of_seven/{reg}"]
    for k in got:
        check_equal(got[k], want[k], f"best of seven, {reg}, {k}")
HALF = {cls: level_counts(BEST[BEST["channel_class"] == cls]) for cls in ("sparse", "dense")}
check_equal((HALF["sparse"]["outranks_half_or_more"], HALF["sparse"]["benchmarks_with_list"]), (20, 36),
            "sparse or symbolic records, at least half")
check_equal((HALF["dense"]["outranks_half_or_more"], HALF["dense"]["benchmarks_with_list"], HALF["dense"]["outranks_none"]),
            (0, 12, 10), "dense records, at least half and none")


# ---------------------------------------------------------------------------------------------------
# records: prompts, attachments, sizes
# ---------------------------------------------------------------------------------------------------
def prompt_rows(cid) -> list:
    return read_jsonl(CONV / cid / "prompts.jsonl")


def record_row(cid, unit="u001"):
    """The record-view prompt row of one unit, its lines, and the record body (between Context and Question)."""
    row = next(r for r in prompt_rows(cid) if r["view"] == "record" and r["item_id"] == unit)
    lines = row["prompt"].split("\n")
    q = next(i for i, l in enumerate(lines) if l.startswith("Question:"))
    return row, lines, lines[3:q]


_NUMLINE = re.compile(r"-?[\d.]+(e[+-]?\d+)?(,-?[\d.]+(e[+-]?\d+)?)+", re.I)


def series_blocks(body) -> dict:
    """Heading line followed by one comma-separated numeric line -> {heading: array}."""
    out = {}
    for name, vals in zip(body, body[1:]):
        if name.strip() and _NUMLINE.fullmatch(vals.strip()):
            out[name.strip()] = np.array(vals.strip().split(","), dtype=float)
    return out


def waveform(cid, unit="u001"):
    """Channel names and the channels by samples array of a waveform record, as the prompt gives it."""
    _, _, body = record_row(cid, unit)
    blocks = series_blocks(body)
    if not blocks:
        raise SystemExit(f"Cannot proceed - no numeric series found in the first prompt of {cid}")
    n = {len(v) for v in blocks.values()}
    check_equal(len(n), 1, f"equal channel lengths in {cid}")
    return list(blocks), np.vstack(list(blocks.values()))


def attachment(cid, unit="u001", which=0) -> Path:
    row, _, _ = record_row(cid, unit)
    att = row.get("attachments") or []
    if len(att) <= which:
        raise SystemExit(f"Cannot proceed - attachment {which} of {cid} {unit} not found")
    return need(CONV / cid / "attachments" / att[which]["path"])


def is_16bit(path: Path) -> bool:
    """Bit depth of a PNG from its header (byte 24 of the file); other formats are 8-bit here."""
    with Path(path).open("rb") as fh:
        head = fh.read(26)
    return head[:8] == b"\x89PNG\r\n\x1a\n" and head[24] == 16


def image_rgb(path: Path) -> np.ndarray:
    """An attachment as an 8-bit RGB array at its stored pixel size. A 16-bit file is stretched between
    its 2nd and 98th percentiles (one mapping for the three bands) for display."""
    if is_16bit(path):
        raw = np.asarray(mpimg.imread(str(path)), dtype=float)      # floats between 0 and 1
        if raw.ndim == 2:
            raw = np.dstack([raw] * 3)
        lo, hi = np.percentile(raw[..., :3], [2, 98])
        return (np.clip((raw[..., :3] - lo) / (hi - lo), 0, 1) * 255 + 0.5).astype(np.uint8)
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def upsample(a: np.ndarray, side_mm: float, dpi: int = 600) -> np.ndarray:
    """Nearest-neighbour enlargement by a whole factor so that the embedded raster has at least `dpi`
    at its final size and every stored pixel stays a sharp square."""
    k = max(1, math.ceil(side_mm / 25.4 * dpi / max(a.shape[0], a.shape[1])))
    return a.repeat(k, axis=0).repeat(k, axis=1)


def inventory_sizes() -> dict:
    """Section 8 of the data inventory: {benchmark: (record characters, (width, height) or None)}."""
    text = need(INVENTORY).read_text()
    start, end = text.index("## 8 Record size"), text.index("## 9 ")
    out = {}
    for line in text[start:end].splitlines():
        m = re.match(r"\| `([^`]+)` \|", line)
        if not m:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        chars = float(cells[3].replace(",", ""))
        dims = re.search(r"(\d+) by (\d+) px", cells[4])
        out[m.group(1)] = (chars, (int(dims.group(1)), int(dims.group(2))) if dims else None)
    return out


INV = inventory_sizes()
RECLEN = {}
for cid in ORDER:
    rec, meta = {}, {}
    for r in prompt_rows(cid):
        (rec if r["view"] == "record" else meta)[r["item_id"]] = len(r["prompt"])
    diffs = [rec[u] - meta[u] for u in rec if u in meta]
    check_equal(len(diffs), int(T.loc[cid, "units_sampled"]), f"units with both prompts in {cid}")
    RECLEN[cid] = statistics.median(diffs)
    check_close(RECLEN[cid], INV[cid][0], f"median record length of {cid}", tol=0.26)

DENSE_IDS = [c for c in ORDER if T.loc[c, "channel_class"] == "dense"]
IMAGE_IDS = [c for c in ORDER if T.loc[c, "channel"] == "image"]
TEXT_IDS = [c for c in ORDER if T.loc[c, "channel"] == "text"]
check_equal((len(DENSE_IDS), len(IMAGE_IDS), len(TEXT_IDS)), (15, 9, 45), "dense, image and text benchmarks")
# Licences of the cards (data_inventory.md section 4.5): no drawing of a record under no-derivatives or
# non-commercial terms. Their scores are plotted.
NOT_DRAWN = {"w8-bci-iv-2a": "CC BY-ND 4.0", "w5-neuro-bci2b": "CC BY-ND 4.0", "w8-isic2018-task3": "CC BY-NC 4.0",
             # CDLA-Permissive-1.0 allows redistribution but is not among the terms the brief lists as drawable
             # (CC BY, CC0, MIT, Apache, Open Data Commons); withheld until the licence is signed off
             "w3-geo-bench-bigearthnet": "CDLA-Permissive-1.0"}
# the land-cover prompt carries the 16-bit bands and an 8-bit contrast-adjusted view of the same pixels;
# the view is drawn
ATTACH_INDEX = {"w3-geo-bench-bigearthnet": 1}

RECORD = {}                                     # per dense benchmark: kind, size label, drawable data
for cid in DENSE_IDS:
    if T.loc[cid, "channel"] == "image":
        path = attachment(cid, which=ATTACH_INDEX.get(cid, 0))
        with Image.open(path) as im:
            w, h = im.size
        check_equal((w, h), INV[cid][1], f"pixel size of the first image of {cid}")
        RECORD[cid] = dict(kind="image", size=(w, h), label=f"{fmt_int(w)}{THIN}{TIMES}{THIN}{fmt_int(h)}", path=path,
                           side=max(w, h), sixteen=is_16bit(path))
    else:
        names, arr = waveform(cid)
        RECORD[cid] = dict(kind="waveform", size=arr.shape, label=f"{arr.shape[0]}{THIN}{TIMES}{THIN}{fmt_int(arr.shape[1])}",
                           names=names, data=arr, path=CONV / cid / "prompts.jsonl")
    RECORD[cid]["drawn"] = cid not in NOT_DRAWN

# ---------------------------------------------------------------------------------------------------
# time and tokens per call (record view), per model and benchmark
# ---------------------------------------------------------------------------------------------------
BUDGET_ROWS, CALLS = [], {m: {"seconds": [], "tokens": []} for m in M7}
for cid in ORDER:
    for m in M7:
        p = CONV / cid / "runs" / m / "predictions.jsonl"
        if not p.exists():
            continue
        rows = [r for r in rb.read_predictions(p.parent) if r["view"] == "record"]
        secs = [r["seconds"] for r in rows]
        toks = [(r.get("usage") or {}).get("output_tokens") for r in rows]
        toks = [v for v in toks if v is not None]
        if not secs or not toks:
            continue
        BUDGET_ROWS.append(dict(test=cid, model=m, seconds=statistics.median(secs), tokens=statistics.median(toks),
                                calls=len(secs)))
        CALLS[m]["seconds"] += secs
        CALLS[m]["tokens"] += toks
BUDGET = pd.DataFrame(BUDGET_ROWS).merge(ST[["test", "model", "skill"]], on=["test", "model"], how="inner")
check_equal(len(BUDGET), len(ST), "model and benchmark pairs with a budget")
CB = R.table("client_budgets.csv").set_index("model")
MODEL_MEDIAN = {}
for m in M7:
    check_equal(len(CALLS[m]["seconds"]), int(CB.loc[m, "record_calls"]), f"record calls of {m}")
    check_close(round(statistics.median(CALLS[m]["seconds"]), 1), CB.loc[m, "median_seconds"], f"median seconds of {m}", tol=0.051)
    check_close(statistics.median(CALLS[m]["tokens"]), CB.loc[m, "median_output_tokens"], f"median output tokens of {m}", tol=1e-6)
    sk = float(ST[ST["model"] == m]["skill"].median())
    check_close(sk, N["above_baseline"][m]["median_skill"], f"median skill of {m}", tol=6e-4)
    MODEL_MEDIAN[m] = dict(seconds=statistics.median(CALLS[m]["seconds"]), tokens=statistics.median(CALLS[m]["tokens"]), skill=sk)

# ---------------------------------------------------------------------------------------------------
# generations
# ---------------------------------------------------------------------------------------------------
SC = R.table("scores.csv")
SC = SC[(SC["condition"] == "record") & SC["test"].isin(ORDER)]
PAIRS = R.table("pairs_strict.csv")
GEN_PAIRS = PAIRS[PAIRS["comparison"] == "generation"]
LINES = {"Claude": list(R.CLAUDE_LINE), "GPT": list(R.GPT_LINE)}
GEN = {}
for fam, line in LINES.items():
    piv = SC[SC["model"].isin(line)].pivot(index="test", columns="model", values="skill")[line]
    oldest = piv[line[0]].dropna().index
    piv = piv.loc[[c for c in ORDER if c in oldest]]
    check_equal(len(piv), 14, f"shared benchmarks of the {fam} line")
    common = piv.dropna()
    check_equal(len(common), N["generations"][fam]["shared_benchmarks"], f"benchmarks every {fam} generation took")
    med = common.median()
    for m in line:
        check_close(med[m], N["generations"][fam]["median_skill"][m], f"median skill of {m}", tol=6e-4)
    GEN[fam] = dict(line=line, skill=piv, median=med, n_common=len(common))
VERDICTS = ["better", "no difference", "worse", "n/a"]
STORED_STEPS = ["claude-opus-4-5 -> claude-opus-5", "claude-opus-5 -> claude-opus-5-5", "claude-opus-4-5 -> claude-opus-5-5",
                "gpt-5.6-sol -> gpt-6-sol", "gpt-6-sol -> gpt-6.2-sol", "gpt-5.6-sol -> gpt-6.2-sol"]
check_equal(sorted(GEN_PAIRS["pair"].unique()), sorted(STORED_STEPS), "stored generation steps")
# every drawn step of the two lines, then first to last; verdicts of the steps that are not stored were computed
# with EXP/compare_pairs.py by fig5_generation_pairs.py, which first reproduces all 82 stored rows exactly
STEPS = {fam: [f"{a} -> {b}" for a, b in zip(line, line[1:])] + [f"{line[0]} -> {line[-1]}"] for fam, line in LINES.items()}
GP = pd.read_csv(need(GEN_PAIRS_FILE))
for pair in STORED_STEPS:                       # the file's stored rows equal data/pairs_strict.csv
    a_ = GP[GP["pair"] == pair].set_index("test").sort_index()
    b_ = GEN_PAIRS[GEN_PAIRS["pair"] == pair].set_index("test").sort_index()
    check_equal(list(a_.index), list(b_.index), f"benchmarks of {pair} in {GEN_PAIRS_FILE.name}")
    for t_ in a_.index:
        check_close(a_.loc[t_, "diff_better_positive"], b_.loc[t_, "diff_better_positive"], f"difference of {pair} on {t_}", tol=1e-6)
        check_equal(str(a_.loc[t_, "verdict"]), str(b_.loc[t_, "verdict"]), f"verdict of {pair} on {t_}")
STEP_COUNTS, STEP_SRC = {}, {}
for fam in STEPS:
    for pair in STEPS[fam]:
        sub = GP[GP["pair"] == pair]
        check_equal(len(sub) > 0, True, f"paired verdicts of {pair}")
        counts = {v: int((sub["verdict"] == v).sum()) for v in VERDICTS[:3]}
        counts["n/a"] = int((sub["verdict"].isna() | (sub["verdict"] == "n/a")).sum())       # no interval
        check_equal(sum(counts.values()), len(sub), f"every verdict of {pair} counted")
        if pair in STORED_STEPS:
            want = N["generation_pairs"][pair]
            check_equal((counts["better"], counts["no difference"], counts["worse"], len(sub)),
                        (want["better"], want["no difference"], want["worse"], want["benchmarks"]), f"verdicts of {pair}")
            STEP_SRC[pair] = "data/pairs_strict.csv"
        else:
            STEP_SRC[pair] = rel(GEN_PAIRS_FILE)
        a, b = pair.split(" -> ")
        line_tests = set(SC.loc[SC["model"] == LINES[fam][0], "test"])   # the benchmarks of the oldest release
        both = SC[SC["model"].isin([a, b]) & SC["test"].isin(line_tests)].groupby("test")["model"].nunique()
        check_equal(len(sub), int((both == 2).sum()), f"benchmarks both models of {pair} took")
        STEP_COUNTS[pair] = counts

# ---------------------------------------------------------------------------------------------------
# canvas: millimetres from the top-left corner
# ---------------------------------------------------------------------------------------------------
W_MM, H_MM = 181.9, 168.3      # the saved page adds 0.5 mm on each side: 183 mm by at most 170 mm
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
AXD = {}


def AX(key, x, y, w, h):
    ax = fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
    AXD[key] = ax
    return ax


def MMAX(key, x, y, w, h):
    """A blank axes whose data coordinates are millimetres from its top-left corner."""
    ax = AX(key, x, y, w, h)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_axis_off()
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    mark_pictorial(ax)
    return ax


def LETTER(x, y, s):
    t = fig.text(x / W_MM, 1 - y / H_MM, s, **{**LABEL_PROPS, "va": "top"})
    t._ying_panel_letter = True
    return t


def frame(ax, xticks=None, yticks=None, xlim=None, ylim=None, xlabels=None, ylabels=None):
    """Floating spines that end on the outer ticks (the house frame, set by hand)."""
    if xticks is not None:
        ax.set_xticks(list(xticks))
        ax.set_xticklabels(xlabels if xlabels is not None else [fmt_tick(v) for v in xticks])
        ax.spines["bottom"].set_bounds(min(xticks), max(xticks))
    if yticks is not None:
        ax.set_yticks(list(yticks))
        ax.set_yticklabels(ylabels if ylabels is not None else [fmt_tick(v) for v in yticks])
        ax.spines["left"].set_bounds(min(yticks), max(yticks))
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    if xlabels is not None and any("$" in str(t) for t in xlabels):
        # a power of ten is taller than a plain number: set every label of the axis on one baseline
        for t in ax.get_xticklabels():
            t.set_verticalalignment("baseline")
        ax.tick_params(axis="x", pad=plt.rcParams["xtick.major.pad"] + 5.1)


def glyph(ax, x, y, model, ms=3.2, z=5, lw=0.3, hue=None, transform=None, alpha=1.0, edge=INK):
    """The mark of one model: its developer's hue and shape."""
    mk = MARK.get(model, "o" if model.startswith("claude") else "s")
    kw = dict(transform=transform) if transform is not None else {}
    return ax.plot([x], [y], ls="none", marker=mk, markersize=ms * MS_SCALE[mk],
                   markerfacecolor=hue or HUE[model], markeredgecolor=edge, markeredgewidth=lw, zorder=z,
                   clip_on=False, alpha=alpha, **kw)[0]


def guide(ax, x=None, y=None, lo=None, hi=None, z=0.6):
    kw = dict(color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=z, solid_capstyle="butt")
    if x is not None:
        ax.plot([x, x], [lo, hi], **kw)
    else:
        ax.plot([lo, hi], [y, y], **kw)


LAB = dict(fontsize=FS, color=INK)
_FP = {s: FontProperties(family=plt.rcParams["font.sans-serif"][0], size=s) for s in (FS, FS_IN)}


def text_mm(s, size=FS):
    """Width of a label in millimetres."""
    return TextPath((0, 0), s, prop=_FP[size]).get_extents().width / 72 * 25.4


def wrap_mm(s, width):
    """Greedy wrap of a name at spaces, and after a hyphen where a compound is too wide, so that no line
    is wider than `width` mm (a single word without a hyphen may be)."""
    lines, cur = [], ""
    for word in s.split(" "):
        trial = (cur + " " + word).strip()
        if cur and text_mm(trial) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
        if text_mm(cur) > width and "-" in cur and " " not in cur:   # a compound may break after its hyphen
            head, tail = cur.split("-", 1)
            lines.append(head + "-")
            cur = tail
    lines.append(cur)
    return "\n".join(lines)


def swarm(y_mm, d):
    """Horizontal offsets (mm) that keep marks at their exact heights `y_mm` at least `d` mm apart."""
    y_mm = np.asarray(y_mm, float)
    xs = np.zeros(len(y_mm))
    placed = []
    for i in np.argsort(y_mm, kind="stable"):
        y = y_mm[i]
        cand = [0.0]
        for px, py in placed:
            dy = abs(y - py)
            if dy < d:
                dx = math.sqrt(d * d - dy * dy)
                cand += [px - dx, px + dx]
        cand.sort(key=lambda c: (round(abs(c), 6), c))
        for c in cand:
            if all((c - px) ** 2 + (y - py) ** 2 >= d * d - 1e-9 for px, py in placed):
                xs[i] = c
                break
        placed.append((xs[i], y))
    return xs


def arrow(ax, p0, p1, lw=0.6, ms=4.2, color=INK, z=4):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                 zorder=z, clip_on=False))


def draw_image(ax, a, x, y, side, z=3):
    """An image at its stored pixels inside a `side` mm square (longer side fitted), with the record frame."""
    h, w = a.shape[:2]
    ww, hh = (side, side * h / w) if w >= h else (side * w / h, side)
    x0, y0 = x + (side - ww) / 2, y + (side - hh) / 2
    lim = ax.get_xlim(), ax.get_ylim()
    ax.imshow(upsample(a, side), extent=(x0, x0 + ww, y0 + hh, y0), interpolation="none", aspect="auto", zorder=z)
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.add_patch(Rectangle((x0, y0), ww, hh, facecolor="none", edgecolor=DENSE, lw=0.5, zorder=z + 1, clip_on=False))


def trace_paths(arr, groups=None):
    """Stacked traces of a channels by samples array in unit coordinates: x in 0..1, y in 0..1 from the
    top. One amplitude scale serves every channel of a group (default: all channels), so the relative
    size of the channels is the recorded one."""
    c, n = arr.shape
    groups = groups or [list(range(c))]
    v = arr - np.median(arr, axis=1, keepdims=True)
    ys = np.zeros_like(v, dtype=float)
    for g in groups:
        lo, hi = np.percentile(v[g], [1, 99])
        span = (hi - lo) or 1.0
        for i in g:
            ys[i] = i - v[i] / span * (1.1 if c > 1 else 1.0)
    lo, hi = ys.min(), ys.max()
    return np.linspace(0, 1, n), (ys - lo) / (hi - lo)


def draw_traces(ax, arr, x, y, w, h, groups=None, lw=0.3, z=3, pad=0.45):
    xs, ys = trace_paths(arr, groups)
    for row in ys:
        ax.plot(x + pad + xs * (w - 2 * pad), y + pad + row * (h - 2 * pad), color=DENSE, lw=lw, solid_capstyle="butt",
                solid_joinstyle="round", zorder=z, clip_on=False)
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=DENSE, lw=0.5, zorder=z + 1, clip_on=False))


# tiers (mm from the top)
T1, T2, T3 = 0.0, 43.4, 104.6
T4 = T3 + 32.6
SKILL_TICKS = [-0.5, 0, 0.5, 1]
SKILL_LIM = (-0.5, 1.04)       # one skill domain for panels d, f, g and h; the spine covers every mark
SKILL_LIM_D = SKILL_LIM
SKILL_SHARED = "skill axis on the one domain of the figure, from below the baseline to a perfect score"


def specialists(ax, xc, half, skills, x_per_mm, y_per_mm, dash_mm=1.15, gap_mm=0.42, long_n=30, z=2, dodge=True):
    """Every published specialist of one benchmark, drawn so that each one can be counted.

    Up to `long_n` scores: one grey dash per specialist at its skill, tied or near-tied dashes set side by
    side (outward from the column centre) so that n dashes are visible. Longer lists: a mirrored histogram
    of all scores in bins of 0.025 skill (every specialist counted in one bin), with the median as a dash."""
    skills = np.sort(np.asarray(skills, float))
    if len(skills) == 0:
        return
    if len(skills) <= long_n and not dodge:      # one line across the column per specialist (ties overlap)
        ax.hlines(skills, xc - half, xc + half, color=SPECIALIST, lw=0.6, zorder=z)
        return
    if len(skills) <= long_n:
        dx = dash_mm * x_per_mm
        slots = [0.0]
        k = 1
        while (k * (dash_mm + 0.25)) * x_per_mm + dx / 2 <= half + 1e-9:
            slots += [k * (dash_mm + 0.25) * x_per_mm, -k * (dash_mm + 0.25) * x_per_mm]
            k += 1
        placed = []
        for s in skills:
            for off in slots:
                if all(abs(off - po) > 1e-9 or abs(s - ps) / y_per_mm >= gap_mm for po, ps in placed):
                    placed.append((off, s))
                    break
            else:
                raise AssertionError(f"no room to draw a specialist at {s:.3f}")
        for off, s in placed:
            ax.plot([xc + off - dx / 2, xc + off + dx / 2], [s, s], color=SPECIALIST, lw=0.75, zorder=z,
                    solid_capstyle="butt")
        return
    edges = np.arange(math.floor(skills.min() / 0.025) * 0.025, skills.max() + 0.025 + 1e-9, 0.025)
    counts, edges = np.histogram(skills, bins=edges)
    check_equal(int(counts.sum()), len(skills), "every specialist in one bin")
    w = counts / counts.max() * half
    xs_r = np.repeat(w, 2)
    ys = np.repeat(edges, 2)[1:-1]
    ax.fill(np.concatenate([xc + xs_r, (xc - xs_r)[::-1]]), np.concatenate([ys, ys[::-1]]), facecolor=GRAY["200"],
            edgecolor=GRAY["400"], lw=0.3, zorder=z)
    med = float(np.median(skills))
    ax.plot([xc - half, xc + half], [med, med], color=GRAY["400"], lw=0.6, zorder=z + 0.1, solid_capstyle="butt")

# ---------------------------------------------------------------------------------------------------
# a: how a symbolic record, a waveform and an image reach a model (native vector inset, no scores)
# ---------------------------------------------------------------------------------------------------
A_X, A_W, A_H = 3.2, 44.6, 41.8
ax = MMAX("a", A_X, T1 + 0.5, A_W, A_H)
SPARSE_TEXT = [c for c in TEXT_IDS if T.loc[c, "channel_class"] == "sparse"]
A_SYMBOL = min(SPARSE_TEXT, key=lambda c: (RECLEN[c], ORDER.index(c)))       # the shortest symbolic record
A_WAVE = next(c for c in DENSE_IDS if RECORD[c]["kind"] == "waveform" and RECORD[c]["drawn"])
A_IMAGE = next(c for c in DENSE_IDS if RECORD[c]["kind"] == "image" and RECORD[c]["drawn"])
check_equal(A_SYMBOL, "w9-tdc-ames", "sparse benchmark with the shortest record (the inset labels it a SMILES string)")
_, a_lines, _ = record_row(A_SYMBOL)
if "Compound SMILES" not in a_lines:
    raise SystemExit(f"Cannot proceed - no SMILES block in the first prompt of {A_SYMBOL}")
A_STRING = a_lines[a_lines.index("Compound SMILES") + 1].strip()
ICON_X, ICON_W, ICON_H = 36.6, 7.6, 5.0
FORM_R = 31.6                                    # right edge of what the model receives


def model_icon(yc):
    """One plain rounded module (white, ink edge) holding the three developers' hues as bands."""
    ax.add_patch(FancyBboxPatch((ICON_X, yc - ICON_H / 2), ICON_W, ICON_H, boxstyle="round,pad=0,rounding_size=0.7",
                                facecolor="white", edgecolor=INK, lw=0.5, zorder=3, clip_on=False))
    pad = 0.45
    bar = (ICON_H - 2 * pad - 2 * 0.3) / 3
    for i, dev in enumerate(("Claude", "GPT", "Gemini")):
        ax.add_patch(Rectangle((ICON_X + pad, yc - ICON_H / 2 + pad + i * (bar + 0.3)), ICON_W - 2 * pad, bar,
                               facecolor=R.ROLE[dev], edgecolor="none", zorder=3.5, clip_on=False))


# the module column carries its name once, above the first row
A_DY = 3.1                                       # rows start under the header line
ax.text(ICON_X + ICON_W, 0.1, "Language model", ha="right", va="top", **LAB)
# row 1: a SMILES string enters whole
Y1 = 5.4 + A_DY
COUNT_R = ICON_X + ICON_W                        # the counts end above the module, under its header
ax.text(0, 0.1 + A_DY, f"SMILES string, {len(A_STRING)} characters", ha="left", va="top", **LAB)
ax.add_patch(FancyBboxPatch((0, Y1 - 1.8), FORM_R, 3.6, boxstyle="round,pad=0,rounding_size=0.5",
                            facecolor="white" if NO_TINT else R.ROLE["record-pale"],
                            edgecolor=SPARSE, lw=0.5, zorder=2, clip_on=False))
ax.text(FORM_R / 2, Y1 + 0.05, A_STRING, ha="center", va="center", fontsize=FS_IN, color=INK, zorder=3)
arrow(ax, (FORM_R + 0.7, Y1), (ICON_X - 0.6, Y1))
model_icon(Y1)
PROV.add("a", A_SYMBOL, "", "characters of the first record", len(A_STRING), source=rel(CONV / A_SYMBOL / "prompts.jsonl"))

# row 2: a waveform enters as a long run of numbers
Y2T, Y2H = 13.0 + A_DY, 9.0
Y2 = Y2T + Y2H / 2
wave = RECORD[A_WAVE]
n_values = int(wave["data"].size)
ax.text(0, Y2T - 3.3, f"{R.NAMES[A_WAVE]}, {fmt_int(n_values)} numbers", ha="left", va="top", **LAB)
draw_traces(ax, wave["data"], 0, Y2T, 10.2, Y2H, lw=0.25)
arrow(ax, (10.9, Y2), (13.6, Y2))
NUM_X, NUM_W = 14.2, FORM_R - 14.2
ax.add_patch(FancyBboxPatch((NUM_X, Y2T + 0.4), NUM_W, Y2H - 0.8, boxstyle="round,pad=0,rounding_size=0.5", facecolor="white",
                            edgecolor=DENSE, lw=0.5, zorder=2, clip_on=False))
for i in range(3):                               # the first values of the first three leads, as many as fit
    vals = [str(int(v)).replace("-", MINUS) for v in wave["data"][i]]
    shown = ""
    for k in range(1, len(vals)):
        trial = ", ".join(vals[:k]) + ", …"
        if text_mm(trial, FS_IN) > NUM_W - 1.4:
            break
        shown = trial
    for k, v in enumerate(wave["data"][i][:shown.count(",")]):
        PROV.add("a", A_WAVE, "", f"lead {wave['names'][i]}, sample {k + 1} (microvolts)", float(v), source=rel(wave["path"]))
    ax.text(NUM_X + 0.7, Y2T + 2.15 + i * 2.35, shown, ha="left", va="center", fontsize=FS_IN, color=INK, zorder=3)
arrow(ax, (FORM_R + 0.7, Y2), (ICON_X - 0.6, Y2))
model_icon(Y2)
PROV.add("a", A_WAVE, "", "numbers in the first record", n_values, source=rel(wave["path"]))

# row 3: an image enters as coarse patches
Y3T, Y3H = 27.9 + A_DY, 9.6
Y3 = Y3T + Y3H / 2
img = RECORD[A_IMAGE]
a_img = image_rgb(img["path"])
ax.text(0, Y3T - 3.3, f"{R.NAMES[A_IMAGE].removesuffix('s')}, {img['size'][0]}{THIN}{TIMES}{THIN}{img['size'][1]} pixels",
        ha="left", va="top", **LAB)
draw_image(ax, a_img, 0, Y3T, Y3H)
arrow(ax, (10.5, Y3), (13.4, Y3))
P_N, P_GAP = 4, 0.42                             # the image cut into 4 by 4 patches of whole pixels
check_equal(a_img.shape[0] % P_N + a_img.shape[1] % P_N, 0, "patch grid divides the image")
step = a_img.shape[0] // P_N
p_side = (Y3H - (P_N - 1) * P_GAP) / P_N
lim = ax.get_xlim(), ax.get_ylim()
for i in range(P_N):
    for j in range(P_N):
        tile = a_img[i * step:(i + 1) * step, j * step:(j + 1) * step]
        x0, y0 = 14.2 + j * (p_side + P_GAP), Y3T + i * (p_side + P_GAP)
        ax.imshow(upsample(tile, p_side), extent=(x0, x0 + p_side, y0 + p_side, y0), interpolation="none", aspect="auto", zorder=3)
ax.set_xlim(*lim[0])
ax.set_ylim(*lim[1])
P_R = 14.2 + P_N * p_side + (P_N - 1) * P_GAP
ax.text(P_R + 1.3, Y3 - 0.9, "Patches", ha="left", va="bottom", **LAB)
arrow(ax, (P_R + 0.8, Y3), (ICON_X - 0.6, Y3))
model_icon(Y3)
PROV.add("a", A_IMAGE, "", "pixels per side of the first record", img["size"][0], source=rel(img["path"]))

# ---------------------------------------------------------------------------------------------------
# b: standing of the best model among the published specialists, 54 benchmarks by class
# ---------------------------------------------------------------------------------------------------
B_X, B_Y, B_W, B_H = 62.6, T1 + 9.4, 47.2, 23.6
Y_LO, Y_HI, LANE = -0.27, 1.06, -0.17
ax = AX("b", B_X, B_Y, B_W, B_H)
frame(ax, yticks=[0, 0.5, 1], xlim=(0, B_W), ylim=(Y_LO, Y_HI))
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_ylabel("Proportion of specialist models\nmatched by best model", linespacing=1.05)
GROUPS = [("literature", "sparse"), ("domain_rules", "sparse"), ("zero_entity", "sparse"), ("zero_entity", "dense")]
G_GAP = 2.3
B_PITCH = (B_W - 0.8 - (len(GROUPS) - 1) * G_GAP) / len(ORDER)
guide(ax, y=0.5, lo=0.2, hi=B_W - 0.2)
G_SPAN, x, B_OPEN = [], 0.4, []
for gi, (reg, cls) in enumerate(GROUPS):
    sub = BEST[(BEST["regime"] == reg) & (BEST["channel_class"] == cls)]
    ranked = sub[sub["n_published"] > 0].sort_values("share", ascending=False, kind="stable")   # ties keep the paper's order
    x0 = x
    for cid, r in ranked.iterrows():
        xc = x + B_PITCH / 2
        if pd.notna(r["share_lo"]) and pd.notna(r["share_hi"]):
            ax.plot([xc, xc], [r["share_lo"], r["share_hi"]], color=CLASS_HUE[cls], lw=0.55, zorder=2, solid_capstyle="butt")
        ax.plot([xc], [r["share"]], ls="none", marker="o", markersize=2.15, markerfacecolor=CLASS_HUE[cls],
                markeredgecolor=INK, markeredgewidth=0.3, zorder=4, clip_on=False)
        PROV.add("b", cid, r["model"], "share of published specialists equalled or bettered by the best of seven",
                 r["share"], r["share_lo"], r["share_hi"], SRC_STAND)
        x += B_PITCH
    for cid, r in sub[sub["n_published"] == 0].iterrows():
        B_OPEN.append(x + B_PITCH / 2)
        ax.plot([x + B_PITCH / 2], [LANE], ls="none", marker="o", markersize=2.15, markerfacecolor="white",
                markeredgecolor=CLASS_HUE[cls], markeredgewidth=0.7, zorder=4, clip_on=False)
        PROV.add("b", cid, r["model"], "no published list under the same protocol", "", source=SRC_PUB)
        x += B_PITCH
    G_SPAN.append((x0, x))
    x += G_GAP
check_equal(sum(len(BEST[(BEST["regime"] == g) & (BEST["channel_class"] == c)]) for g, c in GROUPS), 54, "marks in panel b")
# the lane label sits beside the first open mark; the interval key takes the start of the lane
ax.text(B_OPEN[0] - 0.9, LANE, "No list", ha="right", va="center", **LAB)
ax.plot([G_SPAN[0][0] + 0.4] * 2, [LANE - 0.075, LANE + 0.075], color=SPARSE, lw=0.55, solid_capstyle="butt", clip_on=False)
ax.text(G_SPAN[0][0] + 1.2, LANE, "95% interval", ha="left", va="center", **LAB)
# knowledge class under the axis, record class above it
TR_B = ax.get_xaxis_transform()
for (g0, g1), lab in (((0, 0), R.REGIME_LABEL["literature"].replace(" ", "\n")), ((1, 1), R.REGIME_LABEL["domain_rules"].replace(" ", "\n")),
                      ((2, 3), R.REGIME_LABEL["zero_entity"])):
    xa, xb = G_SPAN[g0][0], G_SPAN[g1][1]
    ax.plot([xa + 0.2, xb - 0.2], [-0.045, -0.045], transform=TR_B, color=INK, lw=0.6, clip_on=False, solid_capstyle="butt")
    ax.text((xa + xb) / 2, -0.075, lab, transform=TR_B, ha="center", va="top", linespacing=1.05, **LAB)
HEAD_Y = 1.0 + 1.3 / B_H                          # baseline of the count line, in axes fractions
for (g0, g1), cls in (((0, 2), "sparse"), ((3, 3), "dense")):
    xa, xb = G_SPAN[g0][0], G_SPAN[g1][1]
    xc = (xa + xb) / 2
    ax.add_patch(Rectangle((xa, 1.0 + 0.275 / B_H), xb - xa, 0.55 / B_H, transform=TR_B, facecolor=CLASS_HUE[cls],
                           edgecolor="none", clip_on=False))       # a filled bar, not a stroke above 1 pt
    h = HALF[cls]
    count = ("At least half on " if cls == "sparse" else "") + f"{h['outranks_half_or_more']} of {h['benchmarks_with_list']}"
    name = R.CHANNEL_LABEL[cls] if cls == "sparse" else R.CHANNEL_LABEL[cls].replace(" or ", "\nor ")
    ax.text(xc, HEAD_Y, count, transform=TR_B, ha="center", va="bottom", **LAB)
    ax.text(xc, HEAD_Y + 2.75 / B_H, name, transform=TR_B, ha="center", va="bottom", linespacing=1.05, **LAB)
    PROV.add("b", f"{cls} records", "best of seven", "benchmarks at half or more of the published specialists",
             h["outranks_half_or_more"], source="data/paper_numbers.json")
    PROV.add("b", f"{cls} records", "best of seven", "benchmarks with a published list", h["benchmarks_with_list"],
             source="data/paper_numbers.json")
allow_dead_margin(ax, "both", reason="share axis held at 0 to 1 with a lane for the benchmarks without a list")

# ---------------------------------------------------------------------------------------------------
# c: each model singly, benchmarks at four levels of standing, by record class
# ---------------------------------------------------------------------------------------------------
C_X, C_Y, C_W, C_H = 143.0, T1 + 9.4, 38.4, 25.9
BLOCK, BGAP = 1.0, 0.1
ax = AX("c", C_X, C_Y, C_W, C_H)
ax.set_xlim(0, 2 * BLOCK + BGAP)
ax.set_ylim(len(M7) - 0.5, -0.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks([])
ax.set_yticks([])
TR_C = ax.get_yaxis_transform()
for bi, cls in enumerate(("sparse", "dense")):
    x0 = bi * (BLOCK + BGAP)
    for mi, m in enumerate(M7):
        rows = ST[(ST["model"] == m) & (ST["channel_class"] == cls) & (ST["n_published"] > 0)]
        want = N["standing_by_class"][f"{m}/{cls}"]
        got = level_counts(rows)
        for k in got:
            check_equal(got[k], want[k], f"{m}, {cls}, {k}")
        lv = rows["share"].map(level_of).value_counts()
        # one unit per benchmark of the class with a list (37 or 12) for every model, so a model that did not
        # take a benchmark (the Gemini models on images) shows the untaken benchmarks as an open segment
        n_all = N["standing_by_class"][f"best_of_seven/{cls}"]["benchmarks_with_list"]
        n, left = len(rows), x0
        unit = BLOCK / n_all
        for level in LEVELS:
            k = int(lv.get(level, 0))
            PROV.add("c", f"{cls} records", m, f"benchmarks at level {level} (of {n} with a published list)", k,
                     source="data/paper_numbers.json")
            if not k:
                continue
            ax.barh(mi, k * unit, left=left, height=0.7, color=LEVEL_HUE[level], edgecolor="white", linewidth=0.4, zorder=2)
            if k * unit * C_W / (2 * BLOCK + BGAP) > text_mm(str(k), FS_IN) + 0.5:
                ax.text(left + k * unit / 2, mi + 0.03, str(k), ha="center", va="center", fontsize=FS_IN, zorder=3,
                        color="white" if level in ("all", "half") else INK)
            left += k * unit
        if n < n_all:                                   # benchmarks of the class this model did not take
            ax.add_patch(Rectangle((left + 0.004, mi - 0.33), (n_all - n) * unit - 0.008, 0.66, facecolor="white",
                                   edgecolor=GRAY["400"], lw=0.4, zorder=2))
            ax.text(left + (n_all - n) * unit / 2, mi + 0.03, str(n_all - n), ha="center", va="center", fontsize=FS_IN,
                    color=INK, zorder=3)
            PROV.add("c", f"{cls} records", m, "benchmarks with a published list the model did not take", n_all - n,
                     source=SRC_SCORES)
    ax.add_patch(Rectangle((x0, 1.0 + 0.275 / C_H), BLOCK, 0.55 / C_H, transform=ax.get_xaxis_transform(),
                           facecolor=CLASS_HUE[cls], edgecolor="none", clip_on=False))
    name = R.CHANNEL_LABEL[cls] if cls == "sparse" else R.CHANNEL_LABEL[cls].replace(" or ", "\nor ")
    ax.text(x0 + BLOCK / 2, 1.0 + 4.05 / C_H, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", linespacing=1.05, **LAB)
    n_all = N["standing_by_class"][f"best_of_seven/{cls}"]["benchmarks_with_list"]
    ax.text(x0 + BLOCK / 2, 1.0 + 1.3 / C_H, f"{n_all} benchmarks", transform=ax.get_xaxis_transform(), ha="center", va="bottom", **LAB)
for mi, m in enumerate(M7):
    ax.text(-1.2 / C_W, mi, R.MODEL_LABEL[m], transform=TR_C, ha="right", va="center", **LAB)
    glyph(ax, -(1.2 + text_mm(R.MODEL_LABEL[m]) + 1.5) / C_W, mi, m, ms=3.4, transform=TR_C)
# level key under the bars
KEY_Y = C_Y + C_H + 1.2
axk = MMAX("c_key", C_X - 25.4, KEY_Y, C_W + 25.4, 6.4)
axk.text(C_W + 25.4, 0.1, "Proportion of specialist models matched or exceeded", ha="right", va="top", **LAB)
kx = C_W + 25.4
for level in ["not taken"] + list(reversed(LEVELS)):
    lab = "Not taken" if level == "not taken" else LEVEL_LABEL[level]
    w = text_mm(lab)
    axk.text(kx, 4.75, lab, ha="right", va="center", **LAB)
    kw = dict(facecolor="white", edgecolor=GRAY["400"], lw=0.4) if level == "not taken" else \
        dict(facecolor=LEVEL_HUE[level], edgecolor="none")
    axk.add_patch(Rectangle((kx - w - 3.0, 3.75), 2.2, 2.0, clip_on=False, **kw))
    kx -= w + 4.6
allow_dead_margin(ax, "both", reason="two blocks of stacked shares, each from 0 to 1")

# ---------------------------------------------------------------------------------------------------
# d: the dense records, every published specialist and the seven models
# ---------------------------------------------------------------------------------------------------
D_X0 = 10.4                                      # the skill spine of d, e and h share one x
# waveforms first, then images, each group in the order of the paper; e and f take the two groups further
D_GROUPS = [("waveform", [c for c in DENSE_IDS if RECORD[c]["kind"] == "waveform"]),
            ("image", [c for c in DENSE_IDS if RECORD[c]["kind"] == "image"])]
D_GROUP_LABEL = {"waveform": f"Waveform (channels{THIN}{TIMES}{THIN}samples)", "image": "Image (pixels)"}
D_IDS = D_GROUPS[0][1] + D_GROUPS[1][1]
check_equal((len(D_GROUPS[0][1]), len(D_GROUPS[1][1])), (6, 9), "waveform and image benchmarks")
D_GGAP = 1.6                                     # space between the two groups
D_RIGHT = W_MM - 0.3


def _names(cid):
    return R.NAMES[cid].split(" ")


def wrap_name(cid, width):
    """Wrap a benchmark name at spaces only (a compound such as 22-channel stays whole)."""
    lines, cur = [], ""
    for word in _names(cid):
        trial = (cur + " " + word).strip()
        if cur and text_mm(trial) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    return lines


# column centres: each pair of neighbours as far apart as its names and size labels need (0.4 mm between the
# bottom lines of two names), the space left over shared out evenly; the record cells keep one size
CELL = 10.0
D_WRAP = CELL - 0.4


def _pair_need(a_, b_):
    la, lb = wrap_name(a_, D_WRAP), wrap_name(b_, D_WRAP)
    need = max((text_mm(la[-1 - k]) + text_mm(lb[-1 - k])) / 2 + 0.4 for k in range(min(len(la), len(lb))))
    need = max(need, (text_mm(RECORD[a_]["label"]) + text_mm(RECORD[b_]["label"])) / 2 + 0.6)
    return max(need, CELL + 0.8)


_gaps = [_pair_need(a_, b_) + (D_GGAP if (a_ == D_GROUPS[0][1][-1]) else 0.0) for a_, b_ in zip(D_IDS, D_IDS[1:])]
_end = [max(CELL / 2, max(text_mm(l) for l in wrap_name(c, D_WRAP)) / 2) + 0.3 for c in (D_IDS[0], D_IDS[-1])]
D_SPAN = D_RIGHT - D_X0
_extra = (D_SPAN - sum(_gaps) - sum(_end)) / (len(_gaps) + 1)
check_equal(_extra >= 0, True, "room for the names and sizes of panel d")
D_XC, x_ = {}, _end[0] + _extra / 2
for i, cid in enumerate(D_IDS):
    D_XC[cid] = x_
    if i < len(_gaps):
        x_ += _gaps[i] + _extra
COLW = CELL + 0.8                                # the plotting width of one benchmark column
D_HEAD_H = 3.6                                   # the group header line
D_NAME_H, D_GAP = D_HEAD_H + 8.0, 0.7
D_REC_Y = T2 + D_NAME_H + D_GAP                  # top of the record cells
D_SIZE_Y = D_REC_Y + CELL + 0.7                  # top of the size labels
D_STRIP_Y = D_SIZE_Y + 3.4
D_STRIP_H = 25.4
axr = MMAX("d_records", 0, T2, W_MM, D_STRIP_Y - T2 - 0.4)
for gi, (kind, ids) in enumerate(D_GROUPS):
    xa, xb = D_X0 + D_XC[ids[0]] - CELL / 2, D_X0 + D_XC[ids[-1]] + CELL / 2
    axr.text((xa + xb) / 2, 0.1, D_GROUP_LABEL[kind], ha="center", va="top", **LAB)
    axr.plot([xa, xb], [D_HEAD_H - 0.35] * 2, color=INK, lw=0.6, solid_capstyle="butt", clip_on=False)
for cid in D_IDS:
    rec = RECORD[cid]
    xc = D_X0 + D_XC[cid]
    xl = xc - CELL / 2
    axr.text(xc, D_NAME_H, "\n".join(wrap_name(cid, D_WRAP)), ha="center", va="bottom", linespacing=1.0, **LAB)
    axr.text(xc, D_SIZE_Y - T2, rec["label"], ha="center", va="top", **LAB)
    PROV.add("d", cid, "", "record size, first number (channels or pixels wide)", rec["size"][0], source=rel(rec["path"]))
    PROV.add("d", cid, "", "record size, second number (samples or pixels high)", rec["size"][1], source=rel(rec["path"]))
    if not rec["drawn"]:                           # licence: the frame stands, the record is not drawn
        axr.add_patch(Rectangle((xl, D_REC_Y - T2), CELL, CELL, facecolor="none", edgecolor=DENSE, lw=0.5, zorder=4,
                                clip_on=False))
        continue
    if rec["kind"] == "image":
        draw_image(axr, image_rgb(rec["path"]), xl, D_REC_Y - T2, CELL)
    else:
        c = rec["size"][0]
        groups = [list(range(i, i + 3)) for i in range(0, c, 3)] if cid == "w8-uci-har" else None
        draw_traces(axr, rec["data"], xl, D_REC_Y - T2, CELL, CELL, groups=groups, lw=0.25 if c > 1 else 0.3)

ax = AX("d", D_X0, D_STRIP_Y, D_SPAN, D_STRIP_H)
frame(ax, yticks=SKILL_TICKS, xlim=(0, D_SPAN), ylim=SKILL_LIM_D)
ax.set_ylabel("Normalized score")
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0, pad=1.6)
guide(ax, y=0, lo=0.2, hi=D_SPAN - 0.2)
D_YMM = (SKILL_LIM_D[1] - SKILL_LIM_D[0]) / D_STRIP_H          # skill units per mm
n_labels = []
for cid in D_IDS:
    xc = D_XC[cid]
    pub = PUB[PUB["test"] == cid]
    check_equal(len(pub), 0 if PROTO.loc[cid, "protocol"] == "different protocol" else int(PROTO.loc[cid, "n_included"]), f"published specialists of {cid}")
    specialists(ax, xc, COLW / 2 - 0.3, pub["skill"], 1.0, D_YMM)
    for _, p in pub.iterrows():
        PROV.add("d", cid, f"published: {p['model']}", "skill", p["skill"], source=SRC_PUB)
    n_labels.append(fmt_int(len(pub)) if len(pub) else "No list")
    rows = ST[ST["test"] == cid].set_index("model")
    for mi, m in enumerate(M7):                   # fixed slots: an empty slot is a model that did not take it
        if m not in rows.index:
            continue
        r = rows.loc[m]
        x = xc + (mi - (len(M7) - 1) / 2) * (COLW - 2.2) / (len(M7) - 1)
        lo, hi = interval_skill(r)
        if lo is not None:
            ax.plot([x, x], [lo, hi], color=HUE[m], lw=0.75, zorder=3, solid_capstyle="butt")
        glyph(ax, x, r["skill"], m, ms=3.0, z=5, edge="white" if len(pub) > 30 else INK, lw=0.4 if len(pub) > 30 else 0.3)
        PROV.add("d", cid, m, "skill", r["skill"], lo, hi, SRC_SCORES)
ax.set_xticks([D_XC[c] for c in D_IDS])
ax.set_xticklabels(n_labels)
# key of d, in the row under the counts: the specialist mark, the interval and the seven models
D_KEY_Y = D_STRIP_Y + D_STRIP_H + 5.6
axk = MMAX("d_key", D_X0 + 0.8, D_KEY_Y, D_SPAN - 0.8, 3.0)
kx = 0.0
axk.plot([kx, kx + 1.15], [1.5, 1.5], color=SPECIALIST, lw=0.75, solid_capstyle="butt")
axk.plot([kx + 1.4, kx + 2.55], [1.5, 1.5], color=SPECIALIST, lw=0.75, solid_capstyle="butt")
kx += 3.2
axk.text(kx, 1.5, "Published specialist models ($n$)", ha="left", va="center", **LAB)
kx += text_mm("Published specialist models (n)") + 3.4
axk.plot([kx + 0.5, kx + 0.5], [0.3, 2.7], color=GRAY["400"], lw=0.75, solid_capstyle="butt")
kx += 1.6
axk.text(kx, 1.5, "95% interval", ha="left", va="center", **LAB)
kx += text_mm("95% interval") + 3.4
for m in M7:
    glyph(axk, kx + 0.7, 1.5, m, ms=3.0)
    axk.text(kx + 1.9, 1.5, R.MODEL_SHORT[m], ha="left", va="center", **LAB)
    kx += 1.9 + text_mm(R.MODEL_SHORT[m]) + 2.4
check_equal(kx - 2.4 <= D_SPAN - 0.3, True, "the key of d fits its row")
allow_dead_margin(ax, "both", reason="categorical benchmark axis; " + SKILL_SHARED)
check_equal(int(sum(BEST.loc[c, "n_published"] > 0 for c in DENSE_IDS)), 12, "dense benchmarks with a published list")

# ---------------------------------------------------------------------------------------------------
# e: record length of the 45 text benchmarks against the share of panel b
# ---------------------------------------------------------------------------------------------------
E_X, E_Y, E_W, E_H = D_X0 + 3.2, T3 + 3.6, 34.2, 20.4
ax = AX("e", E_X, E_Y, E_W, E_H)
ax.set_xscale("log")
E_TICKS = [1e1, 1e2, 1e3, 1e4, 1e5]
frame(ax, xticks=E_TICKS, yticks=[0, 0.5, 1], xlim=(10, 1.5e5), ylim=(Y_LO, Y_HI),
      xlabels=["10", "", "1,000", "", "100,000"])
ax.set_xlabel("Record length (characters)")
ax.set_ylabel("Proportion of specialist models\nmatched by best model", linespacing=1.05)
guide(ax, y=0.5, lo=11, hi=1.3e5)
e_pts = {}
SH7 = ST.pivot(index="test", columns="model", values="share")
for cid in TEXT_IDS:
    r, cls = BEST.loc[cid], T.loc[cid, "channel_class"]
    if r["n_published"] > 0:
        singles = SH7.loc[cid].dropna()
        check_equal(len(singles), 7, f"seven single-model shares of {cid}")
        if singles.max() > singles.min():          # the seven models singly, lowest to highest share
            ax.plot([RECLEN[cid]] * 2, [singles.min(), singles.max()], color=CLASS_HUE[cls], lw=0.45, zorder=2,
                    solid_capstyle="butt")
        ax.plot([RECLEN[cid]], [r["share"]], ls="none", marker="o", markersize=2.5, markerfacecolor=CLASS_HUE[cls],
                markeredgecolor=INK, markeredgewidth=0.3, zorder=5 if cls == "dense" else 4, clip_on=False)
        e_pts[cid] = (RECLEN[cid], r["share"])
        PROV.add("e", cid, "lowest of the seven models", "share of published specialists equalled or bettered", float(singles.min()),
                 source=SRC_STAND)
        PROV.add("e", cid, "highest of the seven models", "share of published specialists equalled or bettered", float(singles.max()),
                 source=SRC_STAND)
    else:
        ax.plot([RECLEN[cid]], [LANE], ls="none", marker="o", markersize=2.5, markerfacecolor="white",
                markeredgecolor=CLASS_HUE[cls], markeredgewidth=0.7, zorder=4, clip_on=False)
    PROV.add("e", cid, r["model"], "median record length (characters)", RECLEN[cid], source=rel(CONV / cid / "prompts.jsonl"))
    PROV.add("e", cid, r["model"], "share of published specialists equalled or bettered by the best of seven",
             r["share"] if r["n_published"] > 0 else "", source=SRC_STAND)
# median share of the sparse records in quarters of record length (the summary of the gold cloud)
E_SPARSE = sorted((c for c in e_pts if T.loc[c, "channel_class"] == "sparse"), key=lambda c: RECLEN[c])
check_equal(len(E_SPARSE), 36, "sparse text benchmarks with a list")
E_BINS = [list(q) for q in np.array_split(np.array(E_SPARSE, dtype=object), 4)]
for q in E_BINS:
    lo_x, hi_x = RECLEN[q[0]], RECLEN[q[-1]]
    med = float(np.median([BEST.loc[c, "share"] for c in q]))
    ax.plot([lo_x, hi_x], [med, med], color=INK, lw=0.9, zorder=6, solid_capstyle="butt")
    PROV.add("e", f"{len(q)} sparse benchmarks, {lo_x:g} to {hi_x:g} characters", "best of seven",
             "median share in a quarter of record length", med, source=SRC_STAND)
ax.text(12, LANE, "No list", ha="left", va="center", **LAB)
ax.plot([5.6e3, 1.15e4], [LANE, LANE], color=INK, lw=0.9, solid_capstyle="butt", clip_on=False)      # key of the median lines
ax.text(1.4e4, LANE, "Median", ha="left", va="center", **LAB)
# named by rule: the longest dense record, and the longest record on which the best model equals or
# betters every published specialist
e_dense = max((c for c in e_pts if T.loc[c, "channel_class"] == "dense"), key=lambda c: RECLEN[c])
e_all = max((c for c in e_pts if BEST.loc[c, "share"] == 1), key=lambda c: RECLEN[c])
x, y = e_pts[e_all]
ax.annotate(wrap_mm(R.NAMES[e_all], 11.5), (x, y), xytext=(x * 1.75, 1.07), ha="left", va="top", linespacing=0.95,
            arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=0.4, shrinkB=1.7, relpos=(0, 0.86)),
            annotation_clip=False, **LAB)
check_equal(len(TEXT_IDS), 45, "marks in panel e")
allow_dead_margin(ax, "both", reason="share axis held at 0 to 1 with a lane for the benchmarks without a list")

# ---------------------------------------------------------------------------------------------------
# f: image side against skill (four models) and against the share of panel b
# ---------------------------------------------------------------------------------------------------
F_X, F_W = 62.6, 35.2
F_Y, F_H = T3 + 3.6, 17.6
VISION = [m for m in M7 if all(((ST["model"] == m) & (ST["test"] == c)).any() for c in IMAGE_IDS)]
check_equal(len(VISION), 4, "models that took the image benchmarks")
sides = {c: RECORD[c]["side"] for c in IMAGE_IDS}
by_side = {}
for c in IMAGE_IDS:                               # one slot per image size, benchmarks in the order of the paper
    by_side.setdefault(sides[c], []).append(c)
F_SIDES = sorted(by_side)
F_COLP = 2.8                                      # one column per benchmark
F_SG = (F_W - 0.4 - len(IMAGE_IDS) * F_COLP) / (len(F_SIDES) - 1)
f_x, f_slot, xx = {}, {}, 0.2
for side in F_SIDES:
    x0_ = xx
    for c in by_side[side]:
        f_x[c] = xx + F_COLP / 2
        xx += F_COLP
    f_slot[side] = (x0_, xx)
    xx += F_SG
ax = AX("f", F_X, F_Y, F_W, F_H)
frame(ax, yticks=SKILL_TICKS, xlim=(0, F_W), ylim=SKILL_LIM)
ax.set_xticks([])
ax.set_ylabel("Normalized score")
ax.spines["bottom"].set_visible(False)
guide(ax, y=0, lo=0.1, hi=F_W - 0.1)
F_YMM = (SKILL_LIM[1] - SKILL_LIM[0]) / F_H
F_SLOT = 0.62                                     # mm between the four models inside a benchmark column
for c in IMAGE_IDS:
    rows = ST[(ST["test"] == c) & ST["model"].isin(VISION)].set_index("model")
    pub = PUB[PUB["test"] == c]
    specialists(ax, f_x[c], F_COLP / 2 - 0.1, pub["skill"], 1.0, F_YMM, dodge=False)
    for _, q in pub.iterrows():
        PROV.add("f", c, f"published: {q['model']}", "skill", q["skill"], source=SRC_PUB)
    for k, m in enumerate(VISION):
        glyph(ax, f_x[c] + (k - 1.5) * F_SLOT, rows.loc[m, "skill"], m, ms=2.6, z=5,
              edge="white" if len(pub) > 30 else INK, lw=0.35 if len(pub) > 30 else 0.3)
        PROV.add("f", c, m, "skill", rows.loc[m, "skill"], source=SRC_SCORES)
    PROV.add("f", c, "", "longer side of the image (pixels)", sides[c], source=rel(RECORD[c]["path"]))
f_top = max(IMAGE_IDS, key=lambda c: ST[(ST["test"] == c) & ST["model"].isin(VISION)]["skill"].median())
f_rows = ST[(ST["test"] == f_top) & ST["model"].isin(VISION)]
ax.annotate(R.NAMES[f_top], (f_x[f_top] - 0.6, f_rows["skill"].max() + 0.05), xytext=(f_x[f_top] - 2.4, 1.07), ha="right",
            va="bottom", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=0.2, shrinkB=0.6, relpos=(1.0, 0.2)),
            annotation_clip=False, **LAB)
allow_dead_margin(ax, "both", reason="categorical image sizes; " + SKILL_SHARED)
# under the axis: the share of panel b as a tile per benchmark (level colours of c; open, no list), then sizes
axs = MMAX("f_share", F_X, F_Y + F_H + 0.9, F_W, 6.6)
for c in IMAGE_IDS:
    r = BEST.loc[c]
    has = r["n_published"] > 0
    kw = dict(facecolor=LEVEL_HUE[level_of(r["share"])], edgecolor="none") if has else \
        dict(facecolor="white", edgecolor=GRAY["400"], lw=0.4)
    axs.add_patch(Rectangle((f_x[c] - F_COLP / 2 + 0.3, 0.2), F_COLP - 0.6, 1.9, clip_on=False, **kw))
    PROV.add("f", c, r["model"], "share of published specialists equalled or bettered by the best of seven",
             r["share"] if has else "", source=SRC_STAND)
axs.text(-1.2, 1.15, "Proportion", ha="right", va="center", **LAB)
for side in F_SIDES:
    a_, b_ = f_slot[side]
    if len(by_side[side]) > 1:
        axs.plot([a_ + 0.3, b_ - 0.3], [2.75, 2.75], color=INK, lw=0.5, solid_capstyle="butt", clip_on=False)
    axs.text((a_ + b_) / 2, 3.15, fmt_int(side), ha="center", va="top", **LAB)
ax_lab = fig.text((F_X + F_W / 2) / W_MM, 1 - (F_Y + F_H + 7.3) / H_MM, "Image side (pixels)", ha="center", va="top", fontsize=FS,
                  color=INK)
ax_lab._ying_text_panel = AXD["f"]

# ---------------------------------------------------------------------------------------------------
# g: generations of the Claude Opus and GPT Sol lines on their 14 shared benchmarks
# ---------------------------------------------------------------------------------------------------
G_Y, G_W, G_H = T3 + 3.6, 33.0, 30.0
G_X = {"Claude": 110.0, "GPT": 147.4}
G_MID = {"Claude": RUST["200"], "GPT": BLUE["200"]}
G_DARK = {"Claude": RUST["400"], "GPT": BLUE["400"]}
G_TITLE = {"Claude": "Claude Opus generation", "GPT": "GPT Sol generation"}
CELL_P, CELL_S, ROW_P, LAST_GAP = 1.5, 1.32, 2.7, 0.9
V_Y = G_Y + G_H + 10.6
N_ROWS = max(len(v) for v in STEPS.values())
G_SHORT = lambda m: R.MODEL_SHORT[m].replace("Opus ", "").replace(" Sol", "")  # noqa: E731


def verdict_tile(axv, x, y, v, fam, w=CELL_S, h=CELL_S + 0.6):
    if v == "better":
        axv.add_patch(Rectangle((x, y), w, h, facecolor=R.ROLE[fam], edgecolor="none", clip_on=False))
    elif v == "no difference":
        axv.add_patch(Rectangle((x, y), w, h, facecolor=GRAY["200"], edgecolor="none", clip_on=False))
    elif v == "worse":                           # white, crossed in the developer's hue
        axv.add_patch(Rectangle((x + 0.2, y + 0.2), w - 0.4, h - 0.4, facecolor="white", edgecolor=R.ROLE[fam], lw=0.6,
                                clip_on=False))
        axv.plot([x + 0.2, x + w - 0.2], [y + 0.2, y + h - 0.2], color=R.ROLE[fam], lw=0.5, clip_on=False)
        axv.plot([x + 0.2, x + w - 0.2], [y + h - 0.2, y + 0.2], color=R.ROLE[fam], lw=0.5, clip_on=False)
    else:
        axv.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=GRAY["300"], lw=0.4, hatch="/////", clip_on=False))


for fam in ("Claude", "GPT"):
    g = GEN[fam]
    line = g["line"]
    ax = AX(f"g_{fam}", G_X[fam], G_Y, G_W, G_H)
    ticks = [G_SHORT(m) for m in line]
    frame(ax, xticks=range(len(line)), yticks=SKILL_TICKS, xlim=(-0.3, len(line) - 0.62), ylim=SKILL_LIM, xlabels=ticks,
          ylabels=None if fam == "Claude" else [""] * len(SKILL_TICKS))
    ax.set_xlabel(G_TITLE[fam])
    if fam == "Claude":
        ax.set_ylabel("Normalized score")
    guide(ax, y=0, lo=-0.25, hi=len(line) - 0.75)
    for cid, row in g["skill"].iterrows():
        v = row.to_numpy(float)
        ax.plot(range(len(line)), v, color=G_MID[fam], lw=0.7, zorder=2, solid_capstyle="round", solid_joinstyle="round")
        lone = [i for i in range(len(v)) if not np.isnan(v[i]) and (i == 0 or np.isnan(v[i - 1])) and (i == len(v) - 1 or np.isnan(v[i + 1]))]
        if lone:
            ax.plot(lone, v[lone], ls="none", marker="o", markersize=1.5, color=G_MID[fam], zorder=2)
        ax.plot([len(line) - 1], [v[-1]], ls="none", marker="o", markersize=2.6, markerfacecolor=CLASS_HUE[T.loc[cid, "channel_class"]],
                markeredgecolor=INK, markeredgewidth=0.3, zorder=4, clip_on=False)
        for m, val in zip(line, v):
            PROV.add("g", cid, m, "skill", val, source=SRC_SCORES)
    ax.plot(range(len(line)), g["median"].to_numpy(float), color=G_DARK[fam], lw=1.0, zorder=5, solid_capstyle="round")
    for i, m in enumerate(line):                  # one fill for every generation: the x axis already orders them
        glyph(ax, i, g["median"][m], m, ms=4.2, z=6, lw=0.4, hue=G_DARK[fam])
        PROV.add("g", f"median of {g['n_common']} benchmarks every generation took", m, "skill", g["median"][m],
                 source="data/scores.csv; data/paper_numbers.json")
    ax.plot([-0.12, 0.42], [0.965, 0.965], color=G_DARK[fam], lw=1.0, zorder=5, solid_capstyle="round")
    glyph(ax, 0.15, 0.965, line[-1], ms=3.6, z=6, lw=0.4, hue=G_DARK[fam])
    ax.text(0.6, 0.965, f"Median ($n$ = {g['n_common']})", ha="left", va="center", **LAB)
    allow_dead_margin(ax, "both", reason="categorical generations; " + SKILL_SHARED)
    # paired verdicts of every drawn step and of first to last, one tile per benchmark the two models share
    axv = MMAX(f"g_verdict_{fam}", G_X[fam], V_Y, G_W, N_ROWS * ROW_P + LAST_GAP)
    for ri, pair in enumerate(STEPS[fam]):
        a, b = pair.split(" -> ")
        y = ri * ROW_P + (LAST_GAP if ri == len(STEPS[fam]) - 1 else 0.0)
        x = 0.0
        for v in VERDICTS:
            for _ in range(STEP_COUNTS[pair][v]):
                verdict_tile(axv, x, y + 0.2, v, fam)
                x += CELL_P
            PROV.add("g", f"{sum(STEP_COUNTS[pair].values())} benchmarks both models took", pair, f"benchmarks with verdict {v}",
                     STEP_COUNTS[pair][v], source=STEP_SRC[pair])
        yc = y + 0.2 + (CELL_S + 0.6) / 2
        axv.text(-1.0, yc, f"{G_SHORT(a)} → {G_SHORT(b)}", ha="right", va="center", **LAB)
        axv.text(14 * CELL_P + 0.8, yc, str(sum(STEP_COUNTS[pair].values())), ha="left", va="center", **LAB)
    axv.text(14 * CELL_P + 0.8, -0.15, "$n$", ha="left", va="bottom", **LAB)
axk = MMAX("g_key", G_X["Claude"] - 11.0, V_Y + N_ROWS * ROW_P + LAST_GAP + 0.9, W_MM - G_X["Claude"] + 10.8, 3.0)
kx = 0.0
for lab, items in (("Better", [("better", "Claude"), ("better", "GPT")]), ("No difference", [("no difference", "Claude")]),
                   ("Worse", [("worse", "Claude"), ("worse", "GPT")]), ("No interval", [("n/a", "Claude")])):
    for v, fam in items:
        verdict_tile(axk, kx, 0.5, v, fam)
        kx += CELL_P
    axk.text(kx + 0.5, 1.5, lab, ha="left", va="center", **LAB)
    kx += 0.5 + text_mm(lab) + 2.4
for cls, lab in (("sparse", "Sparse"), ("dense", "Dense")):     # the end marks of the lines: record class
    axk.plot([kx + 0.7], [1.5], ls="none", marker="o", markersize=2.6, markerfacecolor=CLASS_HUE[cls], markeredgecolor=INK,
             markeredgewidth=0.3, clip_on=False)
    axk.text(kx + 1.7, 1.5, lab, ha="left", va="center", **LAB)
    kx += 1.7 + text_mm(lab) + 2.0
check_equal(kx - 2.0 <= W_MM - G_X["Claude"] + 10.8, True, "the key of g fits its row")

# ---------------------------------------------------------------------------------------------------
# h: output tokens and seconds per call against skill
# ---------------------------------------------------------------------------------------------------
H_Y, H_H = T4 + 3.4, 19.4
H_W, H_GAP = 39.6, 3.2
H_SPEC = {"tokens": dict(x=D_X0, ticks=[1e0, 1e1, 1e2, 1e3, 1e4, 1e5], lim=(0.8, 1.6e5), label="Output tokens per call",
                         tl=["1", "", "100", "", "10,000", ""]),
          "seconds": dict(x=D_X0 + H_W + H_GAP, ticks=[1e0, 1e1, 1e2, 1e3], lim=(0.8, 1.15e3), label="Time per call (s)",
                          tl=["1", "10", "100", "1,000"])}
H_FLOOR = SKILL_LIM[0]                           # lower values are drawn as triangles on the floor of the axis


# labels of the seven model medians in the tokens panel: (x, y) of the label in mm from the lower-left corner of
# the axes and its alignment; the leader runs to the mark. Placed by eye on the render (layout only).
H_LABEL_MM = {"gpt-6.2-astra": (11.6, 16.6, "right", (0.5, 0)), "claude-fable-5-2": (15.3, 16.6, "left", (0.58, 0)),
              "gemini-4-hydrogen": (27.4, 16.6, "left", (0.02, 0)), "gemini-4-neon": (32.4, 9.6, "left", (0, 0.6)),
              "gemini-3.8-flash": (26.9, 1.4, "left", (0.02, 1)), "gpt-6.2-sol": (15.0, 4.2, "right", (1, 0.6)),
              "claude-opus-5-5": (16.4, 4.4, "left", (0.1, 1))}
n_below = 0
for key, spec in H_SPEC.items():
    ax = AX(f"h_{key}", spec["x"], H_Y, H_W, H_H)
    ax.set_xscale("log")
    frame(ax, xticks=spec["ticks"], yticks=SKILL_TICKS, xlim=spec["lim"], ylim=SKILL_LIM, xlabels=spec["tl"],
          ylabels=None if key == "tokens" else [""] * len(SKILL_TICKS))
    ax.set_xlabel(spec["label"])
    if key == "tokens":
        ax.set_ylabel("Normalized score")
    guide(ax, y=0, lo=spec["lim"][0] * 1.08, hi=spec["lim"][1] * 0.93)
    check_equal(bool(BUDGET[key].min() >= spec["ticks"][0] and BUDGET[key].max() <= spec["ticks"][-1]), True,
                f"every {key} median inside the spine of h")
    for m in M7:
        sub = BUDGET[BUDGET["model"] == m]
        inside = sub[sub["skill"] >= H_FLOOR]
        below = sub[sub["skill"] < H_FLOOR]
        mk = MARK[m]
        ax.plot(inside[key], inside["skill"], ls="none", marker=mk, markersize=1.7 * MS_SCALE[mk], markerfacecolor=HUE[m],
                markeredgecolor="none", alpha=0.65, zorder=3, clip_on=False)
        if len(below):
            ax.plot(below[key], [H_FLOOR + 0.04] * len(below), ls="none", marker="v", markersize=2.4, markerfacecolor=HUE[m],
                    markeredgecolor="none", zorder=3, clip_on=False)
        n_below += len(below) if key == "tokens" else 0
        for _, r in sub.iterrows():
            PROV.add("h", r["test"], m, f"median {key} per call" + (" (output tokens)" if key == "tokens" else " (s)"),
                     r[key], source=rel(CONV / r["test"] / "runs" / m / "predictions.jsonl"))
            if key == "tokens":
                PROV.add("h", r["test"], m, "skill", r["skill"], source=SRC_SCORES)
    def to_mm(xv, yv):
        return (math.log10(xv / spec["lim"][0]) / math.log10(spec["lim"][1] / spec["lim"][0]) * H_W,
                (yv - SKILL_LIM[0]) / (SKILL_LIM[1] - SKILL_LIM[0]) * H_H)
    for m in M7:
        mm = MODEL_MEDIAN[m]
        q1, q3 = np.percentile(CALLS[m][key], [25, 75])            # all record calls of the model
        s1, s3 = np.percentile(ST[ST["model"] == m]["skill"], [25, 75])   # its benchmarks
        ax.plot([q1, q3], [mm["skill"]] * 2, color=HUE[m], lw=0.8, zorder=5.5, solid_capstyle="butt")
        ax.plot([mm[key]] * 2, [s1, s3], color=HUE[m], lw=0.8, zorder=5.5, solid_capstyle="butt")
        glyph(ax, mm[key], mm["skill"], m, ms=5.0, z=6, lw=0.5)
        PROV.add("h", "all record calls", m, f"median {key} per call" + (" (output tokens)" if key == "tokens" else " (s)"),
                 mm[key], q1, q3, source="data/client_budgets.csv; interval: quartiles over record calls")
        if key == "tokens":
            PROV.add("h", "all benchmarks of the model", m, "median skill", mm["skill"], s1, s3,
                     source="data/paper_numbers.json; interval: quartiles over benchmarks")
            lx, ly, ha, rp = H_LABEL_MM[m]
            xt = spec["lim"][0] * 10 ** (lx / H_W * math.log10(spec["lim"][1] / spec["lim"][0]))
            yt = SKILL_LIM[0] + ly * (SKILL_LIM[1] - SKILL_LIM[0]) / H_H
            ax.annotate(R.MODEL_SHORT[m], (mm[key], mm["skill"]), xytext=(xt, yt), ha=ha,
                        va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=0.3, shrinkB=2.4,
                                                     relpos=rp),
                        annotation_clip=False, zorder=7, **LAB)
    allow_dead_margin(ax, "both", reason="log axes on whole decades; " + SKILL_SHARED)

# ---------------------------------------------------------------------------------------------------
# panel letters
# ---------------------------------------------------------------------------------------------------
LETTER(0.0, T1, "a")
LETTER(51.0, T1, "b")
LETTER(115.6, T1, "c")
LETTER(0.0, T2, "d")
LETTER(0.0, T3, "e")
LETTER(51.0, T3, "f")
LETTER(98.6, T3, "g")
LETTER(0.0, T4, "h")


# ---------------------------------------------------------------------------------------------------
# Extended Data: eight worked examples in the prompt (4 benchmarks of the suite)
# ---------------------------------------------------------------------------------------------------
def ed_examples():
    """Skill with no worked example and with eight, and the paired difference of each model and
    benchmark (data/scores.csv and data/pairs_strict.csv, comparison == examples). Writes
    figures/out/ed_examples.pdf and .png and figures/provenance/ed_examples_values.csv."""
    prov = Provenance()
    ex = PAIRS[PAIRS["comparison"] == "examples"]
    s_all = R.table("scores.csv")
    ex_tests = [c for c in ORDER if c in set(ex["test"])]
    check_equal(len(ex_tests), 4, "benchmarks with worked examples")
    check_equal(len(ex), 11, "pairs with worked examples")
    check_equal(set(ex["verdict"]), {"no difference"}, "verdicts with worked examples")
    rows = [(c, m) for c in ex_tests for m in M7 if ((ex["test"] == c) & (ex["pair"] == m)).any()]
    ROW, GAP = 3.5, 1.9
    AW, A1, A2 = 45.0, 47.0, 101.4
    top = 5.2
    height = ROW * len(rows) + GAP * (len(ex_tests) - 1) + 1.2
    W, H = A2 + AW + 3.4, top + height + 9.6
    f2 = plt.figure(figsize=(W * MM, H * MM))
    axd = {}

    def ax_(key, x, y, w, h):
        a_ = f2.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
        axd[key] = a_
        return a_

    ypos, y = {}, 0.6 + ROW / 2
    for c in ex_tests:
        for m in [m for (cc, m) in rows if cc == c]:
            ypos[(c, m)] = y
            y += ROW
        y += GAP
    a1 = ax_("a", A1, top, AW, height)
    a2 = ax_("b", A2, top, AW, height)
    for a_, ticks, lim, lab in ((a1, [0, 0.5, 1], (-0.04, 1.03), "Skill"),
                                (a2, [-0.4, -0.2, 0, 0.2, 0.4], (-0.44, 0.44), "Score with eight examples minus none")):
        a_.set_ylim(height, 0)
        a_.set_yticks([])
        a_.spines["left"].set_visible(False)
        a_.set_xticks(ticks)
        a_.set_xticklabels([fmt_tick(v) for v in ticks])
        a_.spines["bottom"].set_bounds(min(ticks), max(ticks))
        a_.set_xlim(*lim)
        a_.set_xlabel(lab)
        a_.xaxis.set_minor_locator(NullLocator())
        allow_dead_margin(a_, "both", reason="categorical rows; score axes on round ticks")
    a1.plot([0, 0], [0.2, height - 0.2], color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=1)
    a2.plot([0, 0], [0.2, height - 0.2], color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=1)
    named = set()
    for (c, m), yy in ypos.items():
        zero = s_all[(s_all["test"] == c) & (s_all["model"] == m) & (s_all["condition"] == "record")].iloc[0]
        eight = s_all[(s_all["test"] == c) & (s_all["model"] == m) & (s_all["condition"] == "record with 8 examples")].iloc[0]
        pr = ex[(ex["test"] == c) & (ex["pair"] == m)].iloc[0]
        a1.plot([zero["skill"], eight["skill"]], [yy, yy], color=HUE[m], lw=0.8, zorder=2, solid_capstyle="butt")
        mk = MARK[m]
        a1.plot([zero["skill"]], [yy], ls="none", marker=mk, markersize=3.6 * MS_SCALE[mk], markerfacecolor="white",
                markeredgecolor=HUE[m], markeredgewidth=0.75, zorder=4, clip_on=False)
        a1.plot([eight["skill"]], [yy], ls="none", marker=mk, markersize=3.6 * MS_SCALE[mk], markerfacecolor=HUE[m],
                markeredgecolor=INK, markeredgewidth=0.3, zorder=5, clip_on=False)
        a2.plot([pr["lo"], pr["hi"]], [yy, yy], color=HUE[m], lw=0.75, zorder=2, solid_capstyle="butt")
        a2.plot([pr["diff_better_positive"]], [yy], ls="none", marker=mk, markersize=3.6 * MS_SCALE[mk], markerfacecolor=HUE[m],
                markeredgecolor=INK, markeredgewidth=0.3, zorder=5, clip_on=False)
        name = R.MODEL_LABEL[m] if m not in named else R.MODEL_SHORT[m]        # in full on first use
        named.add(m)
        a1.text(-2.0 / AW, yy, name, transform=a1.get_yaxis_transform(), ha="right", va="center", **LAB)
        prov.add("ed_examples a", c, m, "skill without examples", zero["skill"], source=SRC_SCORES)
        prov.add("ed_examples a", c, m, "skill with eight examples", eight["skill"], source=SRC_SCORES)
        prov.add("ed_examples b", c, m, "paired difference in the benchmark's score, eight examples minus none (positive is better)",
                 pr["diff_better_positive"], pr["lo"], pr["hi"], "data/pairs_strict.csv")
    for c in ex_tests:
        ys = [yy for (cc, _), yy in ypos.items() if cc == c]
        a1.text(-(A1 - 4.4) / AW, sum(ys) / len(ys), wrap_mm(R.NAMES[c], 21), transform=a1.get_yaxis_transform(), ha="left",
                va="center", linespacing=1.0, **LAB)
    kx = 0.0
    for filled, lab in ((False, "No example"), (True, "Eight examples")):
        a1.plot([kx + 1.2 / AW], [1.0 + 3.5 / height], transform=a1.transAxes, ls="none", marker="o", markersize=3.6,
                markerfacecolor=GRAY["400"] if filled else "white", markeredgecolor=INK if filled else GRAY["400"],
                markeredgewidth=0.3 if filled else 0.75, clip_on=False)
        a1.text(kx + 3.0 / AW, 1.0 + 3.5 / height, lab, transform=a1.transAxes, ha="left", va="center", **LAB)
        kx += (3.0 + text_mm(lab) + 3.4) / AW
    for key, x in (("a", 0.0), ("b", A2 - 7.0)):
        t_ = f2.text(x / W, 1.0, key, **{**LABEL_PROPS, "va": "top"})
        t_._ying_panel_letter = True
    R.OUT.mkdir(parents=True, exist_ok=True)
    if DRAFT:
        f2.savefig(R.OUT / "ed_examples_draft.png", dpi=300, facecolor="white")
        print(figure_preflight(f2, axd, verbose=False)["text"])
    else:
        save_figure(f2, str(R.OUT / "ed_examples.pdf"), axes_dict=axd)
        f2.savefig(R.OUT / "ed_examples.png", dpi=300, facecolor="white")
        prov.write(R.PROVENANCE / "ed_examples_values.csv")
    plt.close(f2)
    return prov


def spearman(x, y) -> float:
    """Spearman rank correlation with average ranks for ties."""
    rx, ry = pd.Series(list(x)).rank().to_numpy(), pd.Series(list(y)).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def notes_numbers() -> dict:
    """The numbers quoted in figures/notes/fig5_2026-11-27.md, computed from the tables of this script."""
    out = {}
    out["b"] = {cls: {**HALF[cls], "median_share": float(BEST[(BEST["channel_class"] == cls) & (BEST["n_published"] > 0)]["share"].median())}
                for cls in ("sparse", "dense")}
    out["b"]["by_knowledge_class"] = {reg: level_counts(BEST[BEST["regime"] == reg]) for reg in ("literature", "domain_rules", "zero_entity")}
    out["b"]["dense_with_any"] = {R.NAMES[c]: [int(BEST.loc[c, "n_outranked"]), int(BEST.loc[c, "n_published"]), R.MODEL_LABEL[BEST.loc[c, "model"]]]
                                  for c in DENSE_IDS if BEST.loc[c, "n_published"] > 0 and BEST.loc[c, "share"] > 0}
    out["b"]["no_list"] = [R.NAMES[c] for c in ORDER if BEST.loc[c, "n_published"] == 0]
    out["c"] = {R.MODEL_LABEL[m]: {cls: level_counts(ST[(ST["model"] == m) & (ST["channel_class"] == cls)]) for cls in ("sparse", "dense")}
                for m in M7}
    d = {}
    for c in DENSE_IDS:
        rows = ST[ST["test"] == c]
        pub = PUB[PUB["test"] == c]
        d[R.NAMES[c]] = dict(record=RECORD[c]["label"], models=int(len(rows)), score_min=float(rows["score"].min()), score_max=float(rows["score"].max()),
                             skill_min=float(rows["skill"].min()), skill_max=float(rows["skill"].max()),
                             best_model=R.MODEL_LABEL[BEST.loc[c, "model"]], published=int(len(pub)),
                             published_skill_min=float(pub["skill"].min()) if len(pub) else None,
                             published_skill_median=float(pub["skill"].median()) if len(pub) else None,
                             published_skill_max=float(pub["skill"].max()) if len(pub) else None,
                             metric=str(T.loc[c, "metric"]))
    out["d"] = d
    listed = [c for c in DENSE_IDS if BEST.loc[c, "n_published"] > 0]
    gap = [float(PUB[PUB["test"] == c]["skill"].median() - BEST.loc[c, "skill"]) for c in listed]
    out["d_summary"] = dict(dense_with_list=len(listed), median_gap_to_median_specialist=float(np.median(gap)),
                            below_weakest_specialist=int(sum(BEST.loc[c, "skill"] < PUB[PUB["test"] == c]["skill"].min() for c in listed)))
    # the same distance for both record classes (the rule of d_summary): median specialist minus best model, in skill
    out["gap_by_class"] = {}
    for cls in ("sparse", "dense"):
        ids = [c for c in ORDER if T.loc[c, "channel_class"] == cls and BEST.loc[c, "n_published"] > 0]
        g_ = [float(PUB[PUB["test"] == c]["skill"].median() - BEST.loc[c, "skill"]) for c in ids]
        out["gap_by_class"][cls] = dict(benchmarks=len(ids), median_specialist_minus_best=float(np.median(g_)),
                                        best_above_median_specialist=int(sum(v <= 0 for v in g_)))
    out["g_steps_all"] = {pair: {**STEP_COUNTS[pair], "source": STEP_SRC[pair]} for fam in STEPS for pair in STEPS[fam]}
    out["e_sparse_quarters"] = [dict(n=len(q), length_from=float(RECLEN[q[0]]), length_to=float(RECLEN[q[-1]]),
                                     median_share=float(np.median([BEST.loc[c, "share"] for c in q]))) for q in E_BINS]
    e_ids = [c for c in TEXT_IDS if BEST.loc[c, "n_published"] > 0]
    e_sparse = [c for c in e_ids if T.loc[c, "channel_class"] == "sparse"]
    out["e"] = dict(text_benchmarks=len(TEXT_IDS), with_list=len(e_ids),
                    spearman_all=spearman([RECLEN[c] for c in e_ids], [BEST.loc[c, "share"] for c in e_ids]),
                    sparse_with_list=len(e_sparse),
                    spearman_sparse=spearman([RECLEN[c] for c in e_sparse], [BEST.loc[c, "share"] for c in e_sparse]),
                    length_min=float(min(RECLEN[c] for c in TEXT_IDS)), length_max=float(max(RECLEN[c] for c in TEXT_IDS)),
                    sparse_length_max=float(max(RECLEN[c] for c in TEXT_IDS if T.loc[c, "channel_class"] == "sparse")),
                    dense_text_lengths={R.NAMES[c]: RECLEN[c] for c in TEXT_IDS if T.loc[c, "channel_class"] == "dense"},
                    longest_at_share_one=[R.NAMES[e_all], RECLEN[e_all]],
                    sparse_over_5000={R.NAMES[c]: [RECLEN[c], float(BEST.loc[c, "share"]) if BEST.loc[c, "n_published"] > 0 else None]
                                      for c in TEXT_IDS if T.loc[c, "channel_class"] == "sparse" and RECLEN[c] > 5000})
    f = {}
    for c in IMAGE_IDS:
        rows = ST[(ST["test"] == c) & ST["model"].isin(VISION)]
        f[R.NAMES[c]] = dict(side=int(sides[c]), size=RECORD[c]["label"], skill_min=float(rows["skill"].min()), skill_median=float(rows["skill"].median()),
                             skill_max=float(rows["skill"].max()),
                             share_best=float(BEST.loc[c, "share"]) if BEST.loc[c, "n_published"] > 0 else None)
    out["f"] = f
    out["f_summary"] = dict(spearman_side_median_skill=spearman([sides[c] for c in IMAGE_IDS],
                                                                [ST[(ST["test"] == c) & ST["model"].isin(VISION)]["skill"].median() for c in IMAGE_IDS]),
                            median_skill_28=float(ST[ST["test"].isin(by_side[28]) & ST["model"].isin(VISION)]["skill"].median()),
                            models=[R.MODEL_LABEL[m] for m in VISION])
    out["g"] = {fam: dict(median={R.MODEL_LABEL[m]: float(GEN[fam]["median"][m]) for m in GEN[fam]["line"]}, n_common=GEN[fam]["n_common"],
                          steps={pair: STEP_COUNTS[pair] for pair in STEPS[fam]},
                          rose={f"{R.MODEL_LABEL[GEN[fam]['line'][0]]} to {R.MODEL_LABEL[GEN[fam]['line'][-1]]}":
                                [int((GEN[fam]["skill"][GEN[fam]["line"][-1]] > GEN[fam]["skill"][GEN[fam]["line"][0]]).sum()), int(len(GEN[fam]["skill"]))]},
                          dense_lines=[R.NAMES[c] for c in GEN[fam]["skill"].index if T.loc[c, "channel_class"] == "dense"])
                for fam in GEN}
    out["h"] = {R.MODEL_LABEL[m]: MODEL_MEDIAN[m] for m in M7}
    out["h_summary"] = dict(pairs=int(len(BUDGET)), spearman_tokens_skill=spearman(BUDGET["tokens"], BUDGET["skill"]),
                            spearman_seconds_skill=spearman(BUDGET["seconds"], BUDGET["skill"]),
                            within_model_spearman_tokens_skill={R.MODEL_LABEL[m]: spearman(BUDGET[BUDGET["model"] == m]["tokens"], BUDGET[BUDGET["model"] == m]["skill"]) for m in M7},
                            below_axis=[[R.NAMES[r["test"]], R.MODEL_LABEL[r["model"]], float(r["skill"])] for _, r in BUDGET[BUDGET["skill"] < H_FLOOR].iterrows()])
    return out


# ---------------------------------------------------------------------------------------------------
# write
# ---------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    R.OUT.mkdir(parents=True, exist_ok=True)
    if NO_TINT:
        fig.savefig(NO_TINT, dpi=300, facecolor="white")
        sys.exit(0)
    if DRAFT:
        fig.savefig(R.OUT / "fig5_draft.png", dpi=300, facecolor="white")
        rep = figure_preflight(fig, AXD, verbose=False)
        print(rep["text"])
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        print(f"content box (mm): x {bb.x0 * 25.4:.2f} to {bb.x1 * 25.4:.2f}, y {bb.y0 * 25.4:.2f} to {bb.y1 * 25.4:.2f}; "
              f"page {bb.width * 25.4 + 1.016:.2f} by {bb.height * 25.4 + 1.016:.2f}")
        rr = fig.canvas.get_renderer()
        for a_ in fig.findobj(lambda o: hasattr(o, "get_window_extent") and getattr(o, "get_visible", lambda: True)()):
            try:
                e_ = a_.get_window_extent(rr)
            except Exception:
                continue
            if e_.width <= 0 or e_.height <= 0 or a_ is fig or a_ is fig.patch or type(a_).__name__ == "Line2D":
                continue
            if e_.x0 < -0.5 or e_.y0 < -0.5 or e_.x1 > fig.bbox.width + 0.5 or e_.y1 > fig.bbox.height + 0.5:
                print("  outside the canvas:", type(a_).__name__, repr(getattr(a_, "get_text", lambda: "")())[:40],
                      [round(v / fig.dpi * 25.4, 2) for v in (e_.x0, e_.y0, e_.x1, e_.y1)])
        print("rows in provenance:", len(PROV.rows), "| pairs below the skill axis in h:", n_below)
        if os.environ.get("ED"):
            ed_examples()
        sys.exit(0)
    prov_path = PROV.write(R.PROVENANCE / "fig5_values.csv")
    save_figure(fig, str(R.OUT / "fig5.pdf"), axes_dict=AXD)
    fig.savefig(R.OUT / "fig5.png", dpi=300, facecolor="white")
    print("wrote", R.OUT / "fig5.pdf", "and", prov_path, "| rows:", len(PROV.rows), "| below the skill axis in h:", n_below)
    try:
        (R.PROVENANCE / "fig5_notes_numbers.json").write_text(json.dumps(notes_numbers(), indent=1, default=float))
    except OSError as exc:
        raise SystemExit(f"could not write the numbers for the notes: {exc}")
    ed = ed_examples()
    print("wrote", R.OUT / "ed_examples.pdf", "| rows:", len(ed.rows))
