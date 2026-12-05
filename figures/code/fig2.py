"""RawSci-Bench Figure 2: general language models among published specialists.

Nine lettered panels on a hand-set millimetre grid (183 mm wide, at most 170 mm tall); revised after review
round 1 (notes/fig2_2026-11-27.md, section "Round 1 changes"). The hero (b) draws
every published specialist score of the verified list (1,667 scores on 48 benchmarks) as one tick per score
in skill units, with the seven frontier models on top, for all 54 benchmarks in the order of
rawsci_common.tests(). The matrix (c) shares its rows. Benchmarks run down the page with names on the left:
a quick render of both orientations showed that names set horizontally at 7 pt stay legible at a 2.6 mm
pitch, while names rotated under 54 columns needed 27 mm of height and a 3.0 mm pitch.

Sources (read only; nothing is simulated, interpolated or typed in)
  a  first benchmark of the display order (rawsci_common.tests()), its published specialists
     (rawsci_common.published()) and the lowest- and highest-scoring of the seven models (rawsci_common.standing()).
  b  rawsci_common.published() (workers/nature-2026-11-27/specialist-lists/output/published_specialists.csv),
     rawsci_common.standing() (data/scores.csv, data/tests.csv), record class from rawsci_common.tests().
  c  rawsci_common.standing(): share of published specialists a model equals or betters; best of seven is
     the best record score per benchmark (rawsci_common.best_of()) placed in the same list.
  d  counts of benchmarks by that share, per model and for the best of seven; every count is checked
     against data/paper_numbers.md.
  e  the same shares as cumulative step curves.
  f  best of seven against the median published specialist (rawsci_common.protocol(), checked against the
     median of the list), both in skill units, with Claude Fable 5.2 alone on the same benchmarks; the two
     benchmarks farthest above and the two farthest below the identity line are named.
  g-i  the benchmark with the most published specialists in each of the three domains with the most
     benchmarks, in the benchmark's own metric.

Every plotted number is written to figures/provenance/fig2_values.csv.
ed_same_unit() draws all 100 rows of data/paired_specialist.csv for the Extended Data
(figures/out/ed_same_unit.pdf and .png, values in figures/provenance/ed_same_unit_values.csv).

Run: MPLBACKEND=Agg /opt/homebrew/bin/python3 -I figures/code/fig2.py
     DRAFT=1 skips the gate and writes out/fig2_draft.png; ED=only draws the Extended Data figure alone.
"""
from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rawsci_common as R  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

from nature_figure_utils import (  # noqa: E402
    retro_style, save_figure, figure_preflight, allow_dead_margin, allow_device, mark_pictorial,
    GRAY, PLUM, INK, TYPE, LABEL_PROPS,
)

retro_style()
FS = TYPE["tick"]                      # 7 pt for every label; panel letters keep the house size
FS_IN = TYPE["annotation"]             # 6 pt, only for a value inside a bar
plt.rcParams.update({"axes.labelsize": FS, "axes.labelpad": 2.0, "xtick.major.pad": 1.8,
                     "ytick.major.pad": 1.8, "xtick.major.size": 2.2, "ytick.major.size": 2.2})
MM = 1 / 25.4
PT = 72 / 25.4                         # points per millimetre
MINUS = "−"
DRAFT = bool(os.environ.get("DRAFT"))
ED_MODE = os.environ.get("ED", "")

# token record: every colour is a role of rawsci_common.ROLE or a shade of the plum outcome family
SPEC = GRAY["400"]                     # a published specialist (grey and ink = specialists and baselines)
NONE = GRAY["100"]                     # a model that equals or betters no published specialist
SPARSE, DENSE = R.ROLE["sparse"], R.ROLE["dense"]
# the ramp starts at plum 200 just above 0, so a share of 1 in 427 is not read as grey (round 1); its stops are
# the colours of the count classes of d: at least one = 200, at least half = 300, all = 500
SHARE_CMAP = LinearSegmentedColormap.from_list(
    "share", [(0.0, PLUM["200"]), (0.5, PLUM["300"]), (0.75, PLUM["400"]), (1.0, PLUM["500"])])
LEVEL_COLOR = {"all": PLUM["500"], "half": PLUM["300"], "one": PLUM["200"], "none": NONE}
LEVEL_LABEL = {"none": "None", "all": "All", "half": "At least half", "one": "At least one"}
MS = {"o": 3.2, "s": 2.9, "D": 2.7}    # marker sizes (pt) that give the three shapes the same visual weight
BEST = "Best of seven"
LAB = dict(fontsize=FS, color=INK)

SRC_PUB = "workers/nature-2026-11-27/specialist-lists/output/published_specialists.csv"
SRC_PROTO = "workers/nature-2026-11-27/specialist-lists/output/benchmark_protocol.csv"
SRC_SCORES = "data/scores.csv"
SRC_TESTS = "data/tests.csv"
SRC_PAIRED = "data/paired_specialist.csv"


# ---------------------------------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------------------------------
def need(path: Path) -> Path:
    if not Path(path).exists():
        raise SystemExit(f"Cannot proceed - required data file not found: {path}")
    return Path(path)


def check_close(a, b, what, tol=6e-4):
    if a is None or b is None or abs(float(a) - float(b)) > tol:
        raise AssertionError(f"cross-check failed for {what}: {a} vs {b}")


def check_equal(a, b, what):
    if a != b:
        raise AssertionError(f"cross-check failed for {what}: {a} vs {b}")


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


def fmt_tick(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s.replace("-", MINUS)


def glyph(ax, x, y, model, ms_scale=1.0, z=5, transform=None, filled=True):
    """The mark of one model: its developer's hue and shape."""
    mk = R.MODEL_MARKER[model]
    kw = dict(transform=transform) if transform is not None else {}
    return ax.plot([x], [y], ls="none", marker=mk, markersize=MS[mk] * ms_scale,
                   markerfacecolor=R.ROLE[model] if filled else "white",
                   markeredgecolor=INK if filled else R.ROLE[model],
                   markeredgewidth=0.3 if filled else 0.8, zorder=z, clip_on=False, **kw)[0]


def paper_numbers() -> dict:
    """Counts of data/paper_numbers.md that this figure prints or draws."""
    txt = need(R.DATA / "paper_numbers.md").read_text()
    out = {}
    pat = (r"^- (.+?): outranks every published specialist on (\d+) of (\d+), at least half on (\d+), "
           r"at least one on (\d+), none on (\d+); median share outranked ([\d.]+); (\d+) of (\d+) published")
    for m in re.finditer(pat, txt, re.M):
        out[m.group(1)] = dict(all=int(m.group(2)), n=int(m.group(3)), half=int(m.group(4)), one=int(m.group(5)),
                               none=int(m.group(6)), median=float(m.group(7)), scores=int(m.group(8)),
                               total=int(m.group(9)))
    m = re.search(r"- (\d+) published specialist scores on (\d+) benchmarks \((\d+) to (\d+) per benchmark, "
                  r"median ([\d.]+)\)", txt)
    if not m or len(out) != 8:
        raise SystemExit("Cannot proceed - data/paper_numbers.md does not hold the specialist counts")
    out["_list"] = dict(scores=int(m.group(1)), benchmarks=int(m.group(2)), lo=int(m.group(3)),
                        hi=int(m.group(4)), median=float(m.group(5)))
    m = re.search(r"Paired with the strongest specialist's released predictions on the sampled units: (\d+) "
                  r"benchmarks, (\d+) model and benchmark pairs, verdicts \{'worse': (\d+), 'no difference': (\d+), "
                  r"'better': (\d+)\}", txt)
    if not m:
        raise SystemExit("Cannot proceed - data/paper_numbers.md does not hold the same-unit counts")
    out["_paired"] = dict(benchmarks=int(m.group(1)), pairs=int(m.group(2)), worse=int(m.group(3)),
                          same=int(m.group(4)), better=int(m.group(5)))
    return out


# ---------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------
R.self_check()
PN = paper_numbers()
T = R.tests()
TI = T.set_index("test")
TESTS = list(T["test"])
PUB = R.published()
ST = R.standing()
PROTO = R.protocol().set_index("test")
SKILL = ST.pivot(index="test", columns="model", values="skill")
SHARE = ST.pivot(index="test", columns="model", values="share")
SCORE = ST.pivot(index="test", columns="model", values="score")
NOUT = ST.pivot(index="test", columns="model", values="n_outranked")
PUB_BY = {tid: d.sort_values("score", ascending=(TI.loc[tid, "direction"] == "lower")).reset_index(drop=True)
          for tid, d in PUB.groupby("test")}          # best first
N_PUB = {tid: len(PUB_BY[tid]) if tid in PUB_BY else 0 for tid in TESTS}
LISTED = [tid for tid in TESTS if N_PUB[tid] > 0]

check_equal(len(T), 54, "number of benchmarks")
check_equal(len(PUB), PN["_list"]["scores"], "published specialist scores")
check_equal(len(LISTED), PN["_list"]["benchmarks"], "benchmarks with a published list")
check_equal(min(N_PUB[t] for t in LISTED), PN["_list"]["lo"], "shortest list")
check_equal(max(N_PUB[t] for t in LISTED), PN["_list"]["hi"], "longest list")
check_close(float(np.median([N_PUB[t] for t in LISTED])), PN["_list"]["median"], "median list length")
for tid in TESTS:
    check_equal(N_PUB[tid], 0 if PROTO.loc[tid, "protocol"] == "different protocol" else int(PROTO.loc[tid, "n_included"]), f"list length of {tid}")
    if N_PUB[tid]:
        check_close(float(np.median(PUB_BY[tid]["score"])), PROTO.loc[tid, "median"], f"list median of {tid}", tol=1e-9)

# best of seven: the best record score per benchmark, placed in the same list
BEST_ROW = R.best_of().set_index("test")
BEST_SHARE, BEST_NOUT, BEST_SKILL, BEST_MODEL = {}, {}, {}, {}
for tid in TESTS:
    r = BEST_ROW.loc[tid]
    BEST_MODEL[tid] = r["model"]
    BEST_SKILL[tid] = R.skill(TI.loc[tid], r["score"])
    check_close(BEST_SKILL[tid], np.nanmax(SKILL.loc[tid].to_numpy(float)), f"best skill of {tid}", tol=1e-9)
    if N_PUB[tid]:
        k, n = R.outranked(tid, r["score"])
        BEST_NOUT[tid], BEST_SHARE[tid] = int(k), k / n
        check_close(BEST_SHARE[tid], np.nanmax(SHARE.loc[tid].to_numpy(float)), f"best share of {tid}", tol=1e-12)


def level_counts(shares: dict, nout: dict) -> dict:
    tids = [t for t in shares if not pd.isna(shares[t])]
    return dict(n=len(tids), all=sum(shares[t] == 1.0 for t in tids), half=sum(shares[t] >= 0.5 for t in tids),
                one=sum(nout[t] >= 1 for t in tids), none=sum(nout[t] == 0 for t in tids),
                median=float(np.median([shares[t] for t in tids])))


ROWS = [BEST] + R.FRONTIER             # the order of the matrix columns, the count rows and the curves
SHARES = {BEST: BEST_SHARE}
NOUTS = {BEST: BEST_NOUT}
for model in R.FRONTIER:
    SHARES[model] = {t: SHARE.loc[t, model] for t in LISTED if not pd.isna(SHARE.loc[t, model])}
    NOUTS[model] = {t: int(NOUT.loc[t, model]) for t in SHARES[model]}
COUNTS = {k: level_counts(SHARES[k], NOUTS[k]) for k in ROWS}
for key in ROWS:
    ref = PN[BEST if key == BEST else R.MODEL_LABEL[key]]
    for q in ("n", "all", "half", "one", "none"):
        check_equal(int(COUNTS[key][q]), ref[q], f"{key} {q} against data/paper_numbers.md")
    check_close(COUNTS[key]["median"], ref["median"], f"{key} median share", tol=6e-4)
    got = sum(NOUTS[key].values()) if key != BEST else sum(BEST_NOUT.values())
    check_equal(int(got), ref["scores"], f"{key} published scores outranked")

PROV = Provenance()


# ---------------------------------------------------------------------------------------------------
# Extended Data: same-unit paired comparisons (all 100 rows of data/paired_specialist.csv)
# ---------------------------------------------------------------------------------------------------
def ed_same_unit():
    """Paired difference between each model and the specialist whose own predictions on the sampled units
    are public, in skill units (native difference divided by best possible minus trivial baseline), with
    the stored 95% interval. A filled mark has an interval that excludes zero."""
    p = R.table("paired_specialist.csv").copy()
    check_equal(len(p), PN["_paired"]["pairs"], "paired rows")
    check_equal(p["test"].nunique(), PN["_paired"]["benchmarks"], "paired benchmarks")
    vc = p["verdict"].value_counts()
    for verdict, key in (("worse", "worse"), ("no difference", "same"), ("better", "better")):
        check_equal(int(vc.get(verdict, 0)), PN["_paired"][key], f"paired verdict {verdict}")
    for _, r in p.iterrows():           # the stored verdict must agree with the stored interval
        excl = (r["lo"] > 0) or (r["hi"] < 0)
        check_equal(bool(excl), r["verdict"] != "no difference", f"verdict of {r['test']} {r['model']}")
    den = {t: abs(R.best_value(TI.loc[t, "direction"]) - float(TI.loc[t, "floor"])) for t in p["test"].unique()}
    order = [t for t in TESTS if t in den]
    prov = Provenance()

    pitch, gap, head, foot = 1.22, 1.75, 10.4, 8.2
    w_mm = 119.0
    body_h = len(p) * pitch + len(order) * gap
    h_mm = head + body_h + foot
    f2 = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    fx = 34.5
    fw = w_mm - fx - 0.8
    key = f2.add_axes([0, 1 - head / h_mm, 1, head / h_mm])
    key.set_xlim(0, w_mm)
    key.set_ylim(head, 0)
    key.set_axis_off()
    mark_pictorial(key)
    ax = f2.add_axes([fx / w_mm, 1 - (head + body_h) / h_mm, fw / w_mm, body_h / h_mm])
    xlo, xhi = -1.2, 0.52
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(body_h, 0)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 0.6 * PT))
    xt = [-1.0, -0.5, 0, 0.5]
    ax.set_xticks(xt)
    ax.set_xticklabels([fmt_tick(v) for v in xt])
    ax.spines["bottom"].set_bounds(xt[0], xt[-1])
    ax.set_xlabel("Model minus specialist model on the same units (normalized score)")
    ax.plot([0, 0], [0, body_h], color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=1)
    y, centres = 0.0, []
    for tid in order:
        d = p[p["test"] == tid].set_index("model")
        models = [m for m in R.FRONTIER if m in d.index]
        check_equal(len(models), len(d), f"models of {tid}")
        y0 = y + gap / 2
        for i, m in enumerate(models):
            r = d.loc[m]
            yy = y0 + (i + 0.5) * pitch
            v, lo, hi = (r["model_minus_spec_better_pos"] / den[tid], r["lo"] / den[tid], r["hi"] / den[tid])
            ax.plot([lo, hi], [yy, yy], color=R.ROLE[m], lw=0.75, solid_capstyle="butt", zorder=3)
            glyph(ax, v, yy, m, ms_scale=0.8, z=4, filled=r["verdict"] != "no difference")
            name = R.NAMES[tid]
            prov.add("ED same unit", name, R.MODEL_LABEL[m], "paired difference, model minus specialist (skill)",
                     v, lo, hi, SRC_PAIRED)
            prov.add("ED same unit", name, R.MODEL_LABEL[m],
                     "paired difference in the benchmark metric (positive favours the model)",
                     r["model_minus_spec_better_pos"], r["lo"], r["hi"], SRC_PAIRED)
            prov.add("ED same unit", name, R.MODEL_LABEL[m], "units", int(r["units"]), source=SRC_PAIRED)
            prov.add("ED same unit", name, R.MODEL_LABEL[m], "verdict (1 better, 0 no difference, -1 worse)",
                     {"better": 1, "no difference": 0, "worse": -1}[r["verdict"]], source=SRC_PAIRED)
        centres.append(y0 + len(models) * pitch / 2)
        prov.add("ED same unit", R.NAMES[tid], str(d["specialist"].iloc[0]), "specialist score on the sampled units",
                 float(d["specialist_on_sample"].iloc[0]), source=SRC_PAIRED)
        y += gap + len(models) * pitch
    ax.set_yticks(centres)
    ax.set_yticklabels([R.NAMES[t] for t in order])
    ax.tick_params(axis="y", length=0, pad=1.6 * PT)
    # key: the seven marks, and filled against open
    kx, ky = 0.8, 1.6
    for j, m in enumerate(R.FRONTIER):
        if j == 4:
            kx, ky = 0.8, 4.5
        glyph(key, kx + 0.9, ky, m, ms_scale=0.9)
        key.text(kx + 2.4, ky, R.MODEL_LABEL[m], ha="left", va="center", **LAB)
        kx += 2.4 + _text_mm(R.MODEL_LABEL[m]) + 2.4
    kx += 3.0
    for filled, label in ((True, "Interval excludes zero"), (False, "Interval includes zero")):
        key.plot([kx + 0.9], [ky], ls="none", marker="o", markersize=MS["o"] * 0.9,
                 markerfacecolor=GRAY["400"] if filled else "white", markeredgecolor=INK if filled else GRAY["400"],
                 markeredgewidth=0.3 if filled else 0.8, clip_on=False)
        key.text(kx + 2.4, ky, label, ha="left", va="center", **LAB)
        kx, ky = kx, ky + 2.9
    allow_dead_margin(ax, "x", reason="one skill axis for sixteen benchmarks; intervals reach both ends")
    allow_device(ax, "panel-text-words", reason="sixteen benchmark names")
    prov.write(R.PROVENANCE / "ed_same_unit_values.csv")
    R.OUT.mkdir(parents=True, exist_ok=True)
    axd2 = {"a": ax, "key": key}
    if DRAFT:
        print(figure_preflight(f2, axd2, verbose=False)["text"])
        f2.savefig(R.OUT / "ed_same_unit_draft.png", dpi=300, facecolor="white")
    else:
        save_figure(f2, str(R.OUT / "ed_same_unit.pdf"), axes_dict=axd2)
        f2.savefig(R.OUT / "ed_same_unit.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(f2)
    return prov


_FP = None


def _text_mm(s: str, size=FS) -> float:
    """Width in millimetres of a string set at `size` points in the figure font."""
    global _FP
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    if _FP is None or _FP.get_size_in_points() != size:
        _FP = FontProperties(family=plt.rcParams["font.sans-serif"][0], size=size)
    return TextPath((0, 0), s, prop=_FP).get_extents().width / PT


if ED_MODE == "only":
    ed = ed_same_unit()
    print("wrote the Extended Data figure | rows:", len(ed.rows))
    sys.exit(0)

# ---------------------------------------------------------------------------------------------------
# canvas: millimetres from the top-left corner
# ---------------------------------------------------------------------------------------------------
W_MM, H_MM = 181.9, 169.0      # the saved page adds 0.5 mm on each side: 183 mm by at most 170 mm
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
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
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
    ax.minorticks_off()


def guide(ax, x=None, y=None, lo=None, hi=None, z=0.6):
    kw = dict(color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=z, solid_capstyle="butt")
    if x is not None:
        ax.plot([x, x], [lo, hi], **kw)
    else:
        ax.plot([lo, hi], [y, y], **kw)


def tile(ax, x, y, w, h, share):
    """One matrix cell: grey for no specialist equalled or bettered, the plum ramp above that."""
    ax.add_patch(Rectangle((x, y), w, h, fc=NONE if share == 0 else SHARE_CMAP(float(share)), ec="none", zorder=2))


# ---------------------------------------------------------------------------------------------------
# geometry (round 1: per-model lanes, a break left of the skill axis, record class as the domain bar,
# developer groups and an outlined best-of-seven column in c, the colour scale under c)
# ---------------------------------------------------------------------------------------------------
LCOL = 64.0                     # width of the left column (a, d to i)
X0 = 66.6                       # left edge of the hero block
HEAD = 15.6                     # keys and matrix column names above the first row
PITCH, GROUP_GAP, PADY = 2.54, 0.95, 0.4
# the gap before the last group is wider so that its rotated name, longer than its six rows, starts in the gap;
# the two-row group is named horizontally beside its rows
GAP_BEFORE = {"Earth, space and physical systems": 2.2}
DOM_LX, DOM_X, DOM_W = 1.25, 2.55, 1.15   # rotated domain name; the record-class bar that brackets each domain
NAME_R = 35.2                   # right edge of the benchmark names, from X0
N_R = 40.4                      # right edge of the list-length column
SX = 42.0                       # left edge of the skill strip
CELL, BEST_GAP, DEV_GAP = PITCH, 0.55, 0.4
C_RIGHT = 180.9                 # right edge of the matrix (absolute); the saved page adds 0.5 mm
COL_X = []                      # left edge of each matrix column, from X0
_x = 0.0
for j, key in enumerate([BEST] + R.FRONTIER):
    if j == 1:
        _x += BEST_GAP
    elif j > 1 and R.developer(key) != R.developer(R.FRONTIER[j - 2]):
        _x += DEV_GAP
    COL_X.append(_x)
    _x += CELL
C_W = _x
MX = C_RIGHT - X0 - C_W         # left edge of the matrix, from X0
COL_X = [MX + c for c in COL_X]
SW = MX - 1.7 - SX              # width of the skill strip
ZONE = 6.0                      # millimetres left of the break that hold the values below the axis
AX_LO, XHI = -0.25, 1.035       # the axis proper, and the right end of the strip
K = (SW - ZONE) / (XHI - AX_LO)  # millimetres per skill unit
XLO = AX_LO - ZONE / K
CLIP = AX_LO
LX, LW = 12.0, 52.0             # plot left edge and width of the panels of the left column

ROW_Y, y_cursor, last_dom = {}, 0.0, None
GROUPS = []                     # (domain, first row top, last row bottom)
for tid in TESTS:
    dom = str(TI.loc[tid, "domain"])
    if last_dom is not None and dom != last_dom:
        y_cursor += GAP_BEFORE.get(dom, GROUP_GAP)
    if dom != last_dom:
        GROUPS.append([dom, y_cursor, y_cursor])
    ROW_Y[tid] = y_cursor + PITCH / 2
    y_cursor += PITCH
    GROUPS[-1][2] = y_cursor
    last_dom = dom
ROWS_H = y_cursor
check_equal([sum(str(TI.loc[t, "domain"]) == g[0] for t in TESTS) for g in GROUPS], [15, 15, 4, 12, 2, 6],
            "benchmarks per domain")


def tick_segments(xs_mm, y, half, min_gap, sep=0.08):
    """Vertical tick segments for a short list. Ticks closer than `min_gap` (mm) form a cluster, and a cluster of
    k ticks shares the row height in k stacked pieces, so every published specialist stays countable."""
    order = np.argsort(xs_mm)
    xs = np.asarray(xs_mm, float)[order]
    clusters, cur = [], [0]
    for i in range(1, len(xs)):
        if xs[i] - xs[cur[0]] < min_gap:              # within min_gap of the first tick of the cluster
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    if len(xs):
        clusters.append(cur)
    segs = []
    for cl in clusters:
        k = len(cl)
        h = 2 * half / k
        for j, i in enumerate(cl):
            y0 = y - half + j * h + (sep if k > 1 else 0.0)
            y1 = y - half + (j + 1) * h - (sep if k > 1 else 0.0)
            segs.append((xs[i], y0, y1))
    return segs, max(len(c) for c in clusters) if clusters else 0


# ---------------------------------------------------------------------------------------------------
# a  how one benchmark is read: the first benchmark of the display order
# ---------------------------------------------------------------------------------------------------
A_W, A_H = LCOL, 23.2
axa = MMAX("a", 0.0, 0.0, A_W, A_H)
A_TID = TESTS[0]
_a_rank = SKILL.loc[A_TID, R.FRONTIER].sort_values(ascending=False, kind="stable")
A_MODELS = [_a_rank.index[-1], _a_rank.index[0]]      # rule (round 1): the lowest- and the highest-scoring model
check_equal(A_MODELS[1], BEST_MODEL[A_TID], "best model of the inset benchmark")
ax0, ax1, ay = LX + 5.0, LX + LW - 0.6, 9.2   # room for the two-line "Normalized score" label
a_x = lambda s: ax0 + (ax1 - ax0) * s                 # noqa: E731
axa.text(5.2, 1.5, R.NAMES[A_TID], ha="left", va="center", **LAB)
axa.text(ax0 - 1.6, ay, "Normalized\nscore", linespacing=1.05, ha="right", va="center", **LAB)
axa.plot([ax0, ax1], [ay, ay], color=INK, lw=0.8, solid_capstyle="butt", zorder=2)
for xe, lab in ((ax0, "0"), (ax1, "1")):
    axa.plot([xe, xe], [ay - 2.0, ay + 1.0], color=INK, lw=0.8, solid_capstyle="butt", zorder=2)
    axa.text(xe, ay + 2.4, lab, ha="center", va="center", **LAB)
axa.text(ax0, 5.0, "Trivial baseline", ha="left", va="center", **LAB)
axa.text(ax1, 5.0, "Best possible value", ha="right", va="center", **LAB)
segs, a_stack = tick_segments([a_x(v) for v in PUB_BY[A_TID]["skill"]], ay - 0.1, 1.7, 0.6, sep=0.3)
check_equal(len(segs), N_PUB[A_TID], "ticks drawn in a")
for xx, y0, y1 in segs:
    axa.plot([xx, xx], [y0, y1], color=SPEC, lw=0.7, solid_capstyle="butt", zorder=3)
for _, r in PUB_BY[A_TID].iterrows():
    PROV.add("a", R.NAMES[A_TID], r["model"], "published specialist, skill", r["skill"], source=SRC_PUB)
first_tick = a_x(PUB_BY[A_TID]["skill"].min())
A_SH = LX + LW - 9.0                                  # share swatch column
axa.text(A_SH, 16.5, "Proportion", ha="left", va="center", **LAB)
for j, m in enumerate(A_MODELS):
    s = SKILL.loc[A_TID, m]
    k, n = int(NOUT.loc[A_TID, m]), N_PUB[A_TID]
    check_equal(int((PUB_BY[A_TID]["skill"] <= s + 1e-12).sum()), k, f"specialists under the bracket of {m}")
    glyph(axa, a_x(s), ay, m, ms_scale=1.15, z=6)
    yb = ay + 2.2 + 2.6 * j                          # bracket over the specialists equalled or bettered
    axa.plot([first_tick, first_tick, a_x(s), a_x(s)], [yb - 0.6, yb, yb, yb - 0.6],
             color=R.ROLE[m], lw=0.8, solid_capstyle="butt", solid_joinstyle="miter", zorder=4)
    axa.text(first_tick - 0.8, yb, f"{k} of {n}", ha="right", va="center", **LAB)
    yr = 19.1 + 2.8 * j
    glyph(axa, 6.6, yr, m, ms_scale=1.15)
    axa.text(8.4, yr, R.MODEL_LABEL[m], ha="left", va="center", **LAB)
    tile(axa, A_SH, yr - 1.2, 2.4, 2.4, k / n)
    axa.text(A_SH + 3.2, yr, fmt_tick(round(k / n, 2)), ha="left", va="center", **LAB)
    check_close(k / n, SHARE.loc[A_TID, m], f"inset share of {m}", tol=1e-12)
    PROV.add("a", R.NAMES[A_TID], R.MODEL_LABEL[m], "skill", s, source=SRC_SCORES)
    PROV.add("a", R.NAMES[A_TID], R.MODEL_LABEL[m], "published specialists equalled or bettered", k, source=SRC_PUB)
    PROV.add("a", R.NAMES[A_TID], R.MODEL_LABEL[m], "share of published specialists matched or exceeded", k / n,
             source=SRC_PUB)

# ---------------------------------------------------------------------------------------------------
# b  every published specialist score and the seven models, 54 benchmarks;  c  the matrix on the same rows
# ---------------------------------------------------------------------------------------------------
KEY = MMAX("b_key", X0, 0.0, MX - 4.6, 11.6)


def key_row(entries, y, x=4.9, gap=2.2):
    for kind, arg, label in entries:
        if kind == "model":
            glyph(KEY, x + 0.8, y, arg, z=4)
        else:
            KEY.add_patch(Rectangle((x + 0.2, y - 0.95), DOM_W, 1.9, fc=arg, ec="none", zorder=3))
        KEY.text(x + 2.3, y, label, ha="left", va="center", **LAB)
        x += 2.3 + _text_mm(label) + gap
    return x


rows_x = [key_row([("model", m, R.MODEL_LABEL[m]) for m in R.FRONTIER if R.developer(m) == dev], 1.6 + 2.75 * i)
          for i, dev in enumerate(("Claude", "GPT", "Gemini"))]
rows_x.append(key_row([("class", SPARSE, R.CHANNEL_LABEL["sparse"] + " record"),
                       ("class", DENSE, R.CHANNEL_LABEL["dense"] + " record")], 1.6 + 2.75 * 3))
if 4.9 + max(rows_x) > MX - 4.6:
    raise AssertionError("the key of b runs into the matrix header")

# the strip; names are its tick labels, and everything else on the rows is drawn in millimetres from (X0, 0)
axb = AX("b", X0 + SX, HEAD - PADY, SW, ROWS_H + 2 * PADY)
BT = Affine2D().translate(X0, -H_MM).scale(1 / W_MM, -1 / H_MM) + fig.transFigure
axb.patch.set_alpha(0)
axb.set_xlim(XLO, XHI)
axb.set_ylim(ROWS_H + PADY, -PADY)
for s in ("left", "right", "top"):
    axb.spines[s].set_visible(False)
axb.spines["bottom"].set_position(("outward", 0.3 * PT))
xt = [-0.25, 0, 0.25, 0.5, 0.75, 1.0]
axb.set_xticks(xt)
axb.set_xticklabels([fmt_tick(v) for v in xt])
axb.spines["bottom"].set_bounds(xt[0], xt[-1])
axb.set_yticks([ROW_Y[t] for t in TESTS])
axb.set_yticklabels([R.NAMES[t] for t in TESTS])
axb.tick_params(axis="y", length=0, pad=(SX - NAME_R) * PT)
axb.set_xlabel("Normalized score", labelpad=1.2)
axb.plot([0, 0], [0.0, ROWS_H], color=GRAY["200"], lw=0.5, ls=(0, (2, 2)), zorder=0.6, solid_capstyle="butt")
# the break: values below the axis sit left of it in rank order
_bx = XLO + (ZONE - 0.95) / K
_by = ROWS_H + PADY + 0.3 / PT                         # on the line of the bottom spine (mm in data units)
for dx in (-0.2, 0.2):
    axb.plot([_bx + (dx - 0.35) / K, _bx + (dx + 0.35) / K], [_by + 0.55, _by - 0.55], color=INK, lw=0.4,
             solid_capstyle="butt", clip_on=False, zorder=5)


def btext(x, y, s, **kw):
    return axb.text(x, y, s, transform=BT, clip_on=False, **{**LAB, **kw})


def bpatch(patch):
    patch.set_transform(BT)
    patch.set_clip_on(False)
    axb.add_artist(patch)


btext(N_R, HEAD - 1.75, "$n$", ha="right", va="center")
for gi, (dom, y_top, y_bot) in enumerate(GROUPS):
    label = R.DOMAIN_SHORT[dom]
    width = _text_mm(label)
    room_above = GROUP_GAP if gi == 0 else GAP_BEFORE.get(dom, GROUP_GAP)
    if width <= (y_bot - y_top):
        btext(DOM_LX, HEAD + (y_top + y_bot) / 2, label, rotation=90, ha="center", va="center")
    elif gi == len(GROUPS) - 1:                          # the last group: start in the wide gap above it
        btext(DOM_LX, HEAD + y_top - (room_above - 0.1), label, rotation=90, ha="center", va="top")
    else:                                                # a two-row group: horizontal, left of its short names
        names_left = NAME_R - max(_text_mm(R.NAMES[t]) for t in TESTS if str(TI.loc[t, "domain"]) == dom)
        if DOM_X + DOM_W + 0.8 + width > names_left - 1.0:
            raise AssertionError(f"the name of {dom} runs into its benchmark names")
        btext(DOM_X + DOM_W + 0.8, HEAD + (y_top + y_bot) / 2, label, ha="left", va="center")
for tid in TESTS:
    y = HEAD + ROW_Y[tid]
    dense = TI.loc[tid, "channel_class"] == "dense"
    bpatch(Rectangle((DOM_X, y - PITCH / 2 + 0.12), DOM_W, PITCH - 0.24, fc=DENSE if dense else SPARSE, ec="none",
                     zorder=3))
    btext(N_R, y, f"{N_PUB[tid]:,}" if N_PUB[tid] else "–", ha="right", va="center")
    PROV.add("b", R.NAMES[tid], "", "published specialists in the list", N_PUB[tid], source=SRC_PUB)
    PROV.add("b", R.NAMES[tid], "", f"specialists evaluated on: {PROTO.loc[tid, 'protocol']}; list {PROTO.loc[tid, 'list_status']}",
             N_PUB[tid], source=SRC_PROTO)
    PROV.add("b", R.NAMES[tid], "", "record class (1 dense waveform or image, 0 sparse or symbolic)", int(dense),
             source="site/build_site.py")
check_equal(sum(TI.loc[t, "channel_class"] == "dense" for t in TESTS), 15, "dense benchmarks")

B_MS = 0.8                                               # model marks in b, 20% smaller than elsewhere
DODGE = dict(zip(R.FRONTIER, np.round(np.linspace(-0.78, 0.78, 7), 3)))   # mm within a row, one lane per model
HALF_TICK = 0.95
n_ticks = n_marks = n_clip_pub = n_clip_model = 0
CLIPPED, MAX_STACK = [], {}
for tid in TESTS:
    y = ROW_Y[tid]
    below = []                                             # values left of the break
    if N_PUB[tid]:
        d = PUB_BY[tid]
        inside = d[d["skill"] >= CLIP]
        alpha = min(1.0, (24.0 / len(d)) ** 0.6)           # long lists read as a density strip
        if alpha >= 1.0:                                   # short list: coincident ticks are stacked
            segs, MAX_STACK[tid] = tick_segments(list(inside["skill"] * K), y, HALF_TICK, 0.18)
            lines = [[(sx / K, y0), (sx / K, y1)] for sx, y0, y1 in segs]
        else:
            lines = [[(s, y - HALF_TICK), (s, y + HALF_TICK)] for s in inside["skill"]]
        axb.add_collection(LineCollection(lines, colors=SPEC, linewidths=0.5, alpha=alpha, capstyle="butt",
                                          zorder=2))
        n_ticks += len(inside)
        for _, r in d.iterrows():
            PROV.add("b", R.NAMES[tid], r["model"], "published specialist, skill", r["skill"], source=SRC_PUB)
            if r["skill"] < CLIP:
                below.append((r["skill"], None, r["model"]))
                n_clip_pub += 1
    for m in reversed(R.FRONTIER):
        s = SKILL.loc[tid, m]
        if pd.isna(s):
            continue
        PROV.add("b", R.NAMES[tid], R.MODEL_LABEL[m], "skill", s, source=SRC_SCORES)
        PROV.add("b", R.NAMES[tid], R.MODEL_LABEL[m], "lane offset within the row (mm)", DODGE[m], source="layout")
        n_marks += 1
        if s < CLIP:
            below.append((s, m, R.MODEL_LABEL[m]))
            n_clip_model += 1
            continue
        glyph(axb, s, y + DODGE[m], m, ms_scale=B_MS, z=5)
    for i, (s, m, who) in enumerate(sorted(below, key=lambda b: b[0])):
        xx = XLO + (0.6 + 0.95 * i) / K
        if xx > AX_LO - 1.2 / K:
            raise AssertionError(f"values below the axis on {tid} run into the axis")
        if m is None:
            axb.plot([xx, xx], [y - HALF_TICK, y + HALF_TICK], color=SPEC, lw=0.5, solid_capstyle="butt", zorder=2)
        else:
            glyph(axb, xx, y, m, ms_scale=B_MS, z=6)
        CLIPPED.append((R.NAMES[tid], who, s))
        PROV.add("b", R.NAMES[tid], who, "skill below -0.25, drawn left of the break in rank order", s,
                 source=SRC_SCORES if m else SRC_PUB)
check_equal(n_ticks + n_clip_pub, len(PUB), "published scores drawn in b")
check_equal(n_marks, len(ST), "model scores drawn in b")
check_equal(len(CLIPPED), 8, "values below the axis")
allow_dead_margin(axb, "both", reason="one skill axis from the trivial baseline to the best possible value for 54 rows")
allow_device(axb, "panel-text-words", reason="54 benchmark names, their list lengths and eight column names")

# the matrix
# cells in which Claude Opus 5 answered some units after the requested Claude model was stopped (scored with the
# trivial answer); a dot marks them, listed in Supplementary Table 11
FALLBACK = {(r["benchmark"], r["requested_model"]): int(r["units_answered_by_opus5"])
            for r in csv.DictReader((R.DATA / "opus5_fallback_summary.csv").open()) if r["view"] == "record"}
n_fallback_dots = 0
for j, key in enumerate(ROWS):
    cx = COL_X[j]
    if key == BEST:
        btext(cx + CELL / 2, HEAD - 0.45, BEST, rotation=90, ha="center", va="bottom")
    else:
        btext(cx + CELL / 2, HEAD - 2.15, R.MODEL_SHORT[key], rotation=90, ha="center", va="bottom")
        glyph(axb, cx + CELL / 2, HEAD - 1.1, key, ms_scale=B_MS, z=6, transform=BT)
    for tid in LISTED:
        v = SHARES[key].get(tid)
        if v is None:
            continue
        bpatch(Rectangle((cx + 0.13, HEAD + ROW_Y[tid] - PITCH / 2 + 0.13), CELL - 0.26, PITCH - 0.26,
                         fc=NONE if v == 0 else SHARE_CMAP(float(v)), ec="none", zorder=2))
        if (tid, key) in FALLBACK:
            axb.plot(cx + CELL / 2, HEAD + ROW_Y[tid], "o", ms=1.6, mfc="white" if v >= 0.75 else INK, mec="none",
                     transform=BT, clip_on=False, zorder=3)
            n_fallback_dots += 1
            PROV.add("c", R.NAMES[tid], R.MODEL_LABEL[key],
                     "units answered by Claude Opus 5 after a fallback (dot; scored with the trivial answer)",
                     FALLBACK[(tid, key)], source="data/opus5_fallback_summary.csv")
        if key == BEST:
            PROV.add("c", R.NAMES[tid], f"{BEST} ({R.MODEL_LABEL[BEST_MODEL[tid]]})",
                     "share of published specialists matched or exceeded", v, source=SRC_PUB)
        else:
            r = ST[(ST["test"] == tid) & (ST["model"] == key)].iloc[0]
            PROV.add("c", R.NAMES[tid], R.MODEL_LABEL[key], "share of published specialists matched or exceeded",
                     v, r["share_lo"], r["share_hi"], source=SRC_PUB)
check_equal(sum(len(SHARES[k]) for k in R.FRONTIER), 4 * 48 + 3 * 41, "matrix cells of the seven models")
check_equal(n_fallback_dots, len(FALLBACK), "cells marked for answers of Claude Opus 5")
# the best-of-seven column outlined, as the focal column
bpatch(Rectangle((COL_X[0] - 0.05, HEAD - 0.05), CELL + 0.1, ROWS_H + 0.1, fc="none", ec=INK, lw=0.6, zorder=4))
# the colour scale under the matrix: grey step at exactly 0, then the plum ramp to 1
CB_Y, CB_H = HEAD + ROWS_H + 0.9, 1.4
cb_x0 = COL_X[0]
bpatch(Rectangle((cb_x0, CB_Y), 1.6, CB_H, fc=NONE, ec="none", zorder=3))
r0, r1 = cb_x0 + 2.0, COL_X[-1] + CELL
BAR_N = 80
for i in range(BAR_N):
    bpatch(Rectangle((r0 + (r1 - r0) * i / BAR_N, CB_Y), (r1 - r0) / BAR_N * 1.06, CB_H,
                     fc=SHARE_CMAP((i + 0.5) / BAR_N), ec="none", zorder=3))
for xv, lab in ((cb_x0 + 0.8, "0"), (r0 + (r1 - r0) / 2, "0.5"), (r1, "1")):
    axb.plot([xv, xv], [CB_Y + CB_H, CB_Y + CB_H + 0.5], color=INK, lw=0.5, transform=BT,
             clip_on=False, solid_capstyle="butt")
    btext(xv, CB_Y + CB_H + 1.85, lab, ha="center", va="center")
btext(r1, CB_Y + CB_H + 4.35, "Proportion matched or exceeded", ha="right", va="center")

# ---------------------------------------------------------------------------------------------------
# d  benchmarks by the share of published specialists equalled or bettered, per model and best of seven
# ---------------------------------------------------------------------------------------------------
D_Y = 25.2
DL = MMAX("d_key", 0.0, D_Y, LCOL, 6.2)
d_title = "Specialist models matched or exceeded"
if 4.6 + _text_mm(d_title) > LCOL:
    raise AssertionError("the heading of panel d does not fit its column")
DL.text(4.6, 1.3, d_title, ha="left", va="center", **LAB)
kx = 0.6
for lev in ("none", "all", "half", "one"):
    DL.add_patch(Rectangle((kx, 4.3 - 0.95), 2.2, 1.9, fc=LEVEL_COLOR[lev], ec="none"))
    DL.text(kx + 2.9, 4.3, LEVEL_LABEL[lev], ha="left", va="center", **LAB)
    kx += 2.9 + _text_mm(LEVEL_LABEL[lev]) + 1.9
DL.text(LCOL, 4.3, "$n$", ha="right", va="center", **LAB)
D_PITCH, D_SEP = 2.55, 0.6
D_X, D_W = 21.6, LCOL - 27.4
D_H = len(ROWS) * D_PITCH + D_SEP
axd = AX("d", D_X, D_Y + 6.1, D_W, D_H)
d_y = {k: (i + 0.5) * D_PITCH + (D_SEP if i else 0.0) for i, k in enumerate(ROWS)}
D_LO, D_HI = -26.5, 36.0
D_MM = D_W / (D_HI - D_LO)             # millimetres per benchmark
axd.set_ylim(D_H, 0)
axd.set_xlim(D_LO, D_HI)
axd.set_axis_off()
BAR_H = 2.0
for key in ROWS:
    c, y = COUNTS[key], d_y[key]
    name = BEST if key == BEST else R.MODEL_SHORT[key]
    axd.text(D_LO - 3.6 / D_MM, y, name, ha="right", va="center", clip_on=False, **LAB)
    if key != BEST:
        glyph(axd, D_LO - 1.7 / D_MM, y, key, z=4)
    axd.barh(y, -c["none"], height=BAR_H, color=LEVEL_COLOR["none"], edgecolor="none", zorder=2)
    for lev in ("one", "half", "all"):
        axd.barh(y, c[lev], height=BAR_H, color=LEVEL_COLOR[lev], edgecolor="none", zorder=2)
    axd.text(-c["none"] + 0.7, y, f"{c['none']}", ha="left", va="center", fontsize=FS_IN, color=INK, zorder=4)
    # The count of "all" sits at the start of its bar, so that it cannot meet the count of "half" when the two are close.
    axd.text(0.7, y, f"{c['all']}", ha="left", va="center", fontsize=FS_IN, color="white", zorder=4)
    if c["half"] - c["all"] >= 4.5 or c["one"] - c["half"] < 5:
        axd.text(c["half"] - 0.7, y, f"{c['half']}", ha="right", va="center", fontsize=FS_IN, color=INK, zorder=4)
    else:  # a narrow segment: the count goes just past its end, inside the next segment
        axd.text(c["half"] + 0.5, y, f"{c['half']}", ha="left", va="center", fontsize=FS_IN, color=INK, zorder=4)
    axd.text(c["one"] - 0.7, y, f"{c['one']}", ha="right", va="center", fontsize=FS_IN, color=INK, zorder=4)
    axd.text(D_HI + 5.8 / D_MM, y, f"{c['n']}", ha="right", va="center", clip_on=False, **LAB)
    for lev in ("all", "half", "one", "none"):
        PROV.add("d", "", name if key == BEST else R.MODEL_LABEL[key],
                 f"benchmarks on which the model matches or exceeds {LEVEL_LABEL[lev].lower()} of the published specialists",
                 int(c[lev]), source="data/paper_numbers.md (checked)")
    PROV.add("d", "", name if key == BEST else R.MODEL_LABEL[key], "benchmarks with a published list and a score",
             int(c["n"]), source="data/paper_numbers.md (checked)")
axd.plot([0, 0], [0.1, D_H - 0.1], color=INK, lw=0.6, zorder=5, solid_capstyle="butt")

# ---------------------------------------------------------------------------------------------------
# e  share of benchmarks at or above a given share of published specialists (from just above 0)
# ---------------------------------------------------------------------------------------------------
E_Y, E_H = 56.2, 17.0
E_AXW = LW - 19.2                     # the curves; their names in a column to the right
axe = AX("e", LX, E_Y, E_AXW, E_H)
E_XL, E_YL = (-0.012, 1.012), (-2.0, 77.0)


def step_curve(values):
    """Vertices of y(x) = share of benchmarks with a share of at least x, for x from just above 0 to 1."""
    v = np.sort(np.asarray(values, float))
    xs, ys = [0.0], [float(np.mean(v > 0))]
    for u in np.unique(np.concatenate([v[v > 0], [1.0]])):
        at = float(np.mean(v >= u))
        xs += [xs[-1], u]
        ys += [at, at]
    return np.array(xs), 100 * np.array(ys)


E_END = {}
for key in list(reversed(R.FRONTIER)) + [BEST]:
    xs, ys = step_curve(list(SHARES[key].values()))
    is_best = key == BEST
    if is_best:                                          # ink envelope with a white core
        axe.plot(xs, ys, color=INK, lw=1.0, zorder=6, solid_capstyle="butt", solid_joinstyle="miter", clip_on=False)
        axe.plot(xs, ys, color="white", lw=0.35, zorder=6.1, solid_capstyle="butt", solid_joinstyle="miter",
                 clip_on=False)
    else:
        axe.plot(xs, ys, color=R.ROLE[key], lw=0.8, zorder=4, solid_capstyle="butt", solid_joinstyle="miter",
                 clip_on=False)
    E_END[key] = ys[-1]
    c = COUNTS[key]
    check_close(ys[-1], 100 * c["all"] / c["n"], f"curve end of {key}", tol=1e-9)
    check_close(ys[0], 100 * c["one"] / c["n"], f"curve start of {key}", tol=1e-9)
    check_close(100 * np.mean(np.array(list(SHARES[key].values())) >= 0.5), 100 * c["half"] / c["n"], f"half of {key}", tol=1e-9)
    for xv, yv in zip(xs, ys):
        PROV.add("e", "", BEST if is_best else R.MODEL_LABEL[key],
                 f"benchmarks (%) with a share of at least {xv:.4f} (0 means above 0)", yv, source=SRC_PUB)
frame(axe, xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 25, 50, 75], xlim=E_XL, ylim=E_YL)
axe.set_xlabel("Proportion matched or exceeded")
axe.set_ylabel("Benchmarks at or\nabove each value (%)", linespacing=1.0)
# names at the right end, in the order of the curve ends, pushed apart to a 2.3 mm pitch inside the axis height
e_mm = lambda yv: E_H * (E_YL[1] - yv) / (E_YL[1] - E_YL[0])      # noqa: E731  mm from the top of the axes
e_val = lambda mm: E_YL[1] - mm * (E_YL[1] - E_YL[0]) / E_H       # noqa: E731
order = sorted(ROWS, key=lambda k: -E_END[k])
pos = [e_mm(E_END[k]) for k in order]
LP = 2.3
for _ in range(200):                                     # one-dimensional repulsion, kept inside the axis
    moved = False
    for i in range(1, len(pos)):
        if pos[i] - pos[i - 1] < LP:
            d = (LP - (pos[i] - pos[i - 1])) / 2
            pos[i - 1] -= d
            pos[i] += d
            moved = True
    lo_b, hi_b = 0.6, E_H - 0.4
    shift = max(0.0, pos[-1] - hi_b)
    pos = [p - shift for p in pos]
    shift = max(0.0, lo_b - pos[0])
    pos = [p + shift for p in pos]
    if not moved:
        break
if min(np.diff(pos)) < LP - 1e-6:
    raise AssertionError("the curve names of e do not fit beside the axis")
ex_mm = lambda mm: E_XL[0] + mm * (E_XL[1] - E_XL[0]) / E_AXW     # noqa: E731
for k, p in zip(order, pos):
    yv = e_val(p)
    axe.plot([1.0, ex_mm(E_AXW + 1.6), ex_mm(E_AXW + 2.6)], [E_END[k], yv, yv], color=GRAY["400"], lw=0.35,
             clip_on=False, zorder=3, solid_capstyle="butt")
    if k == BEST:
        axe.plot([ex_mm(E_AXW + 2.8), ex_mm(E_AXW + 4.4)], [yv, yv], color=INK, lw=1.0, clip_on=False,
                 solid_capstyle="butt")
        axe.plot([ex_mm(E_AXW + 2.8), ex_mm(E_AXW + 4.4)], [yv, yv], color="white", lw=0.35, clip_on=False,
                 solid_capstyle="butt", zorder=3.1)
        axe.text(ex_mm(E_AXW + 5.0), yv, BEST, ha="left", va="center", clip_on=False, **LAB)
    else:
        glyph(axe, ex_mm(E_AXW + 3.6), yv, k, ms_scale=0.85, z=7)
        axe.text(ex_mm(E_AXW + 5.0), yv, R.MODEL_SHORT[k], ha="left", va="center", clip_on=False, **LAB)
if E_AXW + 5.0 + max(_text_mm(BEST), max(_text_mm(R.MODEL_SHORT[m]) for m in R.FRONTIER)) > LCOL - LX + 1.6:
    raise AssertionError("the curve names of e run into panel b")
allow_device(axe, "panel-text-words", reason="eight curve names at the curve ends")

# ---------------------------------------------------------------------------------------------------
# f  best of seven against the median published specialist, with Claude Fable 5.2 alone
# ---------------------------------------------------------------------------------------------------
F_Y, F_H = 84.0, 28.5
axf = AX("f", LX, F_Y, LW, F_H)
FABLE = "claude-fable-5-2"
F = pd.DataFrame({"test": LISTED})
F["x"] = [R.skill(TI.loc[t], PROTO.loc[t, "median"]) for t in LISTED]
F["y"] = [BEST_SKILL[t] for t in LISTED]
F["fable"] = [SKILL.loc[t, FABLE] for t in LISTED]
F["dense"] = [TI.loc[t, "channel_class"] == "dense" for t in LISTED]
F["gap"] = F["y"] - F["x"]
check_equal(int(F["fable"].isna().sum()), 0, "Claude Fable 5.2 scores in f")
axf.plot([0, 1], [0, 1], color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=1)
for _, r in F.iterrows():                                # Fable alone, joined to the best of seven when below it
    if r["fable"] < r["y"] - 1e-12:
        axf.plot([r["x"], r["x"]], [r["fable"], r["y"]], color=R.ROLE[FABLE], lw=0.4, zorder=2,
                 solid_capstyle="butt")
    glyph(axf, r["x"], r["fable"], FABLE, ms_scale=0.62, z=6)
for dense in (False, True):
    d = F[F["dense"] == dense]
    axf.scatter(d["x"], d["y"], s=13, marker="o", facecolor=DENSE if dense else SPARSE, edgecolor=INK,
                linewidths=0.35, zorder=4 if dense else 3, clip_on=False)
for _, r in F.iterrows():
    PROV.add("f", R.NAMES[r["test"]], "median published specialist", "skill", r["x"], source=SRC_PROTO)
    PROV.add("f", R.NAMES[r["test"]], f"{BEST} ({R.MODEL_LABEL[BEST_MODEL[r['test']]]})", "skill", r["y"],
             source=SRC_SCORES)
    PROV.add("f", R.NAMES[r["test"]], R.MODEL_LABEL[FABLE], "skill", r["fable"], source=SRC_SCORES)
F_ABOVE = {}
for dense in (False, True):                              # counts on each side of the identity line
    d = F[F["dense"] == dense]
    label = R.CHANNEL_LABEL["dense" if dense else "sparse"]
    F_ABOVE[dense] = (int((d["gap"] >= 0).sum()), len(d))
    F_ABOVE[("fable", dense)] = (int((d["fable"] >= d["x"]).sum()), len(d))
    PROV.add("f", "", BEST, f"benchmarks at or above the median published specialist, {label} records",
             F_ABOVE[dense][0], source=SRC_PUB)
    PROV.add("f", "", BEST, f"benchmarks below the median published specialist, {label} records",
             int((d["gap"] < 0).sum()), source=SRC_PUB)
    PROV.add("f", "", R.MODEL_LABEL[FABLE], f"benchmarks at or above the median published specialist, {label} records",
             F_ABOVE[("fable", dense)][0], source=SRC_PUB)
check_equal(len(F), 48, "benchmarks in f")
check_equal(F_ABOVE[False], (20, 36), "best of seven at or above the median, sparse records")
check_equal(F_ABOVE[True], (0, 12), "best of seven at or above the median, dense records")
frame(axf, xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.5, 1], xlim=(-0.02, 1.02))
axf.set_xlabel("Median specialist model\n(normalized score)", linespacing=1.05)
axf.set_ylabel("Best of seven, normalized score")
# The benchmarks farthest from the identity line, two on each side, named with a leader to their mark. The labels
# are placed for these four; the build stops if the rule returns other benchmarks.
F_NAMED = list(F.sort_values("gap").head(2)["test"]) + list(F.sort_values("gap").tail(2)["test"])
check_equal([R.NAMES[t] for t in F_NAMED],
            ["Stellar radial velocity", "Abdominal CT", "Enzyme class", "Enzyme class from structure"],
            "benchmarks named in f (their labels are placed for these four)")
F_ROW = F.set_index("test")
t_low1, t_low2, t_up2, t_up1 = F_NAMED
# Names sit in two bands outside the cloud, above y = 1 and below the lowest mark, each with a leader to its mark.
F_TEXT = {  # test: (text, x, y, ha, leader from (x, y), leader to (x, y))
    t_up1: (R.NAMES[t_up1], -0.02, 1.105, "left", (F_ROW.loc[t_up1, "x"], 1.045), (F_ROW.loc[t_up1, "x"], F_ROW.loc[t_up1, "y"] + 0.032)),
    t_up2: (R.NAMES[t_up2], 0.635, 1.105, "left", (0.628, 1.07), (F_ROW.loc[t_up2, "x"] + 0.018, F_ROW.loc[t_up2, "y"] + 0.022)),
    t_low2: (R.NAMES[t_low2], 0.905, -0.08, "right", None, None),     # beside the lower end of its stem
    t_low1: (R.NAMES[t_low1], 1.02, -0.225, "right", (F_ROW.loc[t_low1, "x"], -0.16), (F_ROW.loc[t_low1, "x"], F_ROW.loc[t_low1, "fable"] - 0.02)),
}
check_close(F_ROW.loc[t_low2, "fable"], -0.0909, "Claude Fable 5.2 on the second benchmark below the line", tol=5e-4)
for tid in F_NAMED:
    text, tx, ty, ha, l0, l1 = F_TEXT[tid]
    axf.text(tx, ty, text, ha=ha, va="center", zorder=7, **LAB)
    if l0 is not None:
        axf.plot([l0[0], l1[0]], [l0[1], l1[1]], color=INK, lw=0.4, zorder=6, solid_capstyle="butt")
    PROV.add("f", R.NAMES[tid], "", "best of seven minus median published specialist (skill)",
             F_ROW.loc[tid, "gap"], source=SRC_PUB)
# benchmarks at or above the identity line, by record class (their sum is the 48 benchmarks of the panel)
fx = 0.0
for dense in (False, True):
    k_, n_ = F_ABOVE[dense]
    axf.scatter([fx + 0.012], [-0.225], s=13, marker="o", facecolor=DENSE if dense else SPARSE, edgecolor=INK,
                linewidths=0.35, zorder=4, clip_on=False)
    lab = f"{k_} of {n_}"
    axf.text(fx + 0.04, -0.225, lab, ha="left", va="center", **LAB)
    f_end = fx + 0.04 + _text_mm(lab) * 1.04 / LW
    fx = f_end + 0.045
if f_end > 1.02 - _text_mm(R.NAMES[t_low1]) * 1.04 / LW - 0.02:
    raise AssertionError("the counts of f run into the name of the lowest benchmark")
set_ylim = (-0.3, 1.17)
axf.set_ylim(*set_ylim)
allow_dead_margin(axf, "y", reason="the bands above 1 and below the lowest mark hold the names of the four benchmarks")

# ---------------------------------------------------------------------------------------------------
# g, h, i  three benchmarks in their own metric: published specialists ranked, the seven models at their rank
# ---------------------------------------------------------------------------------------------------
dom_sizes = T.groupby("domain", observed=True).size().sort_values(ascending=False, kind="stable")
G_DOMAINS = [d for d in R.DOMAINS if d in list(dom_sizes.index[:3])]
G_TESTS = []
for dom in G_DOMAINS:
    cand = [t for t in TESTS if str(TI.loc[t, "domain"]) == dom]
    G_TESTS.append(max(cand, key=lambda t: N_PUB[t]))
check_equal([R.NAMES[t] for t in G_TESTS], ["Melting temperature", "Crystal stability", "Dermoscopy"],
            "benchmarks of panels g to i chosen by the rule")
G_METRIC = {"Pooled Spearman rank correlation": "Spearman\n" + r"$\rho$", "f1": "F1",
            "Balanced multiclass accuracy": "Balanced\naccuracy"}
G_YTICKS = {"Melting temperature": [-0.2, 0.3, 0.8], "Crystal stability": [0, 0.5, 1.0],
            "Dermoscopy": [0, 0.5, 1.0]}
G_NAME_Y = {"Melting temperature": 0.17, "Crystal stability": 0.5, "Dermoscopy": 0.47}   # in the clear area under the curve
G_Y0, G_H, G_STEP = 120.8, 12.2, 14.6
G_MIN = 1.05                                   # mm between two model marks before they are set side by side


def g_place(tid, xlim, ylim):
    """Display positions of the model marks: sorted by rank, a mark within G_MIN mm of one already placed
    moves right until it is clear, and keeps a leader to its rank on the curve."""
    d = PUB_BY[tid]
    n = len(d)
    sx = LW / (xlim[1] - xlim[0])
    sy = G_H / (ylim[1] - ylim[0])
    marks = []
    for m in R.FRONTIER:
        s = SCORE.loc[tid, m]
        if pd.isna(s):
            continue
        better = n - int(NOUT.loc[tid, m])
        marks.append((100 * better / n, float(s), m, better))
    marks.sort(key=lambda t: (t[0], -t[1]))
    placed = []
    for x, y, m, better in marks:
        px = x
        while any(np.hypot((px - qx) * sx, (y - qy) * sy) < G_MIN for qx, qy, _, _, _ in placed):
            px += 0.1 / sx
        placed.append((px, y, m, x, better))
    return placed


G_YL = {}
for tid in G_TESTS:
    yt = G_YTICKS[R.NAMES[tid]]
    G_YL[tid] = (yt[0] - 0.04 * (yt[-1] - yt[0]), yt[-1] + 0.03 * (yt[-1] - yt[0]))
G_XL = (-1.5, 102.5)
for _ in range(4):                             # one shared rank axis wide enough for every set-aside mark
    need_hi = max(max(p[0] for p in g_place(t, G_XL, G_YL[t])) for t in G_TESTS) + 1.0 * (G_XL[1] - G_XL[0]) / LW
    G_XL = (-1.5, max(102.5, need_hi))
G_AXES = []
for i, tid in enumerate(G_TESTS):
    ax = AX("ghi"[i], LX, G_Y0 + i * G_STEP, LW, G_H)
    G_AXES.append(ax)
    row = TI.loc[tid]
    check_equal(row["direction"], "higher", f"direction of {tid}")
    d = PUB_BY[tid]
    n = len(d)
    rank = np.arange(1, n + 1)
    ax.plot(100 * (rank - 0.5) / n, d["score"], color=SPEC, lw=0.9, zorder=3, solid_capstyle="butt",
            solid_joinstyle="round", clip_on=False)
    for rk, (_, r) in zip(rank, d.iterrows()):
        PROV.add("g" if i == 0 else "h" if i == 1 else "i", R.NAMES[tid], r["model"],
                 f"published specialist, {row['metric']} (rank {rk} of {n})", r["score"], source=SRC_PUB)
    placed = g_place(tid, G_XL, G_YL[tid])
    for px, s, m, x, better in placed:
        check_equal(int((d["score"] > s).sum()), better, f"rank of {m} on {tid}")
        if abs(px - x) > 1e-9:
            ax.plot([x, px], [s, s], color=INK, lw=0.3, zorder=5, solid_capstyle="butt", clip_on=False)
        glyph(ax, px, s, m, z=6)
        PROV.add("g" if i == 0 else "h" if i == 1 else "i", R.NAMES[tid], R.MODEL_LABEL[m],
                 f"{row['metric']} (placed after rank {better} of {n}; drawn at {px:.2f}% of ranks)", s,
                 source=SRC_SCORES)
    sx, sy = LW / (G_XL[1] - G_XL[0]), G_H / (G_YL[tid][1] - G_YL[tid][0])
    for a_ in range(len(placed)):
        for b_ in range(a_ + 1, len(placed)):
            if np.hypot((placed[a_][0] - placed[b_][0]) * sx, (placed[a_][1] - placed[b_][1]) * sy) < G_MIN - 1e-6:
                raise AssertionError(f"two model marks overlap on {tid}")
    PROV.add("g" if i == 0 else "h" if i == 1 else "i", R.NAMES[tid], "trivial baseline", row["metric"],
             float(row["floor"]), source=SRC_TESTS)
    yt = G_YTICKS[R.NAMES[tid]]
    if not yt[0] <= float(row["floor"]) <= yt[-1]:
        raise AssertionError(f"the trivial baseline of {tid} lies outside its spine")
    frame(ax, xticks=[0, 25, 50, 75, 100], yticks=yt, xlim=G_XL, ylim=G_YL[tid],
          xlabels=None if i == len(G_TESTS) - 1 else [""] * 5)
    guide(ax, y=float(row["floor"]), lo=0, hi=100)
    ax.set_ylabel(G_METRIC[row["metric"]], linespacing=1.0)
    ax.text(2.0, G_NAME_Y[R.NAMES[tid]], f"{R.NAMES[tid]}\n$n$ = {n:,}", ha="left", va="center", linespacing=1.0, **LAB)
    ax.text(72, float(row["floor"]) + 0.04 * (yt[-1] - yt[0]), "Trivial baseline", ha="center", va="bottom", **LAB)
    allow_dead_margin(ax, "x", reason="the rank axis runs past 100% only to hold model marks set beside each other")
G_AXES[-1].set_xlabel("Rank among published specialist models (%)", labelpad=1.2)

# ---------------------------------------------------------------------------------------------------
# panel letters
# ---------------------------------------------------------------------------------------------------
LETTER(0.0, 0.0, "a")
LETTER(X0 - 0.4, 0.0, "b")
LETTER(X0 + COL_X[0] - 3.6, 0.0, "c")
LETTER(0.0, D_Y - 0.6, "d")
LETTER(0.0, E_Y - 3.4, "e")
LETTER(0.0, F_Y - 3.4, "f")
for i, ch in enumerate("ghi"):
    LETTER(0.0, G_Y0 - 3.4 + i * G_STEP + (0.0 if i == 0 else 1.2), ch)

prov_path = PROV.write(R.PROVENANCE / "fig2_values.csv")
R.OUT.mkdir(parents=True, exist_ok=True)
print("clipped below the axis:", [(a, b, round(c, 3)) for a, b, c in CLIPPED])
print("named in f:", [R.NAMES[t] for t in F_NAMED], "| g to i:", [R.NAMES[t] for t in G_TESTS])
print("f counts at or above the median:", F_ABOVE)
print("stacked tick clusters in b (largest per benchmark > 1):", {R.NAMES[t]: v for t, v in MAX_STACK.items() if v > 1})
print("rank axis upper limit:", round(G_XL[1], 2), "| strip width", round(SW, 2), "mm, mm per skill unit", round(K, 2))
if DRAFT:
    fig.savefig(R.OUT / "fig2_draft.png", dpi=300, facecolor="white", bbox_inches=None)
    rep = figure_preflight(fig, AXD, verbose=False)
    print(rep["text"])
    print("rows in provenance:", len(PROV.rows))
    if ED_MODE:
        ed_same_unit()
    sys.exit(0)
save_figure(fig, str(R.OUT / "fig2.pdf"), axes_dict=AXD)
fig.savefig(R.OUT / "fig2.png", dpi=300, facecolor="white", bbox_inches="tight")
print("wrote", R.OUT / "fig2.pdf", "and", prov_path, "| rows:", len(PROV.rows))
ed = ed_same_unit()
print("wrote", R.OUT / "ed_same_unit.pdf", "| rows:", len(ed.rows))
