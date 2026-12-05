#!/usr/bin/env python3
"""Figure 3 of the RawSci-Bench Article: predictions from single records (round 1 revision).

For seven benchmarks the figure draws the record of one test unit as the models received it, the stored
answer of one model, the key, and the outcome of every sampled unit for the seven models. The reaction
benchmark, on which every model answered 37 to 40 of 40 reactions exactly, is drawn by ed_reaction() as an
Extended Data panel (out/ed_fig3_reaction.pdf and .png).

Rules fixed here, before any outcome was looked at
- Benchmarks: the first choices of figures/FIGURE_BRIEF.md (RNA structure, NMR structure elucidation,
  peptide from MS/MS, a single cell's ranked expression, 12-lead ECG, annual series) and, for the image,
  the first image benchmark in the order of rawsci_common.tests(). Reactants to a product is drawn in the
  Extended Data panel.
- Unit: the first sampled unit, u001, of each benchmark.
- Model shown: the model with the best stored score on that benchmark among the seven
  (rawsci_common.best_of(); ties go to the earlier model in the order of data/client_budgets.csv).
- Panels follow the order of rawsci_common.tests(), and the panel letters follow reading order.

Sources (read only)
- EXP/conversions/<benchmark>/prompts.jsonl, attachments/, grading.json, card.json, records.csv,
  runs/<model>/predictions.jsonl (EXP is named in rawsci_common.py). Records are parsed from the prompt
  the models received.
- data/scores.csv and data/tests.csv through rawsci_common.
- Per-unit scores are recomputed with the tool's own parser and the benchmark's own scorer
  (workers/nature-2026-11-27/data_inventory.md, section 3.3) and their mean is checked against scores.csv.
- 2D coordinates of the molecules are computed with RDKit in the scorer environment of w8-uspto-mit and
  written to figures/provenance/fig3_mol_layout.json; the figure draws from that file.

Nothing is simulated. Every plotted number is written to figures/provenance/fig3_values.csv (and
ed_fig3_reaction_values.csv for the Extended Data panel), and the assignments parsed from the stored
answers to figures/provenance/fig3_assignments.json.

Run: /opt/homebrew/bin/python3 figures/code/fig3.py        (DRAFT=1 writes out/fig3_draft.png only)
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import rawsci_common as R  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PatchCollection  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from PIL import Image  # noqa: E402

from nature_figure_utils import (  # noqa: E402
    retro_style, save_figure, figure_preflight, mark_pictorial, allow_dead_margin,
    TYPE, LABEL_PROPS, GRAY, INK,
)

EXP = R.EXP
CONV = EXP / "conversions"
MODELS = R.FRONTIER
UNIT = "u001"

# ---------------------------------------------------------------------------------------------------
# style tokens (house identity of nature-figure; hues by role from rawsci_common.ROLE)
# ---------------------------------------------------------------------------------------------------
retro_style()
FS = TYPE["tick"]            # 7 pt: every label
FS_CELL = 6.0                # 6 pt: a value beside or inside a mark
FS_IDX = 6.0                 # an index set beside its 7 pt letter (y ions, MH+, H2O): the 6 pt floor of in-axes text
plt.rcParams.update({"axes.labelsize": FS, "axes.labelpad": 2.0, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8,
                     "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.labelsize": FS,
                     "ytick.labelsize": FS})
REC = R.ROLE["record"]            # line colour of a sparse or symbolic record
REC_FILL = R.ROLE["sparse"]       # fill of a sparse or symbolic record
REC_DENSE = R.ROLE["dense"]       # a dense waveform or image
KEY_C = INK                       # the key
BASE_C = R.ROLE["baseline"]       # the trivial baseline
MM = 1 / 25.4
PT = 25.4 / 72                    # mm per point


def die(msg):
    raise SystemExit(msg)


def check_close(a, b, what, tol=1e-6):
    if not (abs(float(a) - float(b)) <= tol):
        raise AssertionError(f"cross-check failed for {what}: {a} vs {b}")


# ---------------------------------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------------------------------
class Prov:
    COLS = ["panel", "benchmark", "model", "quantity", "value", "lo", "hi", "source_file"]

    def __init__(self):
        self.rows = []

    def add(self, panel, benchmark, model, quantity, value, source_file, lo="", hi=""):
        self.rows.append([panel, benchmark, model, quantity, value, lo, hi, str(source_file)])

    def write(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(self.COLS)
                w.writerows(self.rows)
        except OSError as exc:
            die(f"could not write {path}: {exc}")


PROV = Prov()
ASSIGN = {}     # assignments parsed from the stored answers, written to fig3_assignments.json


def rel(p):
    """Path of a source file relative to the experiment folder or the manuscript folder."""
    p = Path(p)
    for root, tag in ((EXP, "EXP"), (R.MS, "MS")):
        try:
            return f"{tag}/{p.relative_to(root)}"
        except ValueError:
            continue
    return str(p)


# ---------------------------------------------------------------------------------------------------
# data layer: prompts, answers, keys and per-unit scores (inventory sections 3.3 and 4.3)
# ---------------------------------------------------------------------------------------------------
os.environ["RAWBENCH_WORK"] = str(EXP.parent)
_tool = Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py"
if not _tool.is_file():
    die(f"Cannot proceed - required data file not found: {_tool}")
_spec = importlib.util.spec_from_file_location("rb", _tool)
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)      # the tool's parser and metric functions; importing writes nothing


def need(path):
    if not Path(path).exists():
        die(f"Cannot proceed - required data file not found: {path}")
    return Path(path)


def prompt_row(cid, unit=UNIT, view="record"):
    with need(CONV / cid / "prompts.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            if r["view"] == view and r["item_id"] == unit:
                return r
    die(f"no {view} prompt for {cid} {unit}")


def record_lines(cid, unit=UNIT):
    """The prompt lines of one unit and the record body (between the context line and the question)."""
    row = prompt_row(cid, unit)
    lines = row["prompt"].split("\n")
    q = next(i for i, l in enumerate(lines) if l.startswith("Question:"))
    return row, lines, lines[3:q]


def after(lines, label):
    return lines[lines.index(label) + 1]


def per_unit(cid, model, view="record"):
    """Each unit's parsed answer, key and score for one benchmark and model (inventory section 3.3).

    A pooled top-1 accuracy scorer (w8-uspto-mit) is called once with one resample per unit, each resample
    holding that unit alone, so the benchmark's scorer returns the exact-match value of every unit. It runs
    in a temporary folder that links to the conversion files, because this scorer writes a scratch folder
    into its working directory.
    """
    d = CONV / cid
    card = json.loads(need(d / "card.json").read_text())
    units = json.loads(need(d / "grading.json").read_text())["units"]
    run = json.loads(need(d / "runs" / model / "run.json").read_text())
    if run["state"] != "completed":
        die(f"run {cid} {model} is {run['state']}, not completed")
    target, metric = card["target"], card["metric"]
    keys = rb.stored_keys(card, units)
    rows = {r["item_id"]: r for r in rb.read_predictions(d / "runs" / model, include_excluded=True)
            if r["view"] == view}
    native = "scorer" in metric
    mid = metric["id"]
    out = {}
    for u in units:
        r = rows.get(u)
        if r and r.get("excluded"):
            continue
        flagged = bool(r and r["tool_use"])
        ans = rb.parse_prediction(r, target, metric, units[u].get("candidates", ())) if r and not flagged else None
        out[u] = {"answered": bool(r and not r.get("rejected")), "stored": r is not None, "tool_use": flagged, "parsed": ans is not None, "answer": ans,
                  "key": keys[u], "score": None, "text": r["prediction"] if r else None}
    if native:
        agg = metric["scorer"]["aggregation"]
        entries = [{"item_id": u, "answer": rb.scorer_value(o["answer"]), "key": rb.scorer_value(o["key"]),
                    "meta": units[u]["meta"]} for u, o in out.items() if o["answer"] is not None]
        env = {**os.environ, "PYTHONPATH": str(EXP / "tool"), "PYTHONDONTWRITEBYTECODE": "1"}
        per = {}
        if entries and agg in ("mean", "pooled"):
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                src, dst = tmp / "input.json", tmp / "output.json"
                payload = {"units": entries}
                cwd = d
                if agg == "pooled":
                    if cid != "w8-uspto-mit":
                        return out, card, units          # pooled metric with no per-unit share
                    ids = [e["item_id"] for e in entries]
                    payload["resamples"] = [[u] * len(ids) for u in ids]
                    cwd = tmp / "cwd"
                    cwd.mkdir()
                    for p in d.iterdir():
                        if p.name != "runs":
                            (cwd / p.name).symlink_to(p)
                src.write_bytes(rb.json_bytes(payload))
                try:
                    subprocess.run([*metric["scorer"]["argv"], str(src), str(dst)], cwd=cwd, env=env, check=True,
                                   capture_output=True)
                except subprocess.CalledProcessError as exc:
                    die(f"scorer of {cid} failed for {model}: {exc.stderr.decode()[:300]}")
                res = json.loads(dst.read_text())
                per = res["per_unit"] if agg == "mean" else dict(zip(ids, res["resample_scores"]))
        for u, o in out.items():
            if not o["tool_use"]:                        # the tool leaves tool-flagged units out
                o["score"] = per.get(u, metric["missing"])
    else:
        wrong_if_unparsed = rb.includes_unparseable(target)
        for u, o in out.items():
            a, k = o["answer"], o["key"]
            if not o["stored"] or o["tool_use"] or (a is None and not wrong_if_unparsed):
                continue
            if mid in rb.ROW_METRICS:
                o["score"] = rb.row_metric(metric, k, a, units[u].get("scale"))
            elif mid in ("accuracy", "f1"):
                o["score"] = float(a is not None and a == k)
            elif mid == "mae":
                o["score"] = abs(a - k)
    return out, card, units


SCORES = R.scores("record", MODELS).set_index(["test", "model"])
TESTS = R.tests().set_index("test")
BEST = R.best_of().set_index("test")
_CACHE = {}


def unit_table(cid):
    """{model: per_unit rows} for the models with a stored record score on this benchmark."""
    if cid not in _CACHE:
        tab = {}
        for m in MODELS:
            if (cid, m) in SCORES.index:
                tab[m] = per_unit(cid, m)[0]
        _CACHE[cid] = tab
    return _CACHE[cid]


def stored_score(cid, model):
    return float(SCORES.loc[(cid, model), "score"])


def named_model(cid):
    return BEST.loc[cid, "model"]


def outcomes(cid, panel, derive=None):
    """Per-unit outcome of every model: the unit's score under the benchmark's metric, or `derive(row)`.

    Confirms that the mean of the per-unit scores equals data/scores.csv before anything is drawn.
    """
    tab = unit_table(cid)
    out = {}
    src = rel(CONV / cid / "runs")
    for m, rows in tab.items():
        vals = {}
        for u, o in rows.items():
            v = derive(o) if derive else o["score"]
            vals[u] = None if v is None else float(v)
            PROV.add(panel, cid, m, f"unit outcome {u}" + (" (derived)" if derive else ""),
                     "" if v is None else round(float(v), 6), f"{src}/{m}/predictions.jsonl; grading.json")
        if not derive:
            got = [v for v in vals.values() if v is not None]
            check_close(np.mean(got), stored_score(cid, m), f"mean per-unit score {cid} {m}")
            if len(got) != int(SCORES.loc[(cid, m), "units"]):
                raise AssertionError(f"{cid} {m}: {len(got)} scored units, table has {SCORES.loc[(cid, m), 'units']}")
        r = SCORES.loc[(cid, m)]
        PROV.add(panel, cid, m, "benchmark score", round(float(r["score"]), 6), "MS/data/scores.csv",
                 "" if np.isnan(r["lo"]) else round(float(r["lo"]), 6), "" if np.isnan(r["hi"]) else round(float(r["hi"]), 6))
        out[m] = vals
    return out


# ---------------------------------------------------------------------------------------------------
# molecule layouts (RDKit runs in a scorer environment; the figure draws from the saved file)
# ---------------------------------------------------------------------------------------------------
RDKIT_PY = CONV / "w8-uspto-mit" / ".venv" / "bin" / "python"
MOL_FILE = R.PROVENANCE / "fig3_mol_layout.json"
_RDKIT_SCRIPT = r'''
import json, sys
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdDepictor
req = json.load(open(sys.argv[1]))
out = {"rdkit": rdBase.rdkitVersion, "method": "RDKit Compute2DCoords (canonical orientation); a molecule with "
       "the same graph as its reference takes the reference depiction, a substructure of its reference takes "
       "the coordinates of the matched atoms; kekulized bond orders", "molecules": {}}
mols = {}
def export(mol):
    conf = mol.GetConformer()
    km = Chem.Mol(mol); Chem.Kekulize(km, clearAromaticFlags=False)
    atoms = []
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        atoms.append({"el": a.GetSymbol(), "x": round(p.x, 4), "y": round(p.y, 4), "h": a.GetTotalNumHs(),
                      "nbr": [n.GetIdx() for n in a.GetNeighbors()]})
    bonds = [{"a": b.GetBeginAtomIdx(), "b": b.GetEndAtomIdx(), "order": int(b.GetBondTypeAsDouble())}
             for b in km.GetBonds()]
    rings = [list(r) for r in mol.GetRingInfo().AtomRings()]
    return atoms, bonds, rings
for name, spec in req.items():
    mol = Chem.MolFromSmiles(spec["smiles"])
    if mol is None:
        out["molecules"][name] = {"smiles": spec["smiles"], "valid": False}
        continue
    how = "own"
    ref = mols.get(spec.get("match"))
    if ref is not None:
        if Chem.MolToSmiles(ref) == Chem.MolToSmiles(mol):
            AllChem.GenerateDepictionMatching2DStructure(mol, ref); how = "same graph as " + spec["match"]
        else:
            hit = ref.GetSubstructMatch(mol)
            if hit:
                rc = ref.GetConformer()
                from rdkit.Geometry import Point2D
                cmap = {i: Point2D(rc.GetAtomPosition(j).x, rc.GetAtomPosition(j).y) for i, j in enumerate(hit)}
                rdDepictor.Compute2DCoords(mol, coordMap=cmap); how = "substructure of " + spec["match"]
    if how == "own":
        rdDepictor.Compute2DCoords(mol, canonOrient=True)
    mols[name] = mol
    atoms, bonds, rings = export(mol)
    groups = {}
    for g, smarts in (spec.get("groups") or {}).items():
        hits = mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))
        groups[g] = [list(h) for h in hits]
    out["molecules"][name] = {"smiles": spec["smiles"], "valid": True, "canonical": Chem.MolToSmiles(mol),
                              "depiction": how, "atoms": atoms, "bonds": bonds, "rings": rings, "groups": groups}
json.dump(out, open(sys.argv[2], "w"), indent=1)
'''


def mol_layouts(request):
    """Lay the requested molecules out with RDKit and return the saved file's content."""
    need(RDKIT_PY)
    MOL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "layout.py").write_text(_RDKIT_SCRIPT)
        (tmp / "request.json").write_text(json.dumps(request))
        try:
            subprocess.run([str(RDKIT_PY), "-B", str(tmp / "layout.py"), str(tmp / "request.json"), str(MOL_FILE)],
                           check=True, capture_output=True, cwd=tmp)
        except subprocess.CalledProcessError as exc:
            die(f"RDKit layout failed: {exc.stderr.decode()[:400]}")
    saved = json.loads(MOL_FILE.read_text())
    saved["request"] = request
    saved["made_by"] = "figures/code/fig3.py"
    MOL_FILE.write_text(json.dumps(saved, indent=1))
    return saved["molecules"]


# ---------------------------------------------------------------------------------------------------
# canvas: millimetres from the top-left corner
# ---------------------------------------------------------------------------------------------------
W_MM, H_MM = 181.98, 168.9      # the saved page adds 0.51 mm on each side: 183.0 by 169.9 mm
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
CANVAS = {"fig": fig, "W": W_MM, "H": H_MM, "axd": {}}
AXD = CANVAS["axd"]


def AX(key, x, y, w, h, mm=False):
    """An axes at (x, y) with size (w, h) in mm. mm=True gives a drawing surface in mm with y downward."""
    f, W, H = CANVAS["fig"], CANVAS["W"], CANVAS["H"]
    ax = f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    CANVAS["axd"][key] = ax
    if mm:
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_axis_off()
        mark_pictorial(ax)
    return ax


def LETTER(x, y, s):
    f, W, H = CANVAS["fig"], CANVAS["W"], CANVAS["H"]
    t = f.text(x / W, 1 - y / H, s, **{**LABEL_PROPS, "va": "top"})
    t._ying_panel_letter = True
    return t


def T(ax, x, y, s, ha="left", va="center", fs=FS, **kw):
    kw.setdefault("color", INK)
    return ax.text(x, y, s, ha=ha, va=va, fontsize=fs, **kw)


def T_seq(ax, x, y, segs, ha="left", va="center", fs=FS, fs_idx=FS_IDX, transform=None, **kw):
    """Text in pieces: [(text, None | 'sub' | 'sup')]. An index is set at FS_IDX beside its letter (no mathtext,
    whose scripts fall to 4.9 pt at a 7 pt base)."""
    kw.setdefault("color", INK)
    tr = transform or ax.transData
    f = ax.figure
    rnd = f.canvas.get_renderer()
    dys = {None: 0.0, "sub": -1.25, "sup": 2.1}
    merged = []
    for s, kind in segs:                              # one artist per run of plain text
        if merged and kind is None and merged[-1][1] is None:
            merged[-1] = (merged[-1][0] + s, None)
        else:
            merged.append((s, kind))
    segs = merged
    arts, widths = [], []
    for s, kind in segs:
        t = ax.text(x, y, s, ha="left", va=va, fontsize=fs if kind is None else fs_idx,
                    transform=offset_copy(tr, fig=f, x=0, y=dys[kind], units="points"), **kw)
        arts.append(t)
        widths.append(t.get_window_extent(rnd).width * 72 / f.dpi + (0.1 if len(segs) > 1 else 0.0))
    acc = {"left": 0.0, "center": -sum(widths) / 2, "right": -sum(widths)}[ha]
    for t, w, (s, kind) in zip(arts, widths, segs):
        t.set_transform(offset_copy(tr, fig=f, x=acc, y=dys[kind], units="points"))
        acc += w
    return arts


def fmt(v, nd=2):
    """Round half up on the decimal value (17/40 = 0.425 prints as 0.43), not on the binary float."""
    return str(Decimal(repr(round(float(v), 9))).quantize(Decimal(10) ** -nd, ROUND_HALF_UP))


def frame(ax, xticks=None, yticks=None, xlim=None, ylim=None, xlabels=None, ylabels=None):
    """Floating spines that end on the outer ticks (the house frame, set by hand)."""
    if xticks is not None:
        ax.set_xticks(list(xticks))
        if xlabels is not None:
            ax.set_xticklabels(xlabels)
        ax.spines["bottom"].set_bounds(min(xticks), max(xticks))
    if yticks is not None:
        ax.set_yticks(list(yticks))
        if ylabels is not None:
            ax.set_yticklabels(ylabels)
        ax.spines["left"].set_bounds(min(yticks), max(yticks))
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.minorticks_off()


MS_PT = {"o": 3.9, "s": 3.5, "D": 3.2}


def glyph(ax, x, y, model, scale=1.0, zorder=5):
    """The mark of one model: its developer's marker in its role colour."""
    mk = R.MODEL_MARKER[model]
    ax.plot([x], [y], ls="none", marker=mk, markersize=MS_PT[mk] * scale, markerfacecolor=R.ROLE[model],
            markeredgecolor=INK, markeredgewidth=0.35, zorder=zorder, clip_on=False)


def pointer(ax, x, yc, zorder=6):
    """The mark of the model drawn: a small ink triangle pointing at its row."""
    ax.add_patch(Polygon([[x, yc - 0.55], [x + 0.7, yc], [x, yc + 0.55]], closed=True, facecolor=INK,
                         edgecolor="none", zorder=zorder))


def spread(xs, gap, lo=-np.inf, hi=np.inf):
    """Positions as close as possible to xs with at least `gap` between neighbours (order kept), within [lo, hi]."""
    xs = np.asarray(xs, float)
    order = np.argsort(xs)
    pos = xs[order].copy()
    for _ in range(400):
        moved = False
        for a in range(len(pos) - 1):
            d = pos[a + 1] - pos[a]
            if d < gap - 1e-9:
                shift = (gap - d) / 2
                pos[a] -= shift
                pos[a + 1] += shift
                moved = True
        if pos[0] < lo:
            pos += lo - pos[0]
            moved = True
        if pos[-1] > hi:
            pos -= pos[-1] - hi
            moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


# ---------------------------------------------------------------------------------------------------
# the outcome of every sampled unit: a tile matrix (label metrics) or rows of points (numeric metrics)
# ---------------------------------------------------------------------------------------------------
SW = 42.0                    # width of a unit block
GX, TX0, TP, TW = 1.7, 3.3, 0.80, 0.62      # mark centre, first tile, tile pitch and width
RP, TH, HDR = 2.0, 1.5, 3.1                # row pitch, tile height, header height
VX = SW - 0.1                # right edge of the value column


def strip_tiles(key, x, y, cid, vals, named, metric_name, panel, header=True, value_fn=None):
    """One row of forty tiles per model: filled, the unit was answered correctly; open, wrongly; a dash, the
    unit was left out of the score (an answer that used a tool). Columns are ordered by the number of
    models right. With header=False the block takes the header of the block above it in its column."""
    models = [m for m in MODELS if m in vals]
    units = sorted(next(iter(vals.values())))
    n_right = {u: sum(1 for m in models if vals[m][u] == 1.0) for u in units}
    order = sorted(units, key=lambda u: (-n_right[u], u))
    hdr = HDR if header else 0.35
    ax = AX(key, x, y, SW, hdr + RP * len(models) + 0.3, mm=True)
    filled, opened, dashes, fc, ec, dc = [], [], [], [], [], []
    for r, m in enumerate(models):
        yc = hdr + (r + 0.5) * RP
        glyph(ax, GX, yc, m)
        if m == named:
            pointer(ax, 0.05, yc)
        c = R.ROLE[m]
        for k, u in enumerate(order):
            v = vals[m][u]
            x0 = TX0 + k * TP
            if v is None:
                dashes.append([(x0, yc), (x0 + TW, yc)])
                dc.append(c)
                continue
            rect = Rectangle((x0, yc - TH / 2), TW, TH)
            if v == 1.0:
                filled.append(rect)
                fc.append(c)
            else:
                opened.append(rect)
                ec.append(c)
        value = value_fn(m) if value_fn else stored_score(cid, m)
        T(ax, VX, yc, fmt(value), ha="right", fs=FS_CELL)
        PROV.add(panel, cid, m, f"value printed beside the tiles ({metric_name})", round(float(value), 6),
                 "computed in fig3.py" if value_fn else "MS/data/scores.csv")
    ax.add_collection(PatchCollection(filled, facecolors=fc, edgecolors=fc, linewidths=0.2, zorder=3))
    ax.add_collection(PatchCollection(opened, facecolors="white", edgecolors=ec, linewidths=0.5, zorder=3))
    if dashes:
        ax.add_collection(LineCollection(dashes, colors=dc, linewidths=0.7, zorder=3))
    k0 = order.index(UNIT)
    ax.add_patch(Rectangle((TX0 + k0 * TP - (TP - TW) / 2 - 0.12, hdr - 0.22), TP + 0.24, RP * len(models) + 0.44,
                           facecolor="none", edgecolor=INK, linewidth=0.55, zorder=7))
    if header:
        T(ax, TX0, hdr - 0.55, f"Units ($n$ = {len(units)})", va="bottom")
        T(ax, VX, hdr - 0.55, metric_name, ha="right", va="bottom")
    PROV.add(panel, cid, "", "units sampled", len(units), rel(CONV / cid / "grading.json"))
    PROV.add(panel, cid, "", "column of the drawn unit after sorting by models correct", k0 + 1, "computed in fig3.py")
    return ax


def swarm(xmm, d=0.72, step=0.21, layers=(0, 1, -1, 2, -2)):
    """Vertical offsets (in row units) so that no two points of a row closer than d mm share a layer."""
    xmm = np.asarray(xmm, float)
    lay = np.zeros(len(xmm), int)
    done = []
    for i in np.argsort(xmm):
        best, best_hits = 0, None
        for L_ in layers:
            hits = sum(1 for j in done if lay[j] == L_ and abs(xmm[j] - xmm[i]) < d)
            if hits == 0:
                best, best_hits = L_, 0
                break
            if best_hits is None or hits < best_hits:
                best, best_hits = L_, hits
        lay[i] = best
        done.append(i)
    return lay * step


def strip_points(key, x, y, cid, vals, named, xlabel, xlim, ticks, panel, log=False, ticklabels=None,
                 extra=None, value_fmt=fmt, rp=RP, hdr=HDR):
    """Rows of forty points on the benchmark's per-unit scale (swarmed within the row); the ringed point is
    the drawn unit, the tick the mean. `extra` rows are drawn with the baseline's cross and named in the row."""
    rows = [(m, vals[m], stored_score(cid, m)) for m in MODELS if m in vals] + list(extra or [])
    n = len(rows)
    hh = hdr + rp * n
    gax = AX(key + "_marks", x, y, SW, hh + 0.3, mm=True)
    AW = 31.2
    pad = 0.3                                         # rows of room above and below for the swarm
    ax = AX(key, x + TX0, y + hdr - pad * rp, AW, rp * (n + 2 * pad))
    ax.set_ylim(n - 0.5 + pad, -0.5 - pad)
    lo_, hi_ = xlim

    def to_mm(v):
        v = np.asarray(v, float)
        if log:
            return (np.log10(v) - np.log10(lo_)) / (np.log10(hi_) - np.log10(lo_)) * AW
        return (v - lo_) / (hi_ - lo_) * AW

    for r, (m, v, mean) in enumerate(rows):
        yc = hdr + (r + 0.5) * rp
        us = [u for u in sorted(v) if v[u] is not None]
        arr = np.array([v[u] for u in us], float)
        off = swarm(to_mm(arr), step=0.21 * RP / rp)
        if m in R.ROLE and m in R.MODEL_MARKER:
            glyph(gax, GX, yc, m)
            mk, c = R.MODEL_MARKER[m], R.ROLE[m]
            if m == named:
                pointer(gax, 0.05, yc)
        else:
            mk, c = "X", BASE_C
            gax.plot([GX], [yc], ls="none", marker=mk, markersize=3.6, markerfacecolor=c, markeredgecolor=INK,
                     markeredgewidth=0.3, clip_on=False)
            T(ax, lo_ * (1.25 if log else 1) + (0 if log else 0.01 * (hi_ - lo_)), r, m[0].upper() + m[1:],
              va="center")
        ax.scatter(arr, r + off, s=5.5, marker=mk, c=c, alpha=0.75, edgecolors="none", linewidths=0,
                   clip_on=False, zorder=3)
        if v.get(UNIT) is not None:
            k = us.index(UNIT)
            ax.scatter([v[UNIT]], [r + off[k]], s=11, marker=mk, c=c, edgecolors=INK, linewidths=0.6,
                       clip_on=False, zorder=5)
        ax.plot([mean, mean], [r - 0.42, r + 0.42], color=INK, lw=0.9, solid_capstyle="butt", zorder=4)
        T(gax, VX, yc, value_fmt(mean), ha="right", fs=FS_CELL)
    if log:
        ax.set_xscale("log")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    frame(ax, xticks=ticks, xlim=xlim, xlabels=ticklabels)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="x", pad=1.5)
    # the column header names the tick: a short tick beside "Mean"
    T(gax, VX, hdr - 0.55, "Mean", ha="right", va="bottom")
    gax.plot([VX - 9.6, VX - 9.6], [hdr - 2.55, hdr - 0.95], color=INK, lw=0.9, solid_capstyle="butt")
    allow_dead_margin(ax, "both", reason="rows of points share the per-unit scale of the benchmark")
    return ax


# ===================================================================================================
# layout (mm): five rows; the right-hand column XR holds the unit blocks of b, c, d, e and f and panel h
# ===================================================================================================
Y1, Y2, Y3, Y4, Y5 = 0.0, 30.3, 62.0, 104.4, 127.2
XR = W_MM - SW                 # left edge of the right-hand unit blocks

# ===================================================================================================
# a: one unit, from record to answer to key (native vector inset), and the key to every mark
# ===================================================================================================
ax = AX("a", 0.0, 0.0, 51.0, 29.4, mm=True)


def sheet(ax, x, y, w, h, edge, face="white", lines=3, lw=0.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={0.5}", facecolor=face,
                                edgecolor=edge, linewidth=lw, zorder=3))
    for i in range(lines):
        yy = y + h * (0.27 + 0.23 * i)
        ax.plot([x + w * 0.18, x + w * (0.82 if i < lines - 1 else 0.55)], [yy, yy], color=edge, lw=lw,
                solid_capstyle="butt", zorder=4)


def arrow(ax, p, q, lw=0.7, color=INK):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5.5, color=color, lw=lw, shrinkA=0,
                                 shrinkB=0, zorder=2))


FY = 5.6                                              # centre line of the flow
sheet(ax, 6.2, FY - 3.2, 5.2, 6.4, REC, lines=3)
arrow(ax, (12.4, FY), (15.4, FY))
for k, dev in enumerate(("Gemini", "GPT", "Claude")):                       # three developers, one module each
    ax.add_patch(FancyBboxPatch((16.2 + 0.9 * (2 - k), FY - 2.9 + 0.75 * (k - 1)), 6.2, 4.6,
                                boxstyle="round,pad=0,rounding_size=1.0", facecolor=R.ROLE[dev], edgecolor=INK,
                                linewidth=0.5, zorder=3 + k))
arrow(ax, (25.6, FY), (28.6, FY))
sheet(ax, 29.4, FY - 2.4, 4.6, 4.8, INK, lines=2)
arrow(ax, (34.8, FY), (38.2, FY))
ax.plot([39.6], [FY], ls="none", marker="o", markersize=6.6, markerfacecolor="white", markeredgecolor=INK,
        markeredgewidth=0.7, zorder=4)
T(ax, 39.6, FY, "=", ha="center", va="center_baseline", fs=FS, zorder=5)
sheet(ax, 37.3, FY + 4.1, 4.6, 4.6, KEY_C, lines=2)
arrow(ax, (39.6, FY + 3.9), (39.6, FY + 1.5))
arrow(ax, (41.0, FY), (43.4, FY))
ax.add_patch(Rectangle((44.0, FY - 2.4), 1.5, 2.1, facecolor=INK, edgecolor=INK, lw=0.3))
ax.add_patch(Rectangle((44.0, FY + 0.3), 1.5, 2.1, facecolor="white", edgecolor=INK, lw=0.5))
T(ax, 8.8, FY + 4.9, "Record", ha="center")
T(ax, 20.2, FY + 4.9, "Model", ha="center")
T(ax, 31.0, FY + 4.9, "Answer", ha="center")
T(ax, 42.6, FY + 6.4, "Key")
T(ax, 46.0, FY - 1.35, "Right")
T(ax, 46.0, FY + 1.35, "Wrong")
# the seven models in the order of every unit block, then the marks that every block uses
KY, KP = 16.4, 2.62
col1, col2 = 1.9, 25.6
for r, m in enumerate(MODELS[:4]):
    glyph(ax, col1, KY + KP * r, m, scale=1.15)
    T(ax, col1 + 1.7, KY + KP * r, R.MODEL_LABEL[m])
for r, m in enumerate(MODELS[4:]):
    glyph(ax, col2, KY + KP * r, m, scale=1.15)
    T(ax, col2 + 1.7, KY + KP * r, R.MODEL_LABEL[m])
y4 = KY + KP * 4
pointer(ax, 1.45, y4, zorder=5)
T(ax, col1 + 1.7, y4, "Model drawn")
y3 = KY + KP * 3                                       # free slot of the Gemini column
ax.plot([col2 - 0.6, col2 + 0.6], [y3, y3], color=INK, lw=0.7, solid_capstyle="butt")
T(ax, col2 + 1.7, y3, "Not scored")
ax.add_patch(Rectangle((col2 - 0.5, y4 - 1.0), 1.0, 2.0, facecolor="none", edgecolor=INK, linewidth=0.55))
ax.plot([col2 + 1.6], [y4], ls="none", marker="o", markersize=2.4, markerfacecolor="white", markeredgecolor=INK,
        markeredgewidth=0.6)
T(ax, col2 + 2.9, y4, "Unit drawn")

# ===================================================================================================
# b: RNA strand to secondary structure
# ===================================================================================================
CID = "w8-archiveii-full"
NM = named_model(CID)
_, lines, _ = record_lines(CID)
seq = after(lines, "RNA sequence").strip()
L = len(seq)
row_b = unit_table(CID)[NM][UNIT]
pred = {tuple(sorted(p)) for p in row_b["answer"]}
truth = {tuple(sorted(p)) for p in row_b["key"]}
shared = pred & truth
check_close(2 * len(shared) / (len(pred) + len(truth)), row_b["score"], "base-pair F1 of the drawn strand", 1e-9)
helices = {}
for mh in re.finditer(r"- \*\*(H\d+\w*)[^*]*\*\*(.*)", row_b["text"]):
    helices[mh.group(1)] = [[int(a), int(b)] for a, b in re.findall(r"(\d+)-(\d+)", mh.group(2))]
if {tuple(p) for v in helices.values() for p in v} != pred:
    raise AssertionError("helix lists of the answer do not add up to its answer line")
ASSIGN["b"] = {"benchmark": CID, "model": NM, "unit": UNIT, "length": L, "pairs_answer": len(pred),
               "pairs_key": len(truth), "pairs_shared": len(shared), "f1": row_b["score"],
               "helices_named_in_answer": {h: {"pairs": v, "pairs_in_key": sum(tuple(p) in truth for p in v)}
                                           for h, v in helices.items()}}
src_b = rel(CONV / CID)
for i, j in sorted(pred):
    PROV.add("b", CID, NM, "answer base pair" + (" (in key)" if (i, j) in shared else ""), f"{i}-{j}",
             f"{src_b}/runs/{NM}/predictions.jsonl")
for i, j in sorted(truth):
    PROV.add("b", CID, "key", "key base pair", f"{i}-{j}", f"{src_b}/grading.json")
PROV.add("b", CID, "record", "strand length (nt)", L, f"{src_b}/prompts.jsonl")
PROV.add("b", CID, "record", "strand, 5' to 3'", seq, f"{src_b}/prompts.jsonl")
PROV.add("b", CID, NM, "base-pair F1 of the drawn strand", round(row_b["score"], 6), "recomputed, scorer of the benchmark")
PROV.add("b", CID, NM, "base pairs shared by answer and key", len(shared), "computed in fig3.py")

BW, BH = 83.4, 28.6
ax = AX("b", 54.5, 0.4, BW, BH, mm=True)
x0b, x1b = 3.6, BW - 3.6
sx = (x1b - x0b) / (L - 1)
yb = 14.3
hk = 11.6 / max(j - i for i, j in pred | truth)        # mm of arc height per nucleotide of span
tt = np.linspace(0, np.pi, 40)


def arcs(pairs, sign):
    segs = []
    for i, j in pairs:
        cx, rx, ry = x0b + ((i + j) / 2 - 1) * sx, (j - i) * sx / 2, (j - i) * hk
        segs.append(np.column_stack([cx + rx * np.cos(tt), yb - sign * (0.75 + ry * np.sin(tt))]))
    return segs


cm = R.ROLE[NM]
ax.add_collection(LineCollection(arcs(sorted(pred - shared), +1), colors=cm, linewidths=0.35, zorder=2))
ax.add_collection(LineCollection(arcs(sorted(shared), +1), colors=cm, linewidths=0.9, zorder=3))
ax.add_collection(LineCollection(arcs(sorted(truth - shared), -1), colors=KEY_C, linewidths=0.3, zorder=2))
ax.add_collection(LineCollection(arcs(sorted(shared), -1), colors=KEY_C, linewidths=0.9, zorder=3))
# the record: the strand itself, 5' to 3'
ax.add_patch(Rectangle((x0b - 0.5 * sx, yb - 0.6), (L) * sx, 1.2, facecolor=REC, edgecolor="none", zorder=4))
T(ax, x0b - 0.5, yb, "5′", ha="right")
T(ax, x1b + 0.5, yb, "3′", ha="left")
glyph(ax, 1.4, yb - 10.8, NM)
T(ax, 3.0, yb - 10.8, R.MODEL_SHORT[NM])
T(ax, BW - 0.3, 1.7, f"F1 = {fmt(row_b['score'])}", ha="right")
T(ax, 0.5, yb + 10.8, "Key")
T(ax, BW - 0.3, BH - 1.5, f"{L} nucleotides", ha="right")
vals = outcomes(CID, "b")
strip_points("b_units", XR, 1.0, CID, vals, NM, f"F1 per strand ($n$ = {len(vals[NM])})", (-0.04, 1.04),
             [0, 0.5, 1], "b", ticklabels=["0", "0.5", "1"])

# ===================================================================================================
# c: NMR peak lists to a structure
# ===================================================================================================
CID = "w6-nmrarena"
NM = named_model(CID)
_, lines, _ = record_lines(CID)


def nmr_signals(line):
    head, body = line.split(" δ ", 1)
    out = []
    for it in re.split(r",\s*(?![^()]*\))", body):
        m = re.match(r"(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?\s*(?:\((.*)\))?", it.strip())
        hi, lo, note = float(m.group(1)), float(m.group(2) or m.group(1)), m.group(3) or ""
        nh = re.search(r"(\d+)H", note)
        out.append({"shift": m.group(1), "ppm": (hi + lo) / 2, "hi": hi, "lo": lo, "note": note,
                    "nH": int(nh.group(1)) if nh else None})
    return head, out


h_head, h_sig = nmr_signals(after(lines, "Proton NMR"))
c_head, c_sig = nmr_signals(after(lines, "Carbon-13 NMR"))
row_c = unit_table(CID)[NM][UNIT]
# assignments stated in the answer: every bullet of the form "- **group:** text"; a shift is taken when it is a
# peak of the record; a clause "X at <shift>" names its own group
h_set, c_set = {s["shift"] for s in h_sig}, {s["shift"] for s in c_sig}
groups = {}
for line in row_c["text"].split("\n"):
    mb = re.match(r"- \*\*(.+?):\*\*(.*)", line)
    if not mb:
        continue
    head = re.sub(r"\s*\(.*\)$", "", mb.group(1)).removesuffix(" group")
    for clause in mb.group(2).split(";"):
        sub = re.match(r"\s*([A-Za-z][\w–-]*) at (\d+\.\d+)", clause)
        name = sub.group(1) if sub else head
        for num in re.findall(r"(?<![\d.])(\d+\.\d+)(?![\d.])", clause):
            if num in h_set:
                groups.setdefault(name, {"1H": [], "13C": []})["1H"].append(num)
            elif num in c_set:
                groups.setdefault(name, {"1H": [], "13C": []})["13C"].append(num)
if not groups:
    raise AssertionError("no assignment parsed from the NMR answer")
tag_of = {name: k + 1 for k, name in enumerate(groups)}
# atoms of each named group in the answer's own structure (substructure patterns written for these group names)
GROUP_SMARTS = {"Tosyl": "[CH3]c1ccc(S(=O)(=O))cc1", "Aryl methyl ester": "[$(C(c)(=O)O[CH3]),$(O(C(c)=O)[CH3])]",
                "2-Fluorovinyl": "[$([CH2]=C(F)),$(C(F)=[CH2])]", "CH next to CF": "[CH;X4;$([CH]C(F)=[CH2])]",
                "CH–N": "[CH;X4;$([CH]N)]", "NH": "[NH]"}
ans_smiles, key_smiles = row_c["answer"], row_c["key"]
_, rl, _ = record_lines("w8-uspto-mit")
rx_inputs = after(rl, "Input compound SMILES").strip().split(".")
RXM = named_model("w8-uspto-mit")
row_e = unit_table("w8-uspto-mit")[RXM][UNIT]
request = {"nmr_key": {"smiles": key_smiles},
           "nmr_answer": {"smiles": ans_smiles, "match": "nmr_key",
                          "groups": {g: s for g, s in GROUP_SMARTS.items() if g in groups}}}
for k, smi in enumerate(rx_inputs):
    request[f"rxn_in_{k}"] = {"smiles": smi}
request["rxn_key"] = {"smiles": row_e["key"], "match": "rxn_in_0"}
request["rxn_answer"] = {"smiles": row_e["answer"], "match": "rxn_key"}
MOLS = mol_layouts(request)
ASSIGN["c"] = {"benchmark": CID, "model": NM, "unit": UNIT, "answer_smiles": ans_smiles, "key_smiles": key_smiles,
               "unit_score": row_c["score"],
               "same_canonical_smiles": MOLS["nmr_answer"]["canonical"] == MOLS["nmr_key"]["canonical"],
               "groups_named_in_answer": {g: {"tag": tag_of[g], **v, "atoms_in_answer_structure":
                                              MOLS["nmr_answer"]["groups"].get(g)} for g, v in groups.items()}}
src_c = rel(CONV / CID)
for s in h_sig:
    PROV.add("c", CID, "record", "1H signal (ppm); protons", s["shift"] if s["hi"] == s["lo"] else f"{s['hi']}-{s['lo']}",
             f"{src_c}/prompts.jsonl", s["nH"])
for s in c_sig:
    PROV.add("c", CID, "record", "13C signal (ppm)", s["shift"], f"{src_c}/prompts.jsonl")
for g, v in groups.items():
    for nuc in ("1H", "13C"):
        for sft in v[nuc]:
            PROV.add("c", CID, NM, f"signal assigned in the answer to '{g}' ({nuc}, ppm)", sft,
                     f"{src_c}/runs/{NM}/predictions.jsonl")
PROV.add("c", CID, NM, "unit score (1 = structure matches the key)", row_c["score"], "recomputed, scorer of the benchmark")

SPX, SPW = 6.4, 67.4
W0 = 0.05                                     # ppm width that carries one stick
axh = AX("c_1h", SPX, Y2 + 2.0, SPW, 10.0)
for s in h_sig:
    wd = max(s["hi"] - s["lo"], W0)
    s["height"] = s["nH"] * W0 / wd           # bar area in proportion to the reported number of protons
    axh.add_patch(Rectangle((s["ppm"] - wd / 2, 0), wd, s["height"], facecolor=REC_FILL if wd > W0 else REC,
                            edgecolor=REC, linewidth=0.6 if wd > W0 else 0.9, zorder=3))
    if wd > W0:                               # a multiplet reported as a range: its proton count at the bar
        T(axh, s["ppm"], s["height"] + 0.25, f"{s['nH']}H", ha="center", va="bottom", fs=FS_CELL)
frame(axh, xticks=[8, 6, 4, 2, 0], xlim=(8.6, -0.25), ylim=(0, 4.75))
axh.spines["left"].set_visible(False)
axh.set_yticks([])
axc = AX("c_13c", SPX, Y2 + 15.6, SPW, 8.4)
for s in c_sig:
    axc.plot([s["ppm"], s["ppm"]], [0, 1], color=REC, lw=0.5, solid_capstyle="butt", zorder=3)
frame(axc, xticks=[160, 120, 80, 40, 0], xlim=(176, -5), ylim=(0, 1.62))
axc.spines["bottom"].set_bounds(172, 0)
axc.spines["left"].set_visible(False)
axc.set_yticks([])
axc.set_xlabel("Chemical shift (ppm)")
# nucleus labels at the left of each spectrum (Arial carries the superscript digits as glyphs)
T(axh, -0.012, 0.22, "¹H", ha="right", va="center", transform=axh.transAxes)
T(axc, -0.012, 0.25, "¹³C", ha="right", va="center", transform=axc.transAxes)
allow_dead_margin(axh, "both", reason="stick spectrum: the shift axis runs over the conventional window")
allow_dead_margin(axc, "both", reason="stick spectrum: the shift axis runs over the conventional window")
cmod = R.ROLE[NM]


def tag(ax, x, y, n, transform=None, r_pt=3.3, color=None):
    kw = {} if transform is None else {"transform": transform}
    ax.plot([x], [y], ls="none", marker="o", markersize=2 * r_pt, markerfacecolor=color or cmod,
            markeredgecolor="none", zorder=8, clip_on=False, **kw)
    ax.text(x, y, str(n), ha="center", va="center_baseline", fontsize=FS_CELL, color="white", zorder=9, **kw)


def tags_on_axis(ax, sig, nuc, ytop, mm_per_unit):
    """A tag above every signal the answer assigns, spread so that neighbouring tags do not touch."""
    items = []
    for g, v in groups.items():
        for sft in v[nuc]:
            s = next(z for z in sig if z["shift"] == sft)
            items.append((s["ppm"], s.get("height", 1.0), tag_of[g]))
    items.sort(reverse=True)
    merged = []
    for ppm, h, n in items:
        if merged and merged[-1][2] == n and abs(merged[-1][0][-1] - ppm) * mm_per_unit < 2.6:
            merged[-1][0].append(ppm)
            merged[-1][1].append(h)
        else:
            merged.append(([ppm], [h], n))
    centre = [float(np.mean(p)) for p, _, _ in merged]
    pos = spread([-c * mm_per_unit for c in centre], 2.75)
    for (ppms, hs, n), px in zip(merged, pos):
        xt = -px / mm_per_unit
        for ppm, h in zip(ppms, hs):
            ax.plot([ppm, xt], [h + ytop * 0.035, ytop * 0.80], color=cmod, lw=0.5, zorder=6, clip_on=False)
        tag(ax, xt, ytop * 0.875, n)


tags_on_axis(axh, h_sig, "1H", 4.75, SPW / 8.85)
tags_on_axis(axc, c_sig, "13C", 1.62, SPW / 181)

# structures: the answer and the key
MW = XR - (SPX + SPW) - 3.4
axm = AX("c_mol", SPX + SPW + 2.2, Y2 + 0.4, MW, 29.6, mm=True)


def draw_mol(ax, mol, cx, cy, s, color, lw=0.75, fs=FS, tags=None):
    """Skeletal formula from saved 2D coordinates (s mm per coordinate unit; a bond is 1.5 units)."""
    at, bonds = mol["atoms"], mol["bonds"]
    xs, ys = np.array([a["x"] for a in at]), np.array([a["y"] for a in at])
    mx, my = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    P = np.column_stack([cx + (xs - mx) * s, cy - (ys - my) * s])
    ring_c = [P[r].mean(axis=0) for r in mol["rings"]]
    lab = {}
    for i, a in enumerate(at):
        if a["el"] == "C" and a["nbr"]:
            continue
        h = a["h"]
        if not a["nbr"]:                                  # a free molecule: H, its count as an index, the element
            segs = ([("H", None)] + ([(str(h), "sub")] if h > 1 else [])) if h else []
            lab[i] = (segs + [(a["el"], None)] if a["el"] != "C" else [("CH", None), ("4", "sub")], "center")
            continue
        hs = [] if h == 0 else [("H", None)] if h == 1 else [("H", None), (str(h), "sub")]
        if h == 0:
            lab[i] = ([(a["el"], None)], "center")
        else:
            right = np.mean([P[j][0] for j in a["nbr"]]) <= P[i][0] + 1e-6      # neighbours on the left: H goes right
            lab[i] = (([(a["el"], None)] + hs, "left") if right else (hs + [(a["el"], None)], "right"))
    rad = 0.62 * fs * PT                     # clearance around an atom label
    for b in bonds:
        i, j = b["a"], b["b"]
        p, q = P[i].copy(), P[j].copy()
        d = q - p
        ln = np.hypot(*d)
        u = d / ln
        if i in lab:
            p = p + u * min(rad, ln * 0.46)
        if j in lab:
            q = q - u * min(rad, ln * 0.46)
        nrm = np.array([-u[1], u[0]])
        if b["order"] == 2:
            rings = [c for c, r in zip(ring_c, mol["rings"]) if i in r and j in r]
            if rings:                                    # ring double bond: second line on the inside, shortened
                side = np.sign(np.dot(rings[0] - (p + q) / 2, nrm)) or 1.0
                off = nrm * side * 0.22 * 1.5 * s * 0.62
                ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, solid_capstyle="round", zorder=4)
                sh_i = 0.22 if i in lab else 0.14
                sh_j = 0.22 if j in lab else 0.14
                p2, q2 = p + u * ln * sh_i + off, q - u * ln * sh_j + off
                ax.plot([p2[0], q2[0]], [p2[1], q2[1]], color=color, lw=lw, solid_capstyle="round", zorder=4)
            else:
                off = nrm * 0.105 * 1.5 * s
                for sg in (-1, 1):
                    ax.plot([p[0] + sg * off[0], q[0] + sg * off[0]], [p[1] + sg * off[1], q[1] + sg * off[1]],
                            color=color, lw=lw, solid_capstyle="round", zorder=4)
        else:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, solid_capstyle="round", zorder=4)
    obstacles = [P[i] for i in range(len(at))] + [P[b["a"]] + f_ * (P[b["b"]] - P[b["a"]]) for b in bonds
                                                  for f_ in (0.25, 0.5, 0.75)]
    for i, (segs, ha) in lab.items():
        dx = 0.0 if ha == "center" else (-0.33 * fs * PT if ha == "left" else 0.33 * fs * PT)
        pe = [patheffects.withStroke(linewidth=1.5, foreground="white")] if at[i]["nbr"] else None
        T_seq(ax, P[i][0] + dx, P[i][1], segs, ha=ha, va="center_baseline", fs=fs, zorder=6, path_effects=pe)
        if ha != "center":                               # the hydrogens of the label take room as well
            obstacles.append(P[i] + np.array([1.7 if ha == "left" else -1.7, 0.0]))
    placed = []
    for n, atoms in (tags or {}).items():
        g = P[atoms].mean(axis=0)
        ring = [c for c, r in zip(ring_c, mol["rings"]) if set(r) <= set(atoms)]
        if ring:
            tag(ax, ring[0][0], ring[0][1], n)           # a group with a ring: the tag sits in the ring
            placed.append(ring[0])
            continue
        best = None
        for r_ in (3.0, 3.6, 4.2, 4.8, 5.4, 6.0):
            for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
                c = g + r_ * np.array([np.cos(ang), np.sin(ang)])
                d = min(min(np.hypot(*(c - o)) for o in obstacles),
                        min([np.hypot(*(c - q)) - 1.2 for q in placed] or [9.0]))
                score = min(d, 2.1) - 0.02 * r_ + 0.001 * d      # clear of everything first, then as near as possible
                if best is None or score > best[0]:
                    best = (score, c)
        c = best[1]
        u = (g - c) / np.hypot(*(g - c))
        ax.plot([c[0] + u[0] * 1.2, g[0] - u[0] * 0.75], [c[1] + u[1] * 1.2, g[1] - u[1] * 0.75], color=cmod,
                lw=0.5, zorder=5)
        tag(ax, c[0], c[1], n)
        placed.append(c)
    return P


m_ans, m_key = MOLS["nmr_answer"], MOLS["nmr_key"]
span = max(a["x"] for a in m_key["atoms"]) - min(a["x"] for a in m_key["atoms"])
sc = (MW / 2 - 3.2) / span
tags_c = {tag_of[g]: sorted({i for hit in hits for i in hit}) for g, hits in m_ans["groups"].items() if hits}
if set(tags_c) != set(tag_of.values()):
    raise AssertionError("a group named in the NMR answer was not found in its structure")
draw_mol(axm, m_ans, MW * 0.25 + 0.6, 16.4, sc, cmod, tags=tags_c)
draw_mol(axm, m_key, MW * 0.75 + 0.9, 16.4, sc, KEY_C)
glyph(axm, 1.3, 1.7, NM)
T(axm, 2.9, 1.7, R.MODEL_SHORT[NM])
T(axm, MW * 0.5 + 2.6, 1.7, "Key")
vals = outcomes(CID, "c")
strip_tiles("c_units", XR, Y2 + 0.4, CID, vals, NM, "Accuracy", "c")
# the group names of the answer, once, beside their tags
axk = AX("c_groups", XR, Y2 + 20.0, SW, 9.6, mm=True)
names = list(groups)
for r in range(0, len(names), 2):
    xk = 1.7
    for g in names[r:r + 2]:
        tag(axk, xk, 1.6 + 3.05 * (r // 2), tag_of[g])
        t = T(axk, xk + 1.8, 1.6 + 3.05 * (r // 2), g)
        fig.canvas.draw()
        xk = t.get_window_extent().transformed(axk.transData.inverted()).x1 + 3.0

# ===================================================================================================
# d (hero): MS/MS spectrum to a peptide; the answer's y-ion ladder with its residues and the key's
# ===================================================================================================
CID = "w8-nine-species-yeast"
NM = named_model(CID)
_, lines, body = record_lines(CID)
mz = np.array(json.loads(after(lines, "Fragment m/z")), float)
inten = np.array(json.loads(after(lines, "Fragment intensities")), float)
prec_mz = float(next(l.split(":", 1)[1] for l in body if l.startswith("Precursor m/z")))
prec_z = int(next(l.split(":", 1)[1] for l in body if l.startswith("Precursor charge")))
relint = inten / inten.max()
row_d = unit_table(CID)[NM][UNIT]
# fragment ions stated in the answer: "$y_{k} = m$ ($\Delta = d$, $\text{residue}$)"
pat = re.compile(r"\$y_\{?(\d+)\}? = ([\d.]+)\$ \(\$(?:\\Delta = ([\d.]+)\$, \$)?\\text\{([^}]+)\}\$\)")
yions = []
for n, m, dlt, res in pat.findall(row_d["text"]):
    k = int(np.abs(mz - float(m)).argmin())
    yions.append({"ion": f"y{n}", "n": int(n), "stated_mz": float(m),
                  "record_mz": float(mz[k]) if abs(mz[k] - float(m)) < 0.01 else None,
                  "relative_intensity": float(relint[k]) if abs(mz[k] - float(m)) < 0.01 else None, "residue": res,
                  "peak_index": k})
if len(yions) < 3:
    raise AssertionError("no fragment-ion ladder parsed from the MS/MS answer")
mlast = re.search(r"\$\[\\text\{M\}\+\\text\{H\}\]\^\+ - y_\{?(\d+)\}? = ([\d.]+)\$ \(\$\\text\{([^}]+)\}\$\)", row_d["text"])
mobs = re.search(r"observed at \$([\d.]+)\$", row_d["text"])
ans_seq, key_seq = row_d["answer"], row_d["key"]
answers_d = {m: unit_table(CID)[m][UNIT]["answer"] for m in unit_table(CID)}
ASSIGN["d"] = {"benchmark": CID, "model": NM, "unit": UNIT, "answer": ans_seq, "key": key_seq,
               "unit_score": row_d["score"], "precursor_mz": prec_mz, "precursor_charge": prec_z,
               "y_ions_stated_in_answer": yions,
               "last_residue_stated": mlast.group(3) if mlast else None,
               "singly_charged_precursor_stated_as_observed": float(mobs.group(1)) if mobs else None,
               "answers_of_the_seven_models_on_this_unit": answers_d}
src_d = rel(CONV / CID)
for a, b in zip(mz, relint):
    PROV.add("d", CID, "record", "fragment m/z; relative intensity", a, f"{src_d}/prompts.jsonl", round(float(b), 6))
for yi in yions:
    PROV.add("d", CID, NM, f"{yi['ion']} m/z stated in the answer ({yi['residue']}); matching record peak",
             yi["stated_mz"], f"{src_d}/runs/{NM}/predictions.jsonl", yi["record_mz"] if yi["record_mz"] else "none")
PROV.add("d", CID, NM, "answer sequence", ans_seq, f"{src_d}/runs/{NM}/predictions.jsonl")
PROV.add("d", CID, "key", "key sequence", key_seq, f"{src_d}/grading.json")
PROV.add("d", CID, NM, "unit score (1 = peptide matches the key)", row_d["score"], "recomputed, scorer of the benchmark")

DX = 17.0
DW = XR - 4.6 - DX
D_TOP, D_H = Y3 + 1.5, 34.0
axd = AX("d", DX, D_TOP, DW, D_H)
yt = np.sqrt(relint)
named_idx = {yi["peak_index"] for yi in yions if yi["record_mz"]}
if mobs and np.abs(mz - float(mobs.group(1))).min() < 0.01:
    named_idx.add(int(np.abs(mz - float(mobs.group(1))).argmin()))
cm = R.ROLE[NM]
other = [k for k in range(len(mz)) if k not in named_idx]
axd.add_collection(LineCollection([[(mz[k], 0), (mz[k], yt[k])] for k in other], colors=REC, linewidths=0.65, zorder=2))
axd.add_collection(LineCollection([[(mz[k], 0), (mz[k], yt[k])] for k in sorted(named_idx)], colors=cm,
                                  linewidths=1.3, zorder=3))
YTOP = 1.50
YL, YA, YK = 1.155, 1.245, 1.40               # ladder line, answer residues, key residues (axis units)
ticks_mz = [yi["record_mz"] for yi in yions if yi["record_mz"]]
ends = [90.0] + ticks_mz
m_h = None
if mobs and np.abs(mz - float(mobs.group(1))).min() < 0.01:
    m_h = float(mz[np.abs(mz - float(mobs.group(1))).argmin()])
    ends.append(m_h)
axd.plot([ends[0], ends[-1]], [YL, YL], color=cm, lw=0.8, zorder=3, solid_capstyle="butt")
for e_ in ends[1:]:
    k = int(np.abs(mz - e_).argmin())
    axd.plot([e_, e_], [yt[k] + 0.02, YL], color=cm, lw=0.35, ls=(0, (1.5, 1.5)), zorder=1)
    axd.plot([e_, e_], [YL - 0.03, YL + 0.03], color=cm, lw=0.8, zorder=3)
# residues of the answer and of the key on the steps of the ladder, which runs from the C terminus (y1)
if len(ends) - 1 != len(ans_seq) or len(ans_seq) != len(key_seq):
    raise AssertionError("the ladder steps do not match the length of the answer")
for k, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
    xm = (max(a, 100) + b) / 2
    T(axd, xm, YA, ans_seq[::-1][k], ha="center", va="center")
    T(axd, xm, YK, key_seq[::-1][k], ha="center", va="center")
# ion labels to the right of their ticks: y1, every fifth y ion, and the singly charged precursor
lab_ions = [yi for yi in yions if yi["record_mz"] and (yi["n"] == 1 or yi["n"] % 5 == 0)]
for yi in lab_ions:
    T_seq(axd, yi["record_mz"], YL - 0.035, [("y", None), (str(yi["n"]), "sub")], va="top",
          transform=offset_copy(axd.transData, fig=fig, x=1.6, y=0, units="points"))
if m_h:
    T_seq(axd, m_h, YL - 0.035, [("MH", None), ("+", "sup")], va="top",
          transform=offset_copy(axd.transData, fig=fig, x=1.6, y=0, units="points"))
frame(axd, xticks=[200, 600, 1000, 1400, 1800], yticks=[0, np.sqrt(0.1), np.sqrt(0.5), 1.0],
      ylabels=["0", "0.1", "0.5", "1"], xlim=(90, 1905), ylim=(0, YTOP))
axd.spines["bottom"].set_bounds(90, 1850)
axd.set_xlabel("$m/z$")
axd.set_ylabel("Relative intensity (√ scale)")
axd.yaxis.set_label_coords(-0.052, 0.34)
allow_dead_margin(axd, "both", reason="the residues and ion labels of the answer's ladder sit above and right of the spectrum")
# row names at the left of the residue rows
axr = AX("d_rows", 3.2, D_TOP, DX - 3.6, 9.0, mm=True)
y_of = lambda v: (YTOP - v) / YTOP * D_H
glyph(axr, 0.9, y_of(YA), NM)
T(axr, 2.4, y_of(YA), R.MODEL_SHORT[NM])
T(axr, 2.4, y_of(YK), "Key")
vals = outcomes(CID, "d")
strip_tiles("d_units", XR, Y3 + 0.4, CID, vals, NM, "Accuracy", "d", header=False)

# ===================================================================================================
# e: one image (the first image benchmark of the suite), in the right-hand column under d
# ===================================================================================================
image_tests = [t for t in TESTS.index if TESTS.loc[t, "channel"] == "image"]
CID = image_tests[0]
NM = named_model(CID)
prow, _, _ = record_lines(CID)
ipath = need(CONV / CID / "attachments" / prow["attachments"][0]["path"])
img = np.asarray(Image.open(ipath).convert("RGB"))
card_f = json.loads((CONV / CID / "card.json").read_text())
labels_f = card_f["target"]["labels"]
row_f = unit_table(CID)[NM][UNIT]
short = lambda s: re.sub(r"\(.*\)", "", str(s)).strip()
ans_f, key_f = short(labels_f.get(str(row_f["answer"]), row_f["answer"])), short(labels_f.get(str(row_f["key"]), row_f["key"]))
ASSIGN["e"] = {"benchmark": CID, "model": NM, "unit": UNIT, "image": rel(ipath), "pixels": list(img.shape),
               "answer": ans_f, "key": key_f, "unit_score": row_f["score"]}
PROV.add("e", CID, "record", "image (pixels wide x high x channels)", "x".join(map(str, img.shape)), rel(ipath))
PROV.add("e", CID, "record", "image sha256", hashlib.sha256(ipath.read_bytes()).hexdigest(), rel(ipath))
for yy_ in range(img.shape[0]):
    for xx_ in range(img.shape[1]):
        PROV.add("e", CID, "record", f"pixel row {yy_ + 1} column {xx_ + 1} (red; green, blue in lo, hi)",
                 int(img[yy_, xx_, 0]), rel(ipath), int(img[yy_, xx_, 1]), int(img[yy_, xx_, 2]))
PROV.add("e", CID, NM, "answer", ans_f, f"{rel(CONV / CID)}/runs/{NM}/predictions.jsonl")
PROV.add("e", CID, "key", "key", key_f, f"{rel(CONV / CID)}/grading.json")
EY = Y3 + 18.2
vals = outcomes(CID, "e")
strip_tiles("e_units", XR, EY, CID, vals, NM, "Accuracy", "e", header=False)
IMG = 13.4
axi = AX("e", XR + 0.6, EY + 10.4, IMG, IMG)
rep = max(1, int(np.ceil(IMG / 25.4 * 600 / img.shape[1])))        # stored pixels repeated to 600 dpi or more
axi.imshow(np.kron(img, np.ones((rep, rep, 1), dtype=img.dtype)), interpolation="none")
axi.set_xticks([])
axi.set_yticks([])
for sp in axi.spines.values():
    sp.set_visible(True)
    sp.set_color(REC_DENSE)
    sp.set_linewidth(0.8)
mark_pictorial(axi)
axt = AX("e_text", XR + IMG + 1.6, EY + 10.4, SW - IMG - 1.6, IMG, mm=True)
glyph(axt, 1.3, 2.2, NM)
T(axt, 2.9, 2.2, f"{R.MODEL_SHORT[NM]}: {ans_f}")
T(axt, 0.3, 6.4, f"Key: {key_f}")
T_seq(axt, 0.3, 10.8, [(f"{img.shape[1]} × {img.shape[0]} pixels", None)])

# ===================================================================================================
# f: one cell's ranked expression to a cell type (full width)
# ===================================================================================================
CID = "w6-scgpt-hpancreas"
NM = named_model(CID)
_, lines, _ = record_lines(CID)
genes = []
for l in lines[lines.index("Gene expression") + 1:]:
    if "\t" not in l:
        break
    g, v = l.split("\t")
    genes.append((g, float(v)))
gnames = [g for g, _ in genes]
row_g = unit_table(CID)[NM][UNIT]
# genes cited in the answer, with the class the answer gives them (the sentence that cites them)
cited = {}
absent = []
for sent in re.split(r"(?<=[.!?])\s+", row_g["text"].split("ANSWER:")[0]):
    for clause in re.split(r",\s*but\s+|;\s*", sent):
        cls = ("general endocrine" if re.search(r"general endocrine", clause, re.I)
               else "absent" if re.search(r"\babsent\b", clause, re.I) else "beta cell")
        for sym in re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", clause):
            if sym in gnames and sym not in cited and cls != "absent":
                cited[sym] = cls
            elif sym not in gnames and cls == "absent" and sym not in absent:
                absent.append(sym)
if not cited:
    raise AssertionError("no gene of the record is cited in the single-cell answer")
ASSIGN["f"] = {"benchmark": CID, "model": NM, "unit": UNIT, "answer": row_g["answer"], "key": row_g["key"],
               "unit_score": row_g["score"],
               "genes_cited_in_answer": {g: {"rank": gnames.index(g) + 1, "value": dict(genes)[g], "class_in_answer": c}
                                         for g, c in cited.items()},
               "genes_stated_absent_and_absent_from_record": absent}
src_g = rel(CONV / CID)
for k, (g, v) in enumerate(genes):
    PROV.add("f", CID, "record", f"rank {k + 1}: {g}" + (f" (cited in the answer: {cited[g]})" if g in cited else ""),
             v, f"{src_g}/prompts.jsonl")
GX0, GW = 13.6, XR - 4.4 - 13.6
G_TOP, G_H = Y4 + 0.6, 15.6
axg = AX("f", GX0, G_TOP, GW, G_H)
rk = np.arange(1, len(genes) + 1)
gv = np.array([v for _, v in genes])
cmod_g = R.ROLE[NM]
bar_c = [cmod_g if g in cited else REC_FILL for g in gnames]
axg.bar(rk, gv, width=0.74, color=bar_c, edgecolor="none", zorder=3)
XL0, XL1 = 0.2, 100.8
mm_per_rank = GW / (XL1 - XL0)
# gene names set vertically above their bars; neighbours are fanned apart with an elbow leader, in rank order,
# so no leader crosses another leader or a name
cg = sorted(cited, key=gnames.index)
rnd = fig.canvas.get_renderer()


def text_len_mm(sym):
    t = axg.text(0, 0, sym, fontsize=FS, fontstyle="italic", rotation=90)
    bb = t.get_window_extent(rnd)
    t.remove()
    return bb.height / fig.dpi * 25.4, bb.width / fig.dpi * 25.4


src_x = np.array([gnames.index(s) + 1 for s in cg], float)
lab_x = spread((src_x - XL0) * mm_per_rank, 2.75, lo=1.2, hi=GW - 1.2) / mm_per_rank + XL0
ytop_ = 6.0
for _ in range(3):                                   # the data height of a name depends on the y limit
    upm = ytop_ / G_H                                # data units per mm
    lay = []
    for sym, xs_, xl_ in zip(cg, src_x, lab_x):
        hl, wl = text_len_mm(sym)
        lo_r, hi_r = min(xs_, xl_) - wl / 2 / mm_per_rank - 0.6, max(xs_, xl_) + wl / 2 / mm_per_rank + 0.6
        under = gv[(rk >= lo_r) & (rk <= hi_r)].max()
        base = under + 0.9 * upm + (0.9 * upm if abs(xl_ - xs_) * mm_per_rank > 0.3 else 0)
        lay.append((sym, xs_, xl_, base, hl * upm))
    ytop_ = max(b + h for _, _, _, b, h in lay) + 0.25 * upm
for sym, xs_, xl_, base, hlen in lay:
    top_ = gv[int(xs_) - 1]
    T(axg, xl_, base, sym, ha="center", va="bottom", rotation=90, fontstyle="italic")
    elbow = base - 0.75 * upm
    axg.plot([xs_, xs_, xl_, xl_], [top_ + 0.25 * upm, max(elbow - 0.6 * upm, top_ + 0.25 * upm), elbow,
                                    base - 0.2 * upm], color=cmod_g, lw=0.5, zorder=2, solid_joinstyle="round")
frame(axg, xticks=[1, 25, 50, 75, 100], yticks=[0, 3, 6], xlim=(XL0, XL1), ylim=(0, ytop_))
axg.set_xlabel(f"Genes of one cell, ranked ($n$ = {len(genes)})")
axg.set_ylabel("Expression\n(normalized)")
axg.yaxis.set_label_coords(-0.055, 0.30)
allow_dead_margin(axg, "y", reason="the gene names cited in the answer stand above their bars")
vals = outcomes(CID, "f")
strip_tiles("f_units", XR, Y4 + 0.4, CID, vals, NM, "Accuracy", "f", header=False)
axt = AX("f_text", XR, Y4 + 15.0, SW, 3.6, mm=True)
glyph(axt, GX, 1.6, NM)
T(axt, 3.3, 1.6, f"{R.MODEL_SHORT[NM]}: {row_g['answer']}")
T(axt, SW - 0.2, 1.6, f"Key: {row_g['key']}", ha="right")

# ===================================================================================================
# g: a 12-lead ECG to its diagnostic classes
# ===================================================================================================
CID = "w6-ptb-xl"
NM = named_model(CID)
_, lines, body = record_lines(CID)
leads = {}
for name, vals_ in zip(body, body[1:]):
    if name.strip() and re.fullmatch(r"-?\d+(,-?\d+)+", vals_):
        leads[name.strip()] = np.array(vals_.split(","), float)
hz = int(re.search(r"sampled at (\d+) Hz", lines[1]).group(1))
if len(leads) != 12 or any(len(v) != 1000 for v in leads.values()):
    raise AssertionError("the ECG record is not 12 leads of 1,000 samples")
classes = ["Normal", "Infarction", "ST/T change", "Conduction", "Hypertrophy"]     # the order of the prompt
row_h = unit_table(CID)[NM][UNIT]
ans_h, key_h = [float(v) for v in row_h["answer"]], [float(v) for v in row_h["key"]]
src_h = rel(CONV / CID)
for nm_, v in leads.items():
    PROV.add("g", CID, "record", f"lead {nm_}: 1,000 samples at {hz} Hz, minimum and maximum (microvolts); sha256 of the "
             f"sample list {hashlib.sha256(','.join(str(int(x)) for x in v).encode()).hexdigest()[:16]}",
             len(v), f"{src_h}/prompts.jsonl", int(v.min()), int(v.max()))
for c, a, k in zip(classes, ans_h, key_h):
    PROV.add("g", CID, NM, f"confidence for {c}; key", a, f"{src_h}/runs/{NM}/predictions.jsonl", int(k))
HX0, HW, HH = 4.6, 84.0, 39.6
axq = AX("g", HX0, Y5 + 1.2, HW, HH, mm=True)
names = list(leads)
seg = len(leads[names[0]]) // 4
mmps = HW / 10.0                             # mm per second
mmmv = 3.6                                   # mm per millivolt
rowy = [4.9, 13.9, 22.9, 32.6]
segs = []
LBL_W = {nm_: 1.0 + 1.25 * len(nm_) for nm_ in names}       # width of a lead name at 7 pt (mm)


def trace_y(v, r):
    return rowy[r] - v / 1000.0 * mmmv


def place_lead(nm_, t0, v_row, r, v_above=None, r_above=None):
    """Lead name at the start of its segment, above its own trace and below the trace of the row above."""
    for dt in np.arange(0.0, 1.6, 0.05):
        a, b = int((t0 + dt) * hz), int((t0 + dt) * hz + LBL_W[nm_] / mmps * hz) + 1
        a0 = a - int(t0 * hz)
        b0 = b - int(t0 * hz)
        own_top = trace_y(v_row[a0:b0].max(), r)
        y_lab = own_top - 0.6                          # bottom of the label
        if v_above is not None:
            above_low = trace_y(v_above[a0:b0].min(), r_above)
            if y_lab - 2.4 < above_low + 0.4:
                continue
        elif y_lab - 2.4 < 0.0:
            continue
        return (t0 + dt) * mmps + 0.2, y_lab
    raise AssertionError(f"no room for the name of lead {nm_}")


for k, nm_ in enumerate(names):
    cidx, ridx = k // 3, k % 3
    v = leads[nm_][cidx * seg:(cidx + 1) * seg]
    t = (cidx * seg + np.arange(seg)) / hz
    segs.append(np.column_stack([t * mmps, trace_y(v, ridx)]))
    for tt_, vv_ in zip(t, v):
        PROV.add("g", CID, "record", f"lead {nm_} at {tt_:.2f} s (microvolts)", int(vv_), f"{src_h}/prompts.jsonl")
    v_above = leads[names[k - 1]][cidx * seg:(cidx + 1) * seg] if ridx > 0 else None
    xl, yl = place_lead(nm_, cidx * seg / hz, v, ridx, v_above, ridx - 1 if ridx > 0 else None)
    T(axq, xl, yl, nm_, va="bottom")
v = leads["II"]
segs.append(np.column_stack([np.arange(len(v)) / hz * mmps, trace_y(v, 3)]))
for tt_, vv_ in zip(np.arange(len(v)) / hz, v):
    PROV.add("g", CID, "record", f"lead II, full recording, at {tt_:.2f} s (microvolts)", int(vv_), f"{src_h}/prompts.jsonl")
xl, yl = place_lead("II", 0.0, v, 3, np.array(leads["III"][:seg]), 2)
T(axq, xl, yl, "II", va="bottom")
axq.add_collection(LineCollection(segs, colors=REC_DENSE, linewidths=0.5, zorder=3))
# scale: one second and one millivolt, at the bottom right under the rhythm strip
sx0, sy0 = HW - mmps - 0.4, HH - 0.5
axq.plot([sx0, sx0 + mmps, sx0 + mmps], [sy0, sy0, sy0 - mmmv], color=INK, lw=0.8, solid_capstyle="butt",
         solid_joinstyle="miter")
T(axq, sx0 - 0.8, sy0 - 1.0, "1 s, 1 mV", ha="right")
# the answer: five confidences, and the key
CX = HX0 + HW + 2.6
axa = AX("g_answer", CX, Y5 + 0.6, SW, 20.0, mm=True)
bx0, bw = 15.6, 13.0
glyph(axa, bx0 + 0.9, 1.6, NM)
T(axa, bx0 + 2.5, 1.6, R.MODEL_SHORT[NM])
KXC = SW - 1.6
T(axa, KXC, 1.6, "Key", ha="center")
for k, (c, a_, kk) in enumerate(zip(classes, ans_h, key_h)):
    yy = 5.2 + 3.35 * k
    T(axa, bx0 - 0.9, yy, c, ha="right")
    axa.add_patch(Rectangle((bx0, yy - 0.95), bw, 1.9, facecolor="white", edgecolor=GRAY["200"], linewidth=0.35))
    axa.add_patch(Rectangle((bx0, yy - 0.95), bw * a_, 1.9, facecolor=R.ROLE[NM], edgecolor="none"))
    T(axa, bx0 + bw + 0.8, yy, fmt(a_), ha="left", fs=FS_CELL)
    axa.plot([KXC], [yy], ls="none", marker="s", markersize=3.4, markerfacecolor=KEY_C if kk == 1.0 else "white",
             markeredgecolor=KEY_C, markeredgewidth=0.5)


def top_class_right(o):
    """Derived outcome of one ECG: the class with the highest confidence is a class of the key. An answer
    that could not be parsed counts as wrong, as the benchmark's scorer counts it."""
    if o["tool_use"] or not o["answered"]:
        return None
    if o["answer"] is None:
        return 0.0
    return float(o["key"][int(np.argmax(o["answer"]))] == 1)


vals = outcomes(CID, "g", derive=top_class_right)
share_g = {m: sum(1 for x in v.values() if x == 1.0) / len(v) for m, v in vals.items()}
unparsed_g = {m: sum(1 for o in unit_table(CID)[m].values() if o["answered"] and o["answer"] is None)
              for m in unit_table(CID)}
ASSIGN["g"] = {"benchmark": CID, "model": NM, "unit": UNIT, "classes": classes, "answer": ans_h, "key": key_h,
               "per_unit_outcome": "the class given the highest confidence is one of the classes of the key "
                                   "(derived for the figure; the benchmark's score is a pooled macro AUROC)",
               "share_top_class_right": share_g, "unparsed_answers": unparsed_g,
               "macro_auroc_scores_csv": {m: stored_score(CID, m) for m in vals}}
strip_tiles("g_units", CX, Y5 + 21.4, CID, vals, NM, "Top class right", "g", value_fn=lambda m: share_g[m])

# ===================================================================================================
# h: an annual series to a six-year forecast, and the scaled error of every series
# ===================================================================================================
CID = "monash-m1-yearly"
NM = named_model(CID)
_, lines, body = record_lines(CID)
first = int(next(l.split(":", 1)[1] for l in body if l.startswith("First observation year")))
hist = np.array(after(lines, "Observed annual values").split(","), float)
yrs = first + np.arange(len(hist))
row_i = unit_table(CID)[NM][UNIT]
fc, obs = np.array(row_i["answer"], float), np.array(row_i["key"], float)
fy = yrs[-1] + 1 + np.arange(len(obs))
fc_all = {m: np.array(unit_table(CID)[m][UNIT]["answer"], float) for m in unit_table(CID)
          if unit_table(CID)[m][UNIT]["answer"] is not None}
card_i = json.loads((CONV / CID / "card.json").read_text())
units_i = json.loads((CONV / CID / "grading.json").read_text())["units"]
# the trivial forecast of the card: the mean of each series' history, held for the six years
rec_rows = {r["id"]: r for r in csv.DictReader(open(need(CONV / CID / "records.csv")))}
triv = {}
for u, gdn in units_i.items():
    hh_ = np.array(rec_rows[gdn["source_id"]]["history"].replace("[", "").replace("]", "").split(","), float)
    triv[u] = rb.row_metric(card_i["metric"], json.loads(gdn["target"]), [float(hh_.mean())] * 6, gdn.get("scale"))
full = []
for r in rec_rows.values():
    hh_ = np.array(r["history"].replace("[", "").replace("]", "").split(","), float)
    ff_ = np.array(r["future"].replace("[", "").replace("]", "").split(","), float)
    full.append(np.mean(np.abs(ff_ - hh_.mean())) / np.mean(np.abs(np.diff(hh_))))
check_close(np.mean(full), TESTS.loc[CID, "floor"], "trivial forecast of the annual series over the test split", 1e-6)
ASSIGN["h"] = {"benchmark": CID, "model": NM, "unit": UNIT, "history_years": [int(yrs[0]), int(yrs[-1])],
               "forecast": fc.tolist(), "observed": obs.tolist(), "trivial_forecast": float(hist.mean()),
               "forecasts_of_the_seven_models_on_this_unit": {m: v.tolist() for m, v in fc_all.items()},
               "unit_mase": row_i["score"], "unit_mase_trivial": triv[UNIT],
               "trivial_rule": card_i["bars"]["floor"]["kind"],
               "trivial_mase_sampled_units_mean": float(np.mean(list(triv.values()))),
               "trivial_mase_test_split_mean": float(np.mean(full))}
src_i = rel(CONV / CID)
for yv, v in zip(yrs, hist):
    PROV.add("h", CID, "record", f"history {yv}", v, f"{src_i}/prompts.jsonl")
for m, f_ in fc_all.items():
    for yv, a in zip(fy, f_):
        PROV.add("h", CID, m, f"forecast {yv}", a, f"{src_i}/runs/{m}/predictions.jsonl")
for yv, o in zip(fy, obs):
    PROV.add("h", CID, "key", f"observed {yv}", o, f"{src_i}/grading.json")
PROV.add("h", CID, "trivial forecast", "mean of the history, held for six years", round(float(hist.mean()), 3),
         f"{src_i}/card.json (rule); {src_i}/records.csv")
for u, v in triv.items():
    PROV.add("h", CID, "trivial forecast", f"unit outcome {u} (MASE)", round(v, 6), f"{src_i}/records.csv; grading.json")
PROV.add("h", CID, "trivial forecast", "mean MASE over the sampled units", round(float(np.mean(list(triv.values()))), 6),
         "computed in fig3.py")
IX = XR
axf = AX("h", IX + 7.4, Y5 + 1.2, 21.2, 11.6)
k = 1000.0
cm = R.ROLE[NM]
axf.plot(yrs, hist / k, color=REC, lw=1.0, marker="o", ms=2.3, mfc=REC_FILL, mec=REC, mew=0.5, zorder=3, clip_on=False)
axf.plot([yrs[-1], fy[0]], [hist[-1] / k, obs[0] / k], color=KEY_C, lw=0.6, ls=(0, (1.5, 1.5)), zorder=2)
for m, f_ in fc_all.items():                       # the forecasts of the other six models on this series
    if m != NM:
        axf.plot(fy, f_ / k, color=R.ROLE[m], lw=0.5, zorder=3, clip_on=False)
axf.plot(fy, obs / k, color=KEY_C, lw=1.0, marker="o", ms=2.3, mfc="white", mec=KEY_C, mew=0.7, zorder=5, clip_on=False)
axf.plot(fy, fc / k, color=cm, lw=1.0, marker=R.MODEL_MARKER[NM], ms=2.5, mfc=cm, mec=INK, mew=0.3, zorder=6, clip_on=False)
axf.plot(fy, np.full(len(fy), hist.mean() / k), color=BASE_C, lw=0.9, ls=(0, (3, 1.5)), zorder=2)
# each line named at its right end
xe = fy[-1] + 0.9
lab_y = spread([obs[-1] / k, fc[-1] / k, hist.mean() / k], 12.0)
for txt, yy in zip(("Key", R.MODEL_SHORT[NM], "Trivial"), lab_y):
    T(axf, xe, yy, txt, ha="left", va="center")
T(axf, yrs[0] - 0.2, hist[4] / k + 13, "Record", ha="left", va="bottom")
frame(axf, xticks=[int(yrs[0]), int(yrs[-1]), int(fy[-1])], yticks=[50, 100, 150],
      xlim=(yrs[0] - 0.6, fy[-1] + 0.6), ylim=(42, 156))
axf.set_ylabel("Value (\u00d710\u00b3)")
axf.yaxis.set_label_coords(-0.265, 0.25)
vals = outcomes(CID, "h")
strip_points("h_units", IX, Y5 + 15.2, CID, vals, NM, f"MASE per series ($n$ = {len(vals[NM])})", (0.026, 34),
             [0.03, 0.3, 3, 30], "h", log=True, ticklabels=["0.03", "0.3", "3", "30"],
             extra=[("trivial", triv, float(np.mean(list(triv.values()))))], rp=2.0, hdr=2.6)


# ===================================================================================================
# Extended Data: reactants to a product (every model right on 37 to 40 of 40 reactions)
# ===================================================================================================
def ed_reaction():
    """The reaction benchmark's first unit and its unit block, as an Extended Data panel."""
    global PROV
    main_prov, main_canvas = PROV, dict(CANVAS)
    PROV = Prov()
    W, H = 42.6, 42.4
    f = plt.figure(figsize=(W * MM, H * MM))
    CANVAS.update({"fig": f, "W": W, "H": H, "axd": {}})
    cid, nm = "w8-uspto-mit", RXM
    src_e = rel(CONV / cid)
    ASSIGN["ed_reaction"] = {"benchmark": cid, "model": nm, "unit": UNIT, "inputs": rx_inputs,
                             "answer": row_e["answer"], "key": row_e["key"], "unit_score": row_e["score"],
                             "same_canonical_smiles": MOLS["rxn_answer"]["canonical"] == MOLS["rxn_key"]["canonical"]}
    for k_, smi in enumerate(rx_inputs):
        PROV.add("ed", cid, "record", f"input compound {k_ + 1} (SMILES)", smi, f"{src_e}/prompts.jsonl")
    PROV.add("ed", cid, nm, "answer (SMILES)", row_e["answer"], f"{src_e}/runs/{nm}/predictions.jsonl")
    PROV.add("ed", cid, "key", "recorded product (SMILES)", row_e["key"], f"{src_e}/grading.json")
    EW = 42.6
    axe = AX("ed_a", 0.0, 0.0, EW, 24.0, mm=True)
    se, cy = 1.40, 5.4               # inputs on the first line, products on the second

    def mol_w(m):
        xs = [a["x"] for a in m["atoms"]]
        return (max(xs) - min(xs)) * se

    def overhang(m):
        xs = [a["x"] for a in m["atoms"]]
        lo, hi = min(xs), max(xs)
        left = max([1.3 for a in m["atoms"] if a["el"] != "C" and a["x"] - lo < 0.3 and a["nbr"]] or [0.0])
        right = max([1.9 if len(a["el"]) > 1 or a["h"] else 1.3 for a in m["atoms"]
                     if a["el"] != "C" and hi - a["x"] < 0.3 and a["nbr"]] or [0.0])
        return left, right

    xc = 0.3
    parts = [MOLS[f"rxn_in_{k_}"] for k_ in range(len(rx_inputs))]
    for k_, m in enumerate(parts):
        if len(m["atoms"]) == 1:                       # a free molecule drawn as its formula
            a0 = m["atoms"][0]
            nch = len(a0["el"]) + (a0["h"] > 0) + (a0["h"] > 1)
            wd, lo_, hi_ = 0.0, 1.0 * nch, 1.0 * nch
        else:
            wd = mol_w(m)
            lo_, hi_ = overhang(m)
        xc += lo_
        draw_mol(axe, m, xc + wd / 2, cy, se, REC, lw=0.8)
        xc += wd + hi_
        if k_ < len(parts) - 1:
            T(axe, xc + 1.2, cy, "+", ha="center", va="center_baseline")
            xc += 2.4
    if xc > EW:
        raise AssertionError(f"the inputs do not fit their line ({xc:.1f} of {EW} mm)")
    cy = 16.6
    xc = 0.3
    arrow(axe, (xc, cy), (xc + 4.0, cy))
    xc += 5.8
    for m, colr, which in ((MOLS["rxn_answer"], R.ROLE[nm], "answer"), (MOLS["rxn_key"], KEY_C, "key")):
        wd = mol_w(m)
        lo_, hi_ = overhang(m)
        xc += lo_
        draw_mol(axe, m, xc + wd / 2, cy, se, colr, lw=0.8)
        if which == "answer":
            glyph(axe, xc + 0.6, 22.4, nm)
            T(axe, xc + 2.2, 22.4, R.MODEL_SHORT[nm])
        else:
            T(axe, xc + wd / 2, 22.4, "Key", ha="center")
        xc += wd + hi_ + 1.6
    if xc - 1.6 > EW:
        raise AssertionError(f"the reaction does not fit its panel ({xc - 1.6:.1f} of {EW} mm)")
    v_ = outcomes(cid, "ed")
    strip_tiles("ed_units", W - SW - 0.1, H - (HDR + RP * 7 + 0.3), cid, v_, nm, "Accuracy", "ed")
    f_axd = CANVAS["axd"]
    PROV.write(R.PROVENANCE / "ed_fig3_reaction_values.csv")
    if not os.environ.get("DRAFT"):
        save_figure(f, str(R.OUT / "ed_fig3_reaction.pdf"), axes_dict=f_axd)
        f.savefig(R.OUT / "ed_fig3_reaction.png", dpi=300, facecolor="white")
    else:
        f.savefig(R.OUT / "ed_fig3_reaction_draft.png", dpi=220, facecolor="white")
    plt.close(f)
    PROV = main_prov
    CANVAS.clear()
    CANVAS.update(main_canvas)


# ===================================================================================================
# panel letters, checks of the printed aggregates, files
# ===================================================================================================
LETTER(0.0, 0.0, "a")
LETTER(52.2, 0.0, "b")
LETTER(0.0, Y2 - 0.4, "c")
LETTER(0.0, Y3 - 0.4, "d")
LETTER(XR - 3.4, EY - 0.6, "e")
LETTER(0.0, Y4 - 0.4, "f")
LETTER(0.0, Y5 - 0.4, "g")
LETTER(XR - 3.4, Y5 - 0.4, "h")

DRAWN = ["w8-archiveii-full", "w6-nmrarena", "w8-nine-species-yeast", image_tests[0],
         "w6-scgpt-hpancreas", "w6-ptb-xl", "monash-m1-yearly"]
if DRAWN != [t for t in TESTS.index if t in DRAWN]:
    raise AssertionError("the panels do not follow the order of rawsci_common.tests()")
for cid_ in DRAWN + ["w8-uspto-mit"]:
    PROV.add("all", cid_, named_model(cid_), "model drawn (best stored score of the seven)",
             round(float(BEST.loc[cid_, "score"]), 6), "MS/data/scores.csv via rawsci_common.best_of()")
    PROV.add("all", cid_, "", "licence stated in the card",
             json.loads((CONV / cid_ / "card.json").read_text())["source"]["licence"], rel(CONV / cid_ / "card.json"))

R.PROVENANCE.mkdir(parents=True, exist_ok=True)
R.OUT.mkdir(parents=True, exist_ok=True)
ed_reaction()
PROV.write(R.PROVENANCE / "fig3_values.csv")
(R.PROVENANCE / "fig3_assignments.json").write_text(json.dumps(ASSIGN, indent=1, default=float))
if os.environ.get("DRAFT"):
    fig.savefig(R.OUT / "fig3_draft.png", dpi=220, facecolor="white")
    rep = figure_preflight(fig, AXD, verbose=False)
    print(rep["text"])
    sys.exit(0)
save_figure(fig, str(R.OUT / "fig3.pdf"), axes_dict=AXD)
fig.savefig(R.OUT / "fig3.png", dpi=300, facecolor="white")
import pymupdf  # noqa: E402
_page = pymupdf.open(str(R.OUT / "fig3.pdf"))[0].rect
_w, _h = _page.width / 72 * 25.4, _page.height / 72 * 25.4
if _w > 183.05 or _h > 170.0:
    raise AssertionError(f"the saved page is {_w:.2f} by {_h:.2f} mm; the limit is 183 by 170 mm")
print(f"page {_w:.2f} by {_h:.2f} mm")
print("wrote", R.OUT / "fig3.pdf", R.OUT / "fig3.png", "and", len(PROV.rows), "provenance rows")
