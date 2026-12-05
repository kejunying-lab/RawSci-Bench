"""RawSci-Bench Figure 4: the scores come from the record.

Eleven panels on a hand-set millimetre grid (183 mm wide, 170 mm tall). Three models carry every
control of this figure (Claude Opus 5.5, GPT-6.2 Sol, Gemini 4 Neon); a filled mark is a score with
the record as the benchmark gives it, an open mark a score with the record removed or altered.

Sources (read only; nothing is simulated, interpolated or typed in)
  a  native vector inset, no numbers.
  b  data/pairs_strict.csv (comparison == record, 150 paired rows), data/scores.csv (record and
     record removed), data/tests.csv through rawsci_common.tests() and skill().
  c  per-unit answers and keys of the record and record-removed prompts, recomputed with the
     tool's own parser and scorers (EXP/tool/rawbench.py; loader of data_inventory.md section 3.3)
     for the 29 benchmarks whose unit outcome is right or wrong.
  d  EXP/probes/care-id and care-name (answers and keys per unit) and the record view of
     care-enzyme-class; means checked against data/memory_checks.csv.
  e  data/channel_controls.csv (controls on benchmarks of the suite only); records of unit u001 of
     w8-uspto-mit, w6-scgpt-hpancreas and w5-protein-proteinshake and of their control folders;
     2D coordinates from RDKit in the scorer environment, saved to provenance/fig4_mol_layout.json.
  f  EXP/probes/m1_units.csv and the first series of monash-m1-yearly and probes/m1-rescaled;
     means checked against data/memory_checks.csv.
  g  the cutoffs the developers state as written in manuscript/manuscript.md (Methods); the 40
     windows of EXP/conversions/w4-neon-prospective/records.csv; first release dates in
     EXP/conversions/w7-protein-post-contacts/source_evidence.json.
  h  unit u001 of w4-neon-prospective: history and observations from records.csv and the stored
     forecasts of the three models.
  i  data/prospective.csv (skill on the original windows and after training) and the CRPS of every
     window, recomputed with the scorers of w3-neon-aquatics and w4-neon-prospective.
  j  unit u001 of w7-protein-post-contacts: key from grading.json, stored answers of the models.
  k  data/post_contacts.csv and EXP/post_contacts.json (precision of the top L/5 and of all
     submitted pairs, real and shuffled sequences, sequence-blind rule); split by earlier homologue
     recomputed per chain with the code of data_inventory.md section 7.

Every plotted number is written to figures/provenance/fig4_values.csv.
Secondary analyses kept out of the main figure are drawn by extended_data() into
figures/out/ed_fig4_secondary.pdf and .png.

Run: MPLBACKEND=Agg /opt/homebrew/bin/python3 -I figures/code/fig4.py
     DRAFT=1 skips the gate and writes out/fig4_draft.png; FIG4_REFRESH=1 recomputes the cached
     unit outcomes of panel c (provenance/fig4_unit_outcomes.csv); with DRAFT=1, ED=1 also drafts the
     Extended Data file; FIG4_NO_TINT=<png path> renders the figure without tints for the density measure.
"""
from __future__ import annotations

import csv
import datetime as dt
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rawsci_common as R  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

from nature_figure_utils import (  # noqa: E402
    retro_style, save_figure, figure_preflight, allow_dead_margin, mark_pictorial,
    GRAY, SAGE, RUST, BLUE, INK, TYPE, LABEL_PROPS,
)

csv.field_size_limit(10 ** 9)
retro_style()
FS = TYPE["tick"]                      # 7 pt for every label; panel letters keep the house size
plt.rcParams.update({"axes.labelsize": FS, "axes.labelpad": 2.2, "xtick.major.pad": 2.0,
                     "ytick.major.pad": 2.0, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
                     "hatch.linewidth": 0.5})
MM = 1 / 25.4
MINUS = "−"
EXP = R.EXP
M3 = list(R.WITH_REMOVED)              # the three models that took every control of this figure
HUE = {m: R.ROLE[m] for m in M3}
MARK = {m: R.MODEL_MARKER[m] for m in M3}
MS_SCALE = {"o": 1.0, "s": 0.9, "D": 0.8}
DRAFT = bool(os.environ.get("DRAFT"))
NO_TINT = os.environ.get("FIG4_NO_TINT")    # a path: render without tints and pale tiles, to measure ink density only
RECORD, RECORD_DARK = R.ROLE["record"], R.ROLE["record-dark"]
RECORD_PALE = "white" if NO_TINT else R.ROLE["record-pale"]
WRONG = "white" if NO_TINT else GRAY["100"]
WRONG_MARK = "white" if NO_TINT else GRAY["200"]     # a wrong answer drawn as a mark (panel j)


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
    return [json.loads(line) for line in need(path).read_text().splitlines() if line.strip()]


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


# ---------------------------------------------------------------------------------------------------
# per-unit answers, keys and scores (loader of data_inventory.md section 3.3; reads stored files and
# writes only to a temporary folder outside the experiment folder)
# ---------------------------------------------------------------------------------------------------
os.environ["RAWBENCH_WORK"] = str(EXP.parent)
_spec = importlib.util.spec_from_file_location("rb", need(Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py"))
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


def run_scorer(folder: Path, card: dict, entries: list) -> dict:
    """The benchmark's own scorer on a list of {item_id, answer, key, meta}; returns per-unit scores."""
    if not entries:
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "input.json", Path(tmp) / "output.json"
        src.write_bytes(rb.json_bytes({"units": entries}))
        env = {**os.environ, "PYTHONPATH": str(EXP / "tool"), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([*card["metric"]["scorer"]["argv"], str(src), str(dst)], cwd=folder, env=env,
                       check=True, capture_output=True)
        return json.loads(dst.read_text())["per_unit"]


def per_unit(cid, model, view="record", root=None):
    """({unit: row}, info). row['score'] is the unit's contribution to the benchmark metric, or None when
    the metric is pooled or the unit is left out of the score."""
    d = Path(root or EXP / "conversions") / cid
    card = read_json(d / "card.json")
    units = read_json(d / "grading.json")["units"]
    run = read_json(d / "runs" / model / "run.json")
    target, metric = card["target"], card["metric"]
    keys = rb.stored_keys(card, units)
    rows = {r["item_id"]: r for r in rb.read_predictions(d / "runs" / model, include_excluded=True)
            if r["view"] == view}
    native = "scorer" in metric
    mid = metric["id"]
    info = {"state": run["state"], "answered": sum(not r.get("rejected") for r in rows.values()), "units": len(units), "target": target["type"],
            "kind": ("native " + metric["scorer"]["aggregation"]) if native else "builtin " + mid,
            "grouped_by": metric.get("group_by"), "direction": metric["direction"]}
    out = {}
    for u in units:
        r = rows.get(u)
        if r and r.get("excluded"):
            continue
        flagged = bool(r and r["tool_use"])
        ans = rb.parse_prediction(r, target, metric, units[u].get("candidates", ())) if r and not flagged else None
        out[u] = {"source_id": units[u]["source_id"], "answered": bool(r and not r.get("rejected")), "stored": r is not None, "tool_use": flagged,
                  "answer": ans, "key": keys[u], "score": None}
    if not rows:
        return out, info
    if native:
        if metric["scorer"]["aggregation"] == "mean":
            entries = [{"item_id": u, "answer": rb.scorer_value(o["answer"]), "key": rb.scorer_value(o["key"]),
                        "meta": units[u]["meta"]} for u, o in out.items() if o["answer"] is not None]
            per = run_scorer(d, card, entries)
            for u, o in out.items():
                if not o["tool_use"]:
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
    return out, info


def record_body(cid, unit="u001", root=None):
    """The record-view prompt of one unit as lines, and the lines between Context and Question."""
    row = next(r for r in read_jsonl(Path(root or EXP / "conversions") / cid / "prompts.jsonl")
               if r["view"] == "record" and r["item_id"] == unit)
    lines = row["prompt"].split("\n")
    q = next(i for i, line in enumerate(lines) if line.startswith("Question:"))
    return lines, lines[3:q]


# ---------------------------------------------------------------------------------------------------
# data 1: record removal (panels b and c)
# ---------------------------------------------------------------------------------------------------
R.self_check()
TESTS = R.tests()
check_equal(len(TESTS), 54, "number of benchmarks")
SCORES = R.table("scores.csv")
PAIRS = R.table("pairs_strict.csv")
PAIRS = PAIRS[PAIRS["comparison"] == "record"].copy()
F_PAIRS, F_SCORES = rel(R.DATA / "pairs_strict.csv"), rel(R.DATA / "scores.csv")


def removal_table() -> pd.DataFrame:
    rec = SCORES[SCORES["condition"] == "record"].set_index(["test", "model"])
    rem = SCORES[SCORES["condition"] == "record removed"].set_index(["test", "model"])
    rows = []
    for _, t in TESTS.iterrows():
        for m in M3:
            pr = PAIRS[(PAIRS["test"] == t["test"]) & (PAIRS["pair"] == m)]
            if len(pr) == 0:
                continue
            check_equal(len(pr), 1, f"one paired row for {t['test']} {m}")
            pr = pr.iloc[0]
            a, b = rec.loc[(t["test"], m)], rem.loc[(t["test"], m)]
            has_ci = pd.notna(pr["lo"]) and pd.notna(pr["hi"])
            if has_ci:
                group = "lower" if pr["lo"] > 0 else "higher" if pr["hi"] < 0 else "zero"
                check_equal(pr["verdict"], {"lower": "better", "higher": "worse", "zero": "no difference"}[group],
                            f"verdict of {t['test']} {m}")
            else:
                group = "no interval"
            rows.append(dict(test=t["test"], name=t["name"], domain=t["domain"], model=m,
                             skill_record=R.skill(t, a["score"]), skill_removed=R.skill(t, b["score"]),
                             score_record=a["score"], score_removed=b["score"], diff=pr["diff_better_positive"],
                             lo=pr["lo"], hi=pr["hi"], group=group, point_up=bool(pr["diff_better_positive"] < 0)))
    d = pd.DataFrame(rows)
    # the dumbbell (two scores) and the paired difference must point the same way
    for _, r in d.iterrows():
        if abs(r["skill_record"] - r["skill_removed"]) > 1e-9:
            check_equal(bool(r["skill_removed"] > r["skill_record"]), r["point_up"],
                        f"direction of {r['test']} {r['model']}")
    return d


REMOVAL = removal_table()
N_PAIRS = len(REMOVAL)
COUNT = {g: int((REMOVAL["group"] == g).sum()) for g in ("lower", "zero", "higher", "no interval")}
N_UP = int(REMOVAL["point_up"].sum())
# the counts fixed by the audit (numbers-audit/output/audit.md, section 6)
check_equal(N_PAIRS, 148, "paired rows")
check_equal(COUNT, {"lower": 94, "zero": 47, "higher": 0, "no interval": 7}, "record removal groups")
check_equal(N_UP, 6, "point estimates that favour removal")
check_equal(int((REMOVAL["point_up"] & (REMOVAL["group"] == "zero")).sum()), 6, "point gains all inside 'zero'")
PER_MODEL = {m: {g: int(((REMOVAL["model"] == m) & (REMOVAL["group"] == g)).sum())
                 for g in ("lower", "zero", "no interval")} for m in M3}
check_equal(PER_MODEL, {"claude-opus-5-5": {"lower": 34, "zero": 15, "no interval": 3},
                        "gpt-6.2-sol": {"lower": 29, "zero": 19, "no interval": 3},
                        "gemini-4-neon": {"lower": 31, "zero": 13, "no interval": 1}}, "record removal by model")
_have = set(zip(REMOVAL["test"], REMOVAL["model"]))
NO_PAIR = [(t, m) for t in TESTS["test"] for m in M3 if (t, m) not in _have]      # no paired score with and without the record
check_equal(len(NO_PAIR), 3 * len(TESTS) - N_PAIRS, "model and benchmark slots without a paired score")
check_equal({m: sum(1 for _, x in NO_PAIR if x == m) for m in M3}, {"claude-opus-5-5": 2, "gpt-6.2-sol": 3, "gemini-4-neon": 9},
            "slots without a paired score by model")
check_equal({t for t, m in NO_PAIR if m == "gemini-4-neon"}, set(TESTS.loc[TESTS["channel"] == "image", "test"]),
            "Gemini 4 Neon has no pair on the image benchmarks")


UNIT_CACHE = R.PROVENANCE / "fig4_unit_outcomes.csv"
# Pooled scorers whose score is a top-1 accuracy over units (data_inventory.md section 3.3): the unit outcome
# comes from the benchmark's own scorer.
SINGLE_UNIT = ("w8-uspto-50k", "w8-uspto-mit")


def pooled_unit_scores(cid, rows):
    """(score, {unit: 0 or 1}) under a pooled top-1 scorer, from one call of the benchmark's scorer.

    The scorer scores every resample of unit ids it is handed (its bootstrap interface); a resample that
    repeats one unit returns the outcome of that unit. The scorer makes a temporary folder in its working
    directory, so it runs in a temporary copy of scorer.py and source/*.py with the interpreter of the
    conversion, and nothing is written to the experiment folder."""
    folder = EXP / "conversions" / cid
    card = read_json(folder / "card.json")
    units = read_json(folder / "grading.json")["units"]
    scorer = card["metric"]["scorer"]
    items = [u for u, o in rows.items() if not o["tool_use"]]
    entries = [{"item_id": u, "answer": rb.scorer_value(rows[u]["answer"]), "key": rb.scorer_value(rows[u]["key"]),
                "meta": units[u]["meta"]} for u in items]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "scorer"
        (work / "source").mkdir(parents=True)
        shutil.copy2(need(folder / "scorer.py"), work / "scorer.py")
        for p in (folder / "source").glob("*.py"):
            shutil.copy2(p, work / "source" / p.name)
        src, dst = Path(tmp) / "input.json", Path(tmp) / "output.json"
        src.write_bytes(rb.json_bytes({"units": entries, "resamples": [[u] * len(items) for u in items]}))
        env = {**os.environ, "PYTHONPATH": str(EXP / "tool"), "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            subprocess.run([str(need(folder / scorer["argv"][0])), *scorer["argv"][1:], str(src), str(dst)], cwd=work,
                           env=env, check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"scorer of {cid} failed: {exc.stderr.decode()[-400:]}")
        out = json.loads(dst.read_text())
    return out["score"], dict(zip(items, out["resample_scores"]))


def unit_outcomes() -> pd.DataFrame:
    """Right or wrong with and without the record, one row per benchmark and model.

    A benchmark enters when every scored unit has an outcome of right or wrong in both views: the tool
    returns a unit score of 0 or 1, or the answer is a label under a pooled scorer and is compared with
    the key. For metrics that are means over units the unit mean must equal the stored score.
    """
    if (UNIT_CACHE.exists() and not os.environ.get("FIG4_REFRESH")
            and not any((EXP / "conversions").glob("*/runs/*/rejected.jsonl"))):
        cached = pd.read_csv(UNIT_CACHE)
        if set(SINGLE_UNIT) <= set(cached["test"]):
            return cached
    rec_scores = SCORES[SCORES["condition"] == "record"].set_index(["test", "model"])["score"]
    rem_scores = SCORES[SCORES["condition"] == "record removed"].set_index(["test", "model"])["score"]
    rows = []
    for _, t in TESTS.iterrows():
        cid = t["test"]
        for m in M3:
            if not ((REMOVAL["test"] == cid) & (REMOVAL["model"] == m)).any():
                continue
            rec, info = per_unit(cid, m, "record")
            rem, info2 = per_unit(cid, m, "metadata")
            source = "exp1"
            if info2["answered"] == 0:
                if not (EXP / "removed" / "conversions" / cid / "card.json").is_file():
                    continue  # every unit refused in this view (rejected.jsonl) and no removed copy exists
                rem, info2 = per_unit(cid, m, "metadata", root=EXP / "removed" / "conversions")
                source = "removed copy"
            if info2["answered"] == 0:
                continue
            if cid in SINGLE_UNIT:
                for rows_, stored in ((rec, rec_scores), (rem, rem_scores)):
                    score, unit_scores = pooled_unit_scores(cid, rows_)
                    check_close(score, stored.loc[(cid, m)], f"score of {cid} {m} from the scorer", tol=1e-6)
                    check_close(statistics.fmean(unit_scores.values()), stored.loc[(cid, m)], f"unit mean of {cid} {m}", tol=1e-6)
                    for u, v in unit_scores.items():
                        rows_[u]["score"] = v

            def outcome(o):
                if o["score"] is not None:
                    return o["score"]
                if info["target"] == "label" and info["kind"] == "native pooled" and o["stored"] and not o["tool_use"]:
                    return float(o["answer"] is not None and o["answer"] == o["key"])
                return None

            a = {u: outcome(o) for u, o in rec.items()}
            b = {u: outcome(o) for u, o in rem.items()}
            va = [v for v in a.values() if v is not None]
            vb = [v for v in b.values() if v is not None]
            if not va or not vb or not all(v in (0.0, 1.0) for v in va + vb):
                continue
            if info["kind"] in ("builtin accuracy", "native mean") and not info["grouped_by"]:
                check_close(statistics.fmean(va), rec_scores.loc[(cid, m)], f"unit mean of {cid} {m}", tol=1e-6)
            common = [u for u in a if a[u] is not None and b[u] is not None]
            c = {(i, j): sum(1 for u in common if int(a[u]) == i and int(b[u]) == j) for i in (0, 1) for j in (0, 1)}
            rows.append(dict(test=cid, model=m, kind=info["kind"], target=info["target"], units=len(common),
                             right_right=c[(1, 1)], right_wrong=c[(1, 0)], wrong_right=c[(0, 1)],
                             wrong_wrong=c[(0, 0)], removed_from=source))
    d = pd.DataFrame(rows)
    UNIT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(UNIT_CACHE, index=False)
    return d


UNITS = unit_outcomes()
FLOW = {}
for m in M3:
    u = UNITS[UNITS["model"] == m]
    FLOW[m] = dict(n=int(u["units"].sum()), benchmarks=int(len(u)),
                   **{k: int(u[k].sum()) for k in ("right_right", "right_wrong", "wrong_right", "wrong_wrong")})
    check_equal(FLOW[m]["n"], sum(FLOW[m][k] for k in ("right_right", "right_wrong", "wrong_right", "wrong_wrong")),
                f"unit flows of {m}")
# 29 benchmarks have a right-or-wrong outcome per unit; Gemini 4 Neon has a pair on 23 of them
check_equal({m: FLOW[m]["benchmarks"] for m in M3}, {"claude-opus-5-5": 29, "gpt-6.2-sol": 29, "gemini-4-neon": 23},
            "benchmarks in the unit flows")

# ---------------------------------------------------------------------------------------------------
# data 2: channel controls on benchmarks of the suite (panel d)
# ---------------------------------------------------------------------------------------------------
CC = R.table("channel_controls.csv")
F_CC = rel(R.DATA / "channel_controls.csv")
SUITE = set(TESTS["test"])
OUTSIDE_CONTROLS = sorted(set(CC.loc[~CC["test"].isin(SUITE), "test"]))
check_equal(OUTSIDE_CONTROLS, ["w3-longevity-dnam", "w3-micro-bench"], "controls outside the suite")
CONTROLS = [("uspto_mit_canonical_vs_rand", "SMILES\nrewritten", "w8-uspto-mit-rand"),
            ("hpancreas_full_vs_nomarker", "Marker genes\nmasked", "w6-scgpt-hpancreas-nomarker"),
            ("proteinshake_coords_vs_seq", "Coordinates\nremoved", "w5-protein-proteinshake-seq")]
check_equal(sorted(c[0] for c in CONTROLS), sorted(set(CC.loc[CC["test"].isin(SUITE), "control"])),
            "controls on benchmarks of the suite")
_rec = SCORES[SCORES["condition"] == "record"].set_index(["test", "model"])["score"]
for _, r in CC[CC["test"].isin(SUITE)].iterrows():
    check_close(r["full_score"], _rec.loc[(r["test"], r["model"])], f"full score of {r['control']} {r['model']}")
    folder = next(c[2] for c in CONTROLS if c[0] == r["control"])
    stored = read_json(EXP / "controls" / "conversions" / folder / "scores.json")["models"][r["model"]]
    check_close(r["control_score"], stored["views"]["record"]["value"], f"control score of {r['control']} {r['model']}")
    check_close(r["full_score"] - r["control_score"], r["full_minus_control_better_pos"],
                f"difference of {r['control']} {r['model']}")

MOL_JSON = R.PROVENANCE / "fig4_mol_layout.json"
RDKIT_PY = EXP / "conversions" / "w8-uspto-mit" / ".venv" / "bin" / "python"
MOL_CODE = r'''
import json, sys
from datetime import date
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
canon, rand, out = sys.argv[1], sys.argv[2], sys.argv[3]
def comps(s):
    return [(Chem.MolToSmiles(Chem.MolFromSmiles(x)), x) for x in s.split(".")]
a, b = comps(canon), comps(rand)
items = []
for can, smi in a:
    mol = Chem.MolFromSmiles(smi)
    AllChem.Compute2DCoords(mol)
    Chem.Kekulize(mol, clearAromaticFlags=False)
    conf = mol.GetConformer()
    atoms = [{"el": at.GetSymbol(), "x": round(conf.GetAtomPosition(at.GetIdx()).x, 3),
              "y": round(conf.GetAtomPosition(at.GetIdx()).y, 3), "h": at.GetTotalNumHs()} for at in mol.GetAtoms()]
    bonds = [{"a": bd.GetBeginAtomIdx(), "b": bd.GetEndAtomIdx(), "order": int(bd.GetBondTypeAsDouble()),
              "ring": bd.IsInRing()} for bd in mol.GetBonds()]
    rings = [list(r) for r in mol.GetRingInfo().AtomRings()]
    items.append({"smiles": smi, "canonical": can, "atoms": atoms, "bonds": bonds, "rings": rings})
json.dump({"test": "w8-uspto-mit", "item_id": "u001", "record": canon, "rewritten": rand,
           "same_molecules": sorted(x[0] for x in a) == sorted(x[0] for x in b), "rdkit": rdBase.rdkitVersion,
           "made": date.today().isoformat(),
           "method": "RDKit Compute2DCoords on each dot-separated component of the record, kekulized bond orders",
           "components": items}, open(out, "w"), indent=1)
'''


def smiles_of(cid, root=None):
    lines, _ = record_body(cid, "u001", root)
    return lines[lines.index("Input compound SMILES") + 1].strip()


SMILES_RECORD = smiles_of("w8-uspto-mit")
SMILES_REWRITTEN = smiles_of("w8-uspto-mit-rand", EXP / "controls" / "conversions")


def molecule_layout() -> dict:
    stale = True
    if MOL_JSON.exists():
        d = json.loads(MOL_JSON.read_text())
        stale = d.get("record") != SMILES_RECORD or d.get("rewritten") != SMILES_REWRITTEN
    if stale:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            subprocess.run([str(need(RDKIT_PY)), "-c", MOL_CODE, SMILES_RECORD, SMILES_REWRITTEN, str(MOL_JSON)],
                           check=True, capture_output=True, env=env)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"RDKit layout failed: {exc.stderr.decode()[-400:]}")
    d = json.loads(MOL_JSON.read_text())
    if not d["same_molecules"]:
        raise AssertionError("the rewritten SMILES do not describe the molecules of the record")
    return d


MOL = molecule_layout()
CONTROL_ROOT = EXP / "controls" / "conversions"


def gene_list(cid, root=None):
    _, body = record_body(cid, "u001", root)
    rows = [line.split("\t") for line in body[body.index("Gene expression") + 1:] if "\t" in line]
    return [(name, float(value)) for name, value in rows]


_full, _masked = gene_list("w6-scgpt-hpancreas"), gene_list("w6-scgpt-hpancreas-nomarker", CONTROL_ROOT)
_kept = {name for name, _ in _masked}
GENES = [(name, value, name in _kept) for name, value in _full]          # the listed genes of the first cell, by value
check_equal([g for g in _full if g[0] in _kept], _masked, "the masked record is the record without the masked genes")
MASKED_GENES = [name for name, _, kept in GENES if not kept]
if not MASKED_GENES or not set(MASKED_GENES) <= {"GCG", "INS", "PPY", "SST"}:
    raise AssertionError(f"unexpected genes removed from the first pancreas cell: {MASKED_GENES}")

_, _body = record_body("w5-protein-proteinshake")
_rows = [line.split() for line in _body[_body.index("C-alpha coordinates") + 2:] if len(line.split()) == 5]
CHAIN_SEQ = "".join(r[1] for r in _rows)                                 # residues of the first chain, as the control keeps them
_, _seq_body = record_body("w5-protein-proteinshake-seq", "u001", CONTROL_ROOT)
check_equal(_seq_body[_seq_body.index("Amino acid identities") + 1].strip(), CHAIN_SEQ,
            "the control record is the residue string of the record")
_xyz = np.array([r[2:5] for r in _rows], dtype=float)
_centred = _xyz - _xyz.mean(axis=0)
_, _, _axes = np.linalg.svd(_centred, full_matrices=False)
CHAIN_XY = _centred @ _axes[:2].T                                        # C-alpha trace on its two principal axes
CHAIN_PDB = read_json(EXP / "conversions" / "w5-protein-proteinshake" / "grading.json")["units"]["u001"]["source_id"]

# ---------------------------------------------------------------------------------------------------
# data 3: recall checks on benchmarks of the suite (panels e and f)
# ---------------------------------------------------------------------------------------------------
MEM = R.table("memory_checks.csv").set_index(["probe", "model"])
F_MEM = rel(R.DATA / "memory_checks.csv")
PROBES = EXP / "probes"


def probe_units(name, model) -> dict:
    """Right or wrong per unit for one probe, with the tool's parser (as EXP/memprobe.py scores it)."""
    card = read_json(PROBES / name / "card.json")
    rows = {r["item_id"]: r for r in read_jsonl(PROBES / name / "prompts.jsonl")}
    target, metric = card["target"], card["metric"]
    keys = {u: rb.decode_target(r["key"], target, metric, stored=True) for u, r in rows.items()}
    got = {r["item_id"]: r for r in read_jsonl(PROBES / name / f"{model}.jsonl")
           if r.get("prediction") is not None and not r.get("error")}
    check_equal(len(got), len(rows), f"answers of {name} {model}")
    out = {}
    for u in sorted(rows):
        a = None if got[u]["tool_use"] else rb.parse_answer(got[u]["prediction"], target, metric)
        out[u] = float(a is not None and a == keys[u])
    return out


RECALL = {}
for m in M3:
    seq = {u: o["score"] for u, o in per_unit("care-enzyme-class", m, "record")[0].items()}
    ident, named = probe_units("care-id", m), probe_units("care-name", m)
    check_close(statistics.fmean(seq.values()), MEM.loc[("care-id", m), "record_score"], f"enzyme class from sequence, {m}")
    check_close(statistics.fmean(ident.values()), MEM.loc[("care-id", m), "score"], f"enzyme class from identifier, {m}")
    check_close(statistics.fmean(named.values()), MEM.loc[("care-name", m), "score"], f"identifier from sequence, {m}")
    RECALL[m] = {"sequence": seq, "identifier": ident, "named": named}
RECALL_UNITS = sorted(RECALL[M3[0]]["sequence"])
check_equal(len(RECALL_UNITS), 40, "enzyme class units")

M1 = pd.read_csv(need(PROBES / "m1_units.csv"))


def annual_values(lines):
    return np.array(lines[lines.index("Observed annual values") + 1].split(","), dtype=float)


_lines, _ = record_body("monash-m1-yearly")
SERIES = annual_values(_lines)                                            # the first series as the benchmark gives it
SERIES_YEAR0 = int(next(line.split(":")[1] for line in _lines if line.startswith("First observation year")))
_probe = next(r for r in read_jsonl(PROBES / "m1-rescaled" / "prompts.jsonl") if r["item_id"] == "u001")
SERIES_RESCALED = annual_values(_probe["prompt"].split("\n"))            # and as the rescaled prompt gives it
SERIES_FACTOR = float(_probe["factor"])
if not np.allclose(SERIES_RESCALED, np.round(SERIES * SERIES_FACTOR), atol=1.0):
    raise AssertionError("the rescaled first series is not the first series times its factor")
check_equal(set(M1.loc[M1["unit"] == "u001", "factor"]), {SERIES_FACTOR}, "factor of the first series")
for m in M3:
    u = M1[M1["model"] == m]
    check_equal(len(u), 40, f"annual series for {m}")
    check_close(u["mase_original"].mean(), MEM.loc[("m1-rescaled", m), "record_score"], f"MASE original {m}")
    check_close(u["mase_rescaled"].mean(), MEM.loc[("m1-rescaled", m), "score"], f"MASE rescaled {m}")
    check_close((u["mase_rescaled"] - u["mase_original"]).mean(), MEM.loc[("m1-rescaled", m), "probe_minus_record"],
                f"MASE difference {m}")

# ---------------------------------------------------------------------------------------------------
# data 4: records measured after training (panels g to k)
# ---------------------------------------------------------------------------------------------------
MONTHS = {n: i for i, n in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}


def stated_cutoffs() -> dict:
    """Cutoffs as the Methods of the manuscript state them: (first day, last day) of the stated period."""
    text = need(R.MS / "manuscript" / "manuscript.md").read_text()
    m = re.search(r"training-data cutoff of ([A-Z][a-z]+ \d{4}) for Claude Opus 5\.5 and knowledge cutoffs of "
                  r"(\d{1,2} [A-Z][a-z]+ \d{4}) for GPT-6\.2 Sol and ([A-Z][a-z]+ \d{4}) for Gemini 4 Neon", text)
    if not m:
        raise SystemExit("Cannot proceed - the stated cutoffs were not found in manuscript/manuscript.md")

    def span(s):
        parts = s.split()
        if len(parts) == 3:
            day = dt.date(int(parts[2]), MONTHS[parts[1]], int(parts[0]))
            return day, day
        year, month = int(parts[1]), MONTHS[parts[0]]
        last = (dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1))
        return dt.date(year, month, 1), last

    return {"claude-opus-5-5": span(m.group(1)), "gpt-6.2-sol": span(m.group(2)), "gemini-4-neon": span(m.group(3))}


CUTOFF = stated_cutoffs()
F_MS = "manuscript/manuscript.md (Methods)"

NEON = EXP / "conversions" / "w4-neon-prospective"
NEON_CARD = read_json(NEON / "card.json")
NEON_UNITS = read_json(NEON / "grading.json")["units"]
NEON_REC = {r["id"]: r for r in csv.DictReader(need(NEON / "records.csv").open())}
WINDOWS = sorted((dt.date.fromisoformat(NEON_REC[NEON_UNITS[u]["source_id"]]["origin"]), NEON_UNITS[u]["source_id"])
                 for u in NEON_UNITS)
check_equal(len(WINDOWS), 40, "water temperature windows")
LATEST_CUTOFF = max(v[1] for v in CUTOFF.values())
if not all(w[0] > LATEST_CUTOFF for w in WINDOWS):
    raise AssertionError("a water temperature window starts before the latest stated cutoff")

PROSP = R.table("prospective.csv").set_index("model")
F_PROSP = rel(R.DATA / "prospective.csv")
PROSP_JSON = read_json(EXP / "prospective.json")
NEON_KEYS = rb.stored_keys(NEON_CARD, NEON_UNITS)
PERSIST = run_scorer(NEON, NEON_CARD, [{"item_id": u, "answer": json.loads(NEON_REC[NEON_UNITS[u]["source_id"]]["persistence"]),
                                         "key": rb.scorer_value(NEON_KEYS[u]), "meta": NEON_UNITS[u]["meta"]}
                                        for u in NEON_UNITS])
check_close(statistics.fmean(PERSIST.values()), PROSP.loc["baseline (persistence)", "crps"], "persistence CRPS")
NEON_RUN = {}
for m in M3:
    NEON_RUN[m], _ = per_unit("w4-neon-prospective", m, "record")
    mean = statistics.fmean(o["score"] for o in NEON_RUN[m].values())
    check_close(mean, PROSP.loc[m, "crps"], f"CRPS of {m}")
    check_close(1 - mean / statistics.fmean(PERSIST.values()), PROSP.loc[m, "skill_after"], f"skill after training, {m}")
    check_close(PROSP.loc[m, "skill_after"], PROSP_JSON["models"][m]["clustered"]["after"][0], f"stored skill after, {m}")
    check_close(PROSP.loc[m, "skill_before"], PROSP_JSON["models"][m]["clustered"]["before"][0], f"stored skill before, {m}")


ORIG = EXP / "conversions" / "w3-neon-aquatics"
_orig_units = read_json(ORIG / "grading.json")["units"]
_orig_rec = {r["id"]: r for r in csv.DictReader(need(ORIG / "records.csv").open())}
ORIG_STARTS = sorted(dt.date.fromisoformat(_orig_rec[_orig_units[u]["source_id"]]["origin"]) for u in _orig_units)
check_equal(len(ORIG_STARTS), 40, "windows of the original water temperature test")
for m in M3:
    check_equal(PROSP_JSON["models"][m]["clustered"]["sites_before"], len({_orig_units[u]["source_id"].rsplit("-", 3)[0]
                                                                         for u in _orig_units}),
                f"sites of the original test, {m}")


def first_window():
    sid = NEON_UNITS["u001"]["source_id"]
    r = NEON_REC[sid]
    hist = np.array([line.split(",") for line in r["history"].split("\n")[1:] if line.strip()], dtype=float)
    lines, body = record_body("w4-neon-prospective")
    shown = np.array([line.split(",") for line in body[body.index("Daily measurements") + 2:] if "," in line], dtype=float)
    if shown.shape != hist.shape or not np.allclose(shown, hist):
        raise AssertionError("history of the first window differs between the prompt and records.csv")
    obs = np.array([e[0] for e in json.loads(r["future"])], dtype=float)
    pers = float(json.loads(r["persistence"])[0][0])
    fc = {m: [sorted(float(x) for x in e) for e in NEON_RUN[m]["u001"]["answer"]] for m in M3}
    return sid, dt.date.fromisoformat(r["origin"]), hist, obs, pers, fc


WIN_ID, WIN_ORIGIN, WIN_HIST, WIN_OBS, WIN_PERS, WIN_FC = first_window()


def window_series(rec):
    """Measured record (day, deg C) and the 30 observed target days of one window."""
    hist = np.array([line.split(",") for line in rec["history"].split("\n")[1:] if line.strip()], dtype=float)
    obs = np.array([np.nan if e[0] is None else e[0] for e in json.loads(rec["future"])], dtype=float)
    return hist, obs


WINDOW_SERIES = {sid: window_series(NEON_REC[sid]) for _, sid in WINDOWS}
if not np.allclose(WINDOW_SERIES[WIN_ID][0], WIN_HIST) or not np.allclose(WINDOW_SERIES[WIN_ID][1], WIN_OBS):
    raise AssertionError("the first window differs between the two readers")
ORIG_CARD = read_json(ORIG / "card.json")
_orig_keys = rb.stored_keys(ORIG_CARD, _orig_units)
ORIG_PERSIST = run_scorer(ORIG, ORIG_CARD, [{"item_id": u, "answer": json.loads(_orig_rec[_orig_units[u]["source_id"]]["persistence"]),
                                             "key": rb.scorer_value(_orig_keys[u]), "meta": _orig_units[u]["meta"]}
                                            for u in _orig_units])
WINDOW_ERRORS = {}                       # CRPS of the model and of persistence for every window of both sets
for m in M3:
    _run, _ = per_unit("w3-neon-aquatics", m, "record")
    WINDOW_ERRORS[("before", m)] = [dict(window=_orig_units[u]["source_id"], model=_run[u]["score"], persistence=ORIG_PERSIST[u])
                                    for u in _orig_units]
    WINDOW_ERRORS[("after", m)] = [dict(window=NEON_UNITS[u]["source_id"], model=NEON_RUN[m][u]["score"], persistence=PERSIST[u])
                                   for u in NEON_UNITS]
    for tag in ("before", "after"):
        e = WINDOW_ERRORS[(tag, m)]
        check_equal(len(e), 40, f"windows of {tag} {m}")
        check_close(1 - statistics.fmean(x["model"] for x in e) / statistics.fmean(x["persistence"] for x in e),
                    PROSP.loc[m, f"skill_{tag}"], f"skill {tag} of {m} from the windows")
N_ORIG_LATE = {m: sum(d > CUTOFF[m][1] for d in ORIG_STARTS) for m in M3}   # original windows that start after a stated cutoff

CONT = EXP / "conversions" / "w7-protein-post-contacts"
EVID = {r["entry"]: r for r in read_json(CONT / "source_evidence.json")}
CONT_UNITS = read_json(CONT / "grading.json")["units"]
CONT_REC = {r["id"]: r for r in csv.DictReader(need(CONT / "records.csv").open())}
RELEASES = sorted(dt.date.fromisoformat(EVID[CONT_UNITS[u]["source_id"]]["first_released"]) for u in CONT_UNITS)
check_equal(len(RELEASES), 40, "protein chains")
if not all(d > LATEST_CUTOFF for d in RELEASES):
    raise AssertionError("a protein chain was released before the latest stated cutoff")
PC = R.table("post_contacts.csv").set_index("model")
F_PC = rel(R.DATA / "post_contacts.csv")
PCJ = read_json(EXP / "post_contacts.json")
F_PCJ = rel(EXP / "post_contacts.json")
_hom = read_json(CONT / "source" / "release-only" / "homolog-summary.json")
HOMOLOG = {r["entry"] for r in _hom["units"] if (r.get("segment") or {}).get("above_threshold", 0) > 0
           or (r.get("full") or {}).get("above_threshold", 0) > 0}
check_equal(len(HOMOLOG), PCJ["homolog_counts"]["matched_gt80"], "chains with an earlier homologue")
check_equal(40 - len(HOMOLOG), PCJ["homolog_counts"]["novel_le80"], "chains without an earlier homologue")
CONTACT = {}
for m in M3:
    real, _ = per_unit("w7-protein-post-contacts", m)
    shuf, _ = per_unit("w7-protein-post-contacts-shuffled", m, root=EXP / "controls" / "conversions")
    rows = []
    for u, o in real.items():
        ans = o["answer"] or frozenset()
        rows.append(dict(unit=u, pdb=o["source_id"], new=o["source_id"] not in HOMOLOG, tp=len(o["key"] & ans),
                         pred=len(ans), true=len(o["key"])))
    d = pd.DataFrame(rows)
    check_equal(int(d["tp"].sum()), int(PC.loc[m, "tp_total"]), f"correct pairs of {m}")
    check_equal(int(d["pred"].sum()), int(PC.loc[m, "pred_total"]), f"predicted pairs of {m}")
    check_close(d["tp"].sum() / d["pred"].sum(), PC.loc[m, "real_precision"], f"precision of {m}", tol=1e-9)
    stp = sum(len(o["key"] & (o["answer"] or frozenset())) for o in shuf.values())
    spr = sum(len(o["answer"] or ()) for o in shuf.values())
    check_close(stp / spr, PC.loc[m, "shuffled_precision"], f"shuffled precision of {m}", tol=1e-9)
    check_close(PC.loc[m, "prec_L5"], PCJ["models"][m]["real"]["precision_at_L_over_5"][0], f"top L/5 precision of {m}", tol=1e-9)
    CONTACT[m] = dict(units=d, real=real, shuffled=(stp, spr),
                      new=(int(d[d["new"]]["tp"].sum()), int(d[d["new"]]["pred"].sum())),
                      hom=(int(d[~d["new"]]["tp"].sum()), int(d[~d["new"]]["pred"].sum())))
BLIND = PCJ["sequence_blind_24_48"]
check_close(BLIND["pooled_precision"], PC.loc["sequence_blind_24_48", "real_precision"], "sequence-blind precision", tol=1e-9)
check_close(BLIND["precision_at_L_over_5"][0], PC.loc["sequence_blind_24_48", "prec_L5"], "sequence-blind top L/5", tol=1e-9)
_split = {"new": [0, 0], "hom": [0, 0]}                 # the sequence-blind rule on chains without and with an earlier homologue
for _u, _o in CONTACT[M3[0]]["real"].items():
    _len = len(CONT_REC[_o["source_id"]]["sequence"])
    _pred = frozenset((i, j) for i in range(1, _len + 1) for j in range(i + 24, min(_len, i + 48) + 1))
    _k = "hom" if _o["source_id"] in HOMOLOG else "new"
    _split[_k][0] += len(_o["key"] & _pred)
    _split[_k][1] += len(_pred)
check_equal(_split["new"][0] + _split["hom"][0], BLIND["tp_total"], "correct pairs of the sequence-blind rule")
check_equal(_split["new"][1] + _split["hom"][1], BLIND["pred_total"], "pairs of the sequence-blind rule")
BLIND_SPLIT = {k: tuple(v) for k, v in _split.items()}
CHAIN_ID = CONT_UNITS["u001"]["source_id"]
CHAIN_LEN = len(CONT_REC[CHAIN_ID]["sequence"])
CHAIN_KEY = CONTACT[M3[0]]["real"]["u001"]["key"]
check_equal(len(CHAIN_KEY), EVID[CHAIN_ID]["contacts"], "true contacts of the first chain")

# ---------------------------------------------------------------------------------------------------
# canvas: millimetres from the top-left corner
# ---------------------------------------------------------------------------------------------------
W_MM, H_MM = 181.9, 169.0      # the saved page adds 0.5 mm on each side: 183 mm by at most 170 mm
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
AXD = {}


def AX(key, x, y, w, h):
    ax = fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
    ax.patch.set_alpha(0.0)                                    # panels overlap their own record drawings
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


def fmt_tick(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s.replace("-", MINUS)


def frame(ax, xticks=None, yticks=None, xlim=None, ylim=None, xlabels=None, ylabels=None, xspine=None, yspine=None):
    """Floating spines (the house frame, set by hand). A spine ends on its outer ticks, or on the range
    given in `xspine` or `yspine` where the data pass the outer tick."""
    if xticks is not None:
        ax.set_xticks(list(xticks))
        ax.set_xticklabels(xlabels if xlabels is not None else [fmt_tick(v) for v in xticks])
        ax.spines["bottom"].set_bounds(*(xspine or (min(xticks), max(xticks))))
    if yticks is not None:
        ax.set_yticks(list(yticks))
        ax.set_yticklabels(ylabels if ylabels is not None else [fmt_tick(v) for v in yticks])
        ax.spines["left"].set_bounds(*(yspine or (min(yticks), max(yticks))))
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.minorticks_off()


def glyph(ax, x, y, model, filled=True, ms=3.4, z=5, lw=None, transform=None, alpha=1.0):
    """The mark of one model: its developer's hue and shape, filled with the record, open without."""
    mk = MARK[model]
    kw = dict(transform=transform) if transform is not None else {}
    return ax.plot([x], [y], ls="none", marker=mk, markersize=ms * MS_SCALE[mk],
                   markerfacecolor=HUE[model] if filled else "white",
                   markeredgecolor=INK if filled else HUE[model],
                   markeredgewidth=(0.3 if filled else 0.75) if lw is None else lw,
                   zorder=z, clip_on=False, alpha=alpha, **kw)[0]


def guide(ax, x=None, y=None, lo=None, hi=None, z=0.6):
    kw = dict(color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=z, solid_capstyle="butt")
    if x is not None:
        ax.plot([x, x], [lo, hi], **kw)
    else:
        ax.plot([lo, hi], [y, y], **kw)


LAB = dict(fontsize=FS, color=INK)
_FP = FontProperties(family=plt.rcParams["font.sans-serif"][0], size=FS)
_FPB = FontProperties(family=plt.rcParams["font.sans-serif"][0], size=FS, weight="bold")
REMOVED_PART = GRAY["300"]             # the part of a record that a control removes


def text_mm(s, prop=_FP):
    """Width of a 7 pt label in millimetres."""
    return TextPath((0, 0), s, prop=prop).get_extents().width / 72 * 25.4


def state_dot(axis, x, y, filled, ms=3.2):
    """The neutral key mark: filled, the record as the benchmark gives it; open, removed or altered."""
    axis.plot([x], [y], ls="none", marker="o", markersize=ms, markerfacecolor=GRAY["400"] if filled else "white",
              markeredgecolor=INK if filled else GRAY["400"], markeredgewidth=0.3 if filled else 0.75, zorder=4,
              clip_on=False)


# tiers (mm from the top)
T1, T2, T3, T4 = 0.0, 9.2, 78.6, 124.6

# ---------------------------------------------------------------------------------------------------
# a: the six prompts and the panels that test each (native vector inset, no numbers)
# ---------------------------------------------------------------------------------------------------
A_X, A_W, A_H = 4.4, 177.3, 8.9
ax = MMAX("a", A_X, T1 + 0.15, A_W, A_H)
G_W, G_Y, LINE = 6.6, 1.25, 2.72          # width and top of a prompt, pitch of 7 pt lines (mm)
TOKENS = [[1.5, 0.7, 2.0], [0.8, 2.4, 0.7], [1.9, 1.1]]
REWRITTEN = [list(reversed(row)) for row in reversed(TOKENS)]


def token_rows(x, y, w, rows, colour, lw=0.9):
    """Short strokes standing for the values of a record; `rows` are stroke lengths in mm."""
    for i, row in enumerate(rows):
        xx = x
        for seg in row:
            if xx + seg > x + w + 1e-6:
                break
            ax.plot([xx, xx + seg], [y + i * 0.95] * 2, color=colour, lw=lw, solid_capstyle="butt", zorder=4)
            xx += seg + 0.45


def prompt(x, y, kind):
    """One prompt without a frame: a line of context, the record block and the question."""
    ax.plot([x, x + G_W * 0.72], [y + 0.3] * 2, color=GRAY["300"], lw=0.6, solid_capstyle="butt", zorder=3)
    bx, by, bw, bh = x, y + 0.95, G_W, 3.75
    dashed = dict(facecolor="white", edgecolor=GRAY["300"], lw=0.55, linestyle=(0, (2.2, 1.6)), zorder=3)
    gold = dict(facecolor=RECORD_PALE, edgecolor=RECORD, lw=0.6, zorder=3)
    if kind in ("removed", "identifier"):
        ax.add_patch(Rectangle((bx, by), bw, bh, **dashed))
    if kind == "identifier":                                   # a name in place of the record: ink, not gold
        ax.add_patch(FancyBboxPatch((bx + 0.9, by + 0.8), 4.4, 2.15, boxstyle="round,pad=0,rounding_size=0.95",
                                    facecolor="white", edgecolor=INK, lw=0.55, zorder=4))
        ax.plot([bx + 1.9, bx + 4.3], [by + 1.87] * 2, color=INK, lw=0.9, solid_capstyle="butt", zorder=5)
    elif kind == "part":                                       # a part of the record is taken out
        keep = 0.56 * bw
        ax.add_patch(Rectangle((bx + keep, by), bw - keep, bh, **dashed))
        ax.add_patch(Rectangle((bx, by), keep, bh, **gold))
        token_rows(bx + 0.6, by + 0.92, keep - 1.0, TOKENS, RECORD_DARK)
    elif kind != "removed":
        ax.add_patch(Rectangle((bx, by), bw, bh, **gold))
        token_rows(bx + 0.6, by + 0.92, bw - 1.2, REWRITTEN if kind == "rewritten" else TOKENS, RECORD_DARK)
    ax.plot([x, x + 0.9], [y + 5.6] * 2, color=INK, lw=0.9, solid_capstyle="butt", zorder=3)          # the question
    ax.plot([x + 1.3, x + G_W * 0.86], [y + 5.6] * 2, color=GRAY["300"], lw=0.6, solid_capstyle="butt", zorder=3)
    ax.plot([x, x + G_W * 0.5], [y + 6.35] * 2, color=GRAY["300"], lw=0.6, solid_capstyle="butt", zorder=3)


# condition, label, filled mark (the record as the benchmark gives it), panels that test it
CARDS = [("record", "Record", True, ""), ("removed", "Record\nremoved", False, "b, c"),
         ("identifier", "Identifier\nonly", False, "d"), ("rewritten", "Record\nrewritten", False, "e, f"),
         ("part", "Part\nremoved", False, "e"), ("after", "Released after\ntraining cutoff", True, "g–k")]
LAB_DX, UNIT_GAP, Y_LINE1 = 3.3, 3.5, 1.72
cx = 0.0
for kind, label, filled, letters in CARDS:
    prompt(cx, G_Y, kind)
    lx = cx + G_W + LAB_DX
    n_lines = label.count("\n") + 1
    y1 = Y_LINE1 if n_lines > 1 else G_Y + 3.3                 # a one-line label sits beside the middle of the prompt
    state_dot(ax, lx - 1.6, y1, filled, ms=3.2)
    for j, line in enumerate(label.split("\n")):
        ax.text(lx, y1 + j * LINE, line, ha="left", va="center", **LAB)
    width = max(text_mm(line) for line in label.split("\n"))
    y3 = Y_LINE1 + 2 * LINE
    if kind == "after":                                        # what is scored lies after the cutoff on a time line
        ax.add_patch(FancyArrowPatch((lx, y3), (lx + 10.4, y3), arrowstyle="-|>", mutation_scale=4.5, color=INK,
                                     lw=0.55, shrinkA=0, shrinkB=0, zorder=3))
        ax.plot([lx + 3.1, lx + 3.1], [y3 - 1.0, y3 + 1.0], color=INK, lw=0.9, solid_capstyle="butt", zorder=4)
        ax.add_patch(Rectangle((lx + 5.0, y3 - 0.75), 2.6, 1.5, facecolor=INK, edgecolor="none", zorder=4))
        ax.text(lx + 11.8, y3, letters, ha="left", va="center", fontweight="bold", **LAB)
    elif letters:
        ax.text(lx, y3, letters, ha="left", va="center", fontweight="bold", **LAB)
    cx = lx + width + UNIT_GAP
# the three models that took every prompt, each with its hue and mark
MX = A_W - max(text_mm(R.MODEL_LABEL[m]) for m in M3) - 2.6
for i, m in enumerate(M3):
    glyph(ax, MX, Y_LINE1 + i * LINE, m, ms=3.5)
    ax.text(MX + 1.9, Y_LINE1 + i * LINE, R.MODEL_LABEL[m], ha="left", va="center", **LAB)
if cx - UNIT_GAP > MX - 3.0:
    raise AssertionError(f"panel a: the prompts ({cx - UNIT_GAP:.1f} mm) run into the model key ({MX - 3.0:.1f} mm)")

# ---------------------------------------------------------------------------------------------------
# b: every model and benchmark pair with and without the record
# ---------------------------------------------------------------------------------------------------
B_X, B_W = 10.2, 163.6
GAP = 0.62                                                      # extra column widths between domains
dom_index = {d: i for i, d in enumerate(R.DOMAINS)}
XPOS = {t["test"]: i + GAP * dom_index[str(t["domain"])] for i, t in TESTS.iterrows()}
X_LO, X_HI = -0.62, max(XPOS.values()) + 0.62
COL_MM = B_W / (X_HI - X_LO)
OFF = {M3[0]: -0.3, M3[1]: 0.0, M3[2]: 0.3}
Y_LO, Y_HI = -0.5, 1.0                                          # skill below Y_LO is drawn as a triangle on the axis end
PLOT_Y, PLOT_H = T2 + 7.7, 26.4
ax = AX("b", B_X, PLOT_Y, B_W, PLOT_H)
guide(ax, y=0, lo=X_LO, hi=X_HI)
n_below = 0
TRI_Y = 0.03                                                    # half the height of a 2.7 pt triangle, in skill units
for _, r in REMOVAL.iterrows():
    m = r["model"]
    x = XPOS[r["test"]] + OFF[m]
    y1, y0 = r["skill_record"], r["skill_removed"]
    below = y0 < Y_LO
    ax.plot([x, x], [y1, max(y0, Y_LO + TRI_Y)], color=HUE[m], lw=0.8, solid_capstyle="butt", zorder=3)
    if below:                                                   # the tip of the triangle sits on the end of the axis
        n_below += 1
        ax.plot([x], [Y_LO + TRI_Y], ls="none", marker="v", markersize=2.7, markerfacecolor="white",
                markeredgecolor=HUE[m], markeredgewidth=0.7, zorder=4, clip_on=False)
    else:
        glyph(ax, x, y0, m, filled=False, ms=2.9, z=4, lw=0.7)
    glyph(ax, x, y1, m, filled=True, ms=2.9, z=5, lw=0.25)
    PROV.add("b", r["test"], m, "skill with the record", round(y1, 4), None, None, F_SCORES)
    PROV.add("b", r["test"], m, "skill with the record removed" + (f" (below {Y_LO}, drawn as a triangle)" if below else ""),
             round(y0, 4), None, None, F_SCORES)
    PROV.add("b", r["test"], m, f"paired difference, record minus removed, benchmark metric ({r['group']})",
             r["diff"], r["lo"], r["hi"], F_PAIRS)
frame(ax, yticks=[-0.5, 0, 0.5, 1.0], xlim=(X_LO, X_HI), ylim=(Y_LO - 0.02, Y_HI + 0.03))
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_ylabel("Normalized score")
allow_dead_margin(ax, "both", reason="categorical benchmark axis; skill axis held at the baseline-to-perfect range")
# domain headers: a rule over the columns of a domain and its name, moved apart where two names would touch
heads = []
for d in R.DOMAINS:
    xs = [XPOS[t] for t in TESTS.loc[TESTS["domain"] == d, "test"]]
    x0, x1 = min(xs) - 0.42, max(xs) + 0.42
    ax.plot([x0, x1], [1.04, 1.04], color=INK, lw=0.55, transform=ax.get_xaxis_transform(), clip_on=False,
            solid_capstyle="butt")
    heads.append([(x0 + x1) / 2, text_mm(R.DOMAIN_SHORT[d]) / COL_MM / 2, R.DOMAIN_SHORT[d]])
HEAD_CLEAR = 1.6 / COL_MM
for i in range(1, len(heads)):
    short = heads[i - 1][0] + heads[i - 1][1] + HEAD_CLEAR - (heads[i][0] - heads[i][1])
    if short > 0:                                               # the later name moves right, up to the page edge
        room = (W_MM - 0.6 - B_X) / COL_MM + X_LO - (heads[i][0] + heads[i][1])
        move = min(short, max(room, 0.0))
        heads[i][0] += move
        heads[i - 1][0] -= short - move
for xc, _, name in heads:
    ax.text(xc, 1.058, name, ha="center", va="bottom", transform=ax.get_xaxis_transform(), **LAB)
# verdict tiles under the plot, one row per model, and the benchmark names
TILE_H = 2.4
axt = AX("b_tiles", B_X, PLOT_Y + PLOT_H + 1.0, B_W, 3 * TILE_H)
axt.set_xlim(X_LO, X_HI)
axt.set_ylim(3, 0)
TW, TH = 0.8, 0.72


def tile(axis, x, y, colour, group, up=False, w=TW, h=TH):
    """Filled, lower without the record (interval excludes zero); open, interval includes zero, and half
    filled where the point estimate is higher without the record; hatched, no interval; a dash, no pair."""
    if group == "none":
        axis.plot([x - 0.24 * w, x + 0.24 * w], [y, y], color=GRAY["300"], lw=0.7, solid_capstyle="butt", zorder=3)
        return
    if group == "higher":
        raise AssertionError("a pair is higher without the record with an interval that excludes zero: no tile is defined for it")
    axis.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=colour if group == "lower" else "white",
                             edgecolor=colour, lw=0.6, hatch="//////" if group == "no interval" else None, zorder=3))
    if up:                                                      # the lower right half (the y axis runs downwards)
        axis.add_patch(plt.Polygon([(x - w / 2, y + h / 2), (x + w / 2, y + h / 2), (x + w / 2, y - h / 2)],
                                   closed=True, facecolor=colour, edgecolor="none", zorder=3.5))


for _, r in REMOVAL.iterrows():
    tile(axt, XPOS[r["test"]], M3.index(r["model"]) + 0.5, HUE[r["model"]], r["group"], r["point_up"])
for test, m in NO_PAIR:
    tile(axt, XPOS[test], M3.index(m) + 0.5, None, "none")
    PROV.add("b", test, m, "no paired score with and without the record (dash)", "", None, None, F_PAIRS)
axt.text(X_HI + 0.35, -0.12, "Lower", ha="left", va="bottom", **LAB)
for i, m in enumerate(M3):
    glyph(axt, X_LO - 0.85, i + 0.5, m, ms=3.0)
    with_ci = PER_MODEL[m]["lower"] + PER_MODEL[m]["zero"]
    axt.text(X_HI + 0.35, i + 0.5, f"{PER_MODEL[m]['lower']}/{with_ci}", ha="left", va="center", **LAB)
    PROV.add("b", "all paired benchmarks", m, f"pairs lower without the record, interval excludes zero (of {with_ci} with an interval)",
             PER_MODEL[m]["lower"], None, None, F_PAIRS)
    PROV.add("b", "all paired benchmarks", m, "pairs with an interval that includes zero", PER_MODEL[m]["zero"],
             None, None, F_PAIRS)
    PROV.add("b", "all paired benchmarks", m, "pairs without an interval", PER_MODEL[m]["no interval"], None, None, F_PAIRS)
for sp in axt.spines.values():
    sp.set_visible(False)
axt.set_yticks([])
axt.set_xticks([XPOS[t] for t in TESTS["test"]])
axt.set_xticklabels(list(TESTS["name"]), rotation=60, ha="right", rotation_mode="anchor")
axt.tick_params(axis="x", length=1.6, pad=1.2, width=0.5)
axt.minorticks_off()
# key row: the tiles, with the number of pairs in each group (the groups do not overlap and add up to 162)
axk = MMAX("b_key", B_X, T2 + 0.5, B_W + 6.0, 3.0)
ky, KGAPX = 1.5, 3.2
lead = "Without the record"
axk.text(0.0, ky, lead, ha="left", va="center", **LAB)
kx = text_mm(lead) + 2.8
KEY = [("lower", False, f"Lower ({COUNT['lower']})"), ("zero", False, f"Interval includes zero ({COUNT['zero'] - N_UP})"),
       ("zero", True, f"Point estimate higher ({N_UP})"), ("no interval", False, f"No interval ({COUNT['no interval']})"),
       ("none", False, f"No pair ({len(NO_PAIR)})")]
check_equal(COUNT["lower"] + COUNT["zero"] + COUNT["no interval"] + len(NO_PAIR), 3 * len(TESTS), "tiles and dashes of panel b")
for group, up, name in KEY:
    tile(axk, kx + 1.2, ky, GRAY["400"], group, up, w=2.4, h=1.75)
    axk.text(kx + 3.0, ky, name, ha="left", va="center", **LAB)
    kx += 3.0 + text_mm(name) + KGAPX
if kx - KGAPX > B_W + 6.0:
    raise AssertionError(f"panel b: the key row ({kx - KGAPX:.1f} mm) is wider than the panel ({B_W + 6.0} mm)")
for g in ("lower", "zero", "higher", "no interval"):
    PROV.add("b", "all paired benchmarks", "three models", f"pairs in group '{g}' of {N_PAIRS}", COUNT[g], None, None, F_PAIRS)
PROV.add("b", "all paired benchmarks", "three models", "pairs whose point estimate is higher without the record (all with an interval that includes zero)",
         N_UP, None, None, F_PAIRS)
PROV.add("b", "all benchmarks", "three models", "model and benchmark slots without a paired score", len(NO_PAIR), None, None, F_PAIRS)

# ---------------------------------------------------------------------------------------------------
# c: units that are right or wrong with and without the record
# ---------------------------------------------------------------------------------------------------
ax = AX("c", 10.6, T3 + 4.2, 25.6, 27.4)
NODE_W, PITCH, SPAN = 0.16, 1.0, 0.56
N_MAX = max(FLOW[m]["n"] for m in M3)


def ribbon(axis, x0, x1, a0, a1, b0, b1, colour, alpha, z=2):
    """A band from [a0, a1] at x0 to [b0, b1] at x1."""
    xm = (x0 + x1) / 2
    verts = [(x0, a1), (xm, a1), (xm, b1), (x1, b1), (x1, b0), (xm, b0), (xm, a0), (x0, a0), (x0, a1)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4,
             MPath.CURVE4, MPath.CLOSEPOLY]
    rgb = np.array(matplotlib.colors.to_rgb(colour))
    axis.add_patch(PathPatch(MPath(verts, codes), facecolor=tuple(1 - alpha * (1 - rgb)), edgecolor="white", lw=0.3, zorder=z))


for i, m in enumerate(M3):
    f = FLOW[m]
    n = f["n"]
    rr, rw, wr, ww = (f[k] for k in ("right_right", "right_wrong", "wrong_right", "wrong_wrong"))
    xl = i * PITCH
    xr = xl + SPAN
    c = HUE[m]
    # nodes: right from the bottom, wrong above
    for x, right in ((xl, rr + rw), (xr, rr + wr)):
        ax.add_patch(Rectangle((x - NODE_W / 2, 0), NODE_W, right, facecolor=c, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((x - NODE_W / 2, right), NODE_W, n - right, facecolor=GRAY["200"], edgecolor="none", zorder=4))
    a, b = xl + NODE_W / 2, xr - NODE_W / 2
    ribbon(ax, a, b, 0, rr, 0, rr, c, 0.55)                                   # right, and right without
    ribbon(ax, a, b, rr + rw + wr, n, rr + wr + rw, n, GRAY["200"], 0.42)     # wrong in both
    ribbon(ax, a, b, rr, rr + rw, rr + wr, rr + wr + rw, c, 0.28, z=2.2)      # right, wrong without
    ribbon(ax, a, b, rr + rw, rr + rw + wr, rr, rr + wr, GRAY["300"], 0.75, z=2.4)   # wrong, right without
    xm = (a + b) / 2
    for lo_, hi_, k in ((0, rr, "right_right"), ((rr + rr + wr) / 2, (rr + rw + rr + wr + rw) / 2, "right_wrong"),
                        ((rr + rw + wr + rr + wr + rw) / 2, n, "wrong_wrong")):
        ax.text(xm, (lo_ + hi_) / 2, f"{f[k]:,}", ha="center", va="center", fontsize=6, color=INK, zorder=6)
    ax.text(b - 0.02, rr + wr / 2, f"{wr:,}", ha="right", va="center", fontsize=6, color=INK, zorder=6)
    glyph(ax, xl, -0.07, m, filled=True, ms=3.2, transform=ax.get_xaxis_transform())
    glyph(ax, xr, -0.07, m, filled=False, ms=3.2, transform=ax.get_xaxis_transform())
    ax.text((xl + xr) / 2, -0.125, f"{n:,}", ha="center", va="top", transform=ax.get_xaxis_transform(), **LAB)
    for k, q in (("right_right", "units right with and without the record"),
                 ("right_wrong", "units right with the record and wrong without"),
                 ("wrong_right", "units wrong with the record and right without"),
                 ("wrong_wrong", "units wrong with and without the record")):
        PROV.add("c", f"{f['benchmarks']} benchmarks with a right-or-wrong unit outcome", m, q + f" (of {n})", f[k],
                 None, None, rel(UNIT_CACHE))
    PROV.add("c", f"{f['benchmarks']} benchmarks with a right-or-wrong unit outcome", m, "units right with the record (%)",
             round(100 * (rr + rw) / n, 2), None, None, rel(UNIT_CACHE))
    PROV.add("c", f"{f['benchmarks']} benchmarks with a right-or-wrong unit outcome", m, "units right without the record (%)",
             round(100 * (rr + wr) / n, 2), None, None, rel(UNIT_CACHE))
frame(ax, yticks=[0, 500, 1000], ylabels=["0", "500", "1,000"], xlim=(-0.2, 2 * PITCH + SPAN + 0.14), ylim=(0, N_MAX),
      yspine=(0, N_MAX))
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_ylabel("Units")
allow_dead_margin(ax, "both", reason="unit counts from zero to the pooled sample")

# ---------------------------------------------------------------------------------------------------
# d: enzyme class from the sequence, from the accession alone, and the accession from the sequence
# ---------------------------------------------------------------------------------------------------
D_X = 38.6
ax = MMAX("d", D_X, T3 + 3.7, 39.6, 37.4)
BLOCKS = [("sequence", "Enzyme class from sequence"), ("identifier", "Enzyme class from accession"),
          ("named", "Accession from sequence")]
MAT_X, MAT_W, ROW_MM, BLOCK_MM = 3.5, 30.6, 2.3, 11.7
TW_MM = MAT_W / 40
# one column per enzyme, the same in every row: by the number of models that are right from the sequence,
# then from the accession, then that name the accession, then by unit number
RECALL_ORDER = sorted(RECALL_UNITS, key=lambda u: tuple(-sum(RECALL[m][c][u] for m in M3)
                                                         for c in ("sequence", "identifier", "named")) + (u,))
for bi, (cond, label) in enumerate(BLOCKS):
    y0 = bi * BLOCK_MM
    ax.text(MAT_X, y0 + 1.25, label, ha="left", va="center", **LAB)
    for mi, m in enumerate(M3):
        y = y0 + 2.85 + mi * ROW_MM
        vals = RECALL[m][cond]
        for ui, u in enumerate(RECALL_ORDER):
            ax.add_patch(Rectangle((MAT_X + ui * TW_MM + 0.05, y + 0.1), TW_MM - 0.1, ROW_MM - 0.2,
                                   facecolor=HUE[m] if vals[u] == 1.0 else WRONG, edgecolor="none", zorder=3))
        n_right = int(sum(vals.values()))
        glyph(ax, MAT_X - 1.9, y + ROW_MM / 2, m, ms=2.9)
        ax.text(MAT_X + MAT_W + 0.9, y + ROW_MM / 2, str(n_right), ha="left", va="center", **LAB)
        probe = {"sequence": ("care-id", "record_score"), "identifier": ("care-id", "score"), "named": ("care-name", "score")}[cond]
        check_close(n_right / 40, MEM.loc[(probe[0], m), probe[1]], f"panel d {cond} {m}")
        lo, hi = (MEM.loc[("care-id", m), "lo"], MEM.loc[("care-id", m), "hi"]) if cond == "identifier" else (
            (MEM.loc[("care-name", m), "lo"], MEM.loc[("care-name", m), "hi"]) if cond == "named" else (None, None))
        PROV.add("d", "care-enzyme-class", m, {"sequence": "units right, enzyme class from the sequence",
                                              "identifier": "units right, enzyme class from the accession alone",
                                              "named": "units right, accession named from the sequence"}[cond] + " (of 40)",
                 n_right, None if lo is None else round(lo * 40, 1), None if hi is None else round(hi * 40, 1),
                 F_MEM + "; " + ("EXP/conversions/care-enzyme-class/runs" if cond == "sequence" else f"EXP/probes/{probe[0]}"))
ax.text(MAT_X + MAT_W / 2, 3 * BLOCK_MM - 1.35, "Enzyme sequences ($n$ = 40)", ha="center", va="top", **LAB)
PROV.add("d", "care-enzyme-class", "", "column order of the 40 enzymes (unit numbers, left to right)",
         " ".join(RECALL_ORDER), None, None, "rule in figures/code/fig4.py (RECALL_ORDER)")

# ---------------------------------------------------------------------------------------------------
# e: a rewritten record that keeps its content, and two records with a part removed
# ---------------------------------------------------------------------------------------------------
E_X, E_LEFT, ACC_W, E_GAPX, DIFF_W = 80.4, 22.6, 16.0, 2.4, 19.6
ROWS_Y, ROWS_H = T3 + 17.8, 20.6
E_DY = 15.3                                                   # top of the result rows inside the record axes
axm = MMAX("e_rec", E_X, ROWS_Y - E_DY, E_LEFT + ACC_W + E_GAPX + DIFF_W, E_DY + ROWS_H)


def formula(axis, x, base, parts):
    """A formula set on one baseline: letters at 7 pt, a subscript at 6 pt set 0.6 mm lower. Returns the right edge."""
    runs = []
    for s, sub in parts:                                       # letters of one size are set as one string
        if runs and not sub and not runs[-1][1]:
            runs[-1] = (runs[-1][0] + s, False)
        else:
            runs.append((s, sub))
    for s, sub in runs:
        size = 6 if sub else FS
        x += 0.2 if sub else 0.0
        axis.text(x, base + (0.6 if sub else 0.0), s, ha="left", va="baseline", fontsize=size, color=INK, zorder=5)
        x += text_mm(s, FontProperties(family=plt.rcParams["font.sans-serif"][0], size=size)) + (0.25 if sub else 0.12)
    return x


def draw_component(axis, comp, x_left, y_mid, bond_mm):
    """Skeletal formula of one component; returns the right edge in mm."""
    atoms, bonds = comp["atoms"], comp["bonds"]
    if len(atoms) == 1:
        at = atoms[0]
        halide = at["el"] in ("Cl", "Br", "F", "I")
        parts = ([("H", False)] if at["h"] else []) + ([(str(at["h"]), True)] if at["h"] > 1 and not halide else []) \
            + [(at["el"], False)]
        return formula(axis, x_left, y_mid + 0.9, parts)
    xy = np.array([[a["x"], -a["y"]] for a in atoms])
    xy = (xy - [xy[:, 0].min(), (xy[:, 1].min() + xy[:, 1].max()) / 2]) * (bond_mm / 1.5) + [x_left, y_mid]
    for b in bonds:
        p, q = xy[b["a"]], xy[b["b"]]
        axis.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=0.6, solid_capstyle="round", zorder=3)
        if b["order"] == 2:
            v = q - p
            nrm = np.array([-v[1], v[0]]) / np.hypot(*v)
            side, inset = 1.0, 0.0
            if b["ring"]:                                       # second line on the inside of the smallest ring
                ring = min((r for r in comp["rings"] if b["a"] in r and b["b"] in r), key=len)
                side = float(np.sign(np.dot(xy[ring].mean(axis=0) - (p + q) / 2, nrm))) or 1.0
                inset = 0.14
            off = 0.18 * bond_mm
            p2, q2 = p + nrm * side * off + v * inset, q + nrm * side * off - v * inset
            axis.plot([p2[0], q2[0]], [p2[1], q2[1]], color=INK, lw=0.6, solid_capstyle="round", zorder=3)
    for a, p in zip(atoms, xy):
        if a["el"] != "C":
            axis.text(p[0], p[1], a["el"] + ("H" if a["h"] else ""), ha="center", va="center", fontsize=6, color=INK,
                      zorder=5, clip_on=False, bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none"))
    return float(xy[:, 0].max())


# the four input compounds of the first reaction and the two strings that describe them
comps = sorted(MOL["components"], key=lambda comp: -len(comp["atoms"]))
mx = 9.5
for comp in comps:
    mx = draw_component(axm, comp, mx, 4.5, 1.8) + 5.2
for j, (s, filled) in enumerate(((SMILES_RECORD, True), (SMILES_REWRITTEN, False))):
    yy = 10.75 + j * 2.75
    state_dot(axm, 0.9, yy, filled, ms=3.1)
    axm.text(2.3, yy + 0.05, s, ha="left", va="center", **LAB)
    if 2.3 + text_mm(s) > E_LEFT + ACC_W + E_GAPX + DIFF_W:
        raise AssertionError("panel e: a SMILES string is wider than the panel")

R_PITCH = 1.15
# control, label, top and height of its block (mm from the top of the result rows)
CONTROL_ROWS = [("uspto_mit_canonical_vs_rand", "SMILES rewritten", "w8-uspto-mit-rand", 0.0, 3.5),
            ("hpancreas_full_vs_nomarker", "Marker genes masked", "w6-scgpt-hpancreas-nomarker", 5.0, 6.6),
            ("proteinshake_coords_vs_seq", "Coordinates removed", "w5-protein-proteinshake-seq", 12.3, 8.3)]
rows_y = {(key, m): top + h / 2 + (mi - 1) * R_PITCH for key, _, _, top, h in CONTROL_ROWS for mi, m in enumerate(M3)}
ACC_LIM = (0.69, 1.02)
axa = AX("e_acc", E_X, ROWS_Y, E_LEFT + ACC_W, ROWS_H)
axd_ = AX("e_diff", E_X + E_LEFT + ACC_W + E_GAPX, ROWS_Y, DIFF_W, ROWS_H)
ACC_LO = ACC_LIM[1] - (ACC_LIM[1] - ACC_LIM[0]) * (E_LEFT + ACC_W) / ACC_W
guide(axd_, x=0, lo=-0.3, hi=ROWS_H)
for key, label, folder, top, h in CONTROL_ROWS:
    sub = CC[CC["control"] == key].set_index("model")
    for m in M3:
        r = sub.loc[m]
        y = rows_y[(key, m)]
        tied = abs(r["control_score"] - r["full_score"]) < 1e-9
        axa.plot([r["control_score"], r["full_score"]], [y, y], color=HUE[m], lw=0.7, solid_capstyle="butt", zorder=3)
        glyph(axa, r["control_score"], y + (0.3 * R_PITCH if tied else 0.0), m, filled=False, ms=2.8, z=4, lw=0.7)
        glyph(axa, r["full_score"], y, m, filled=True, ms=2.8, z=5, lw=0.25)
        axd_.plot([r["lo"], r["hi"]], [y, y], color=HUE[m], lw=0.75, solid_capstyle="butt", zorder=3)
        glyph(axd_, r["full_minus_control_better_pos"], y, m, filled=True, ms=2.8, z=5, lw=0.25)
        bench = r["test"]
        PROV.add("e", bench, m, f"{key}: score with the record of the benchmark", r["full_score"], None, None, F_CC)
        PROV.add("e", bench, m, f"{key}: score with the altered record", r["control_score"], None, None, F_CC)
        PROV.add("e", bench, m, f"{key}: paired difference, record minus altered record", r["full_minus_control_better_pos"],
                 r["lo"], r["hi"], F_CC)
    axm.text(0.0, E_DY + (top + h / 2 if key == CONTROL_ROWS[0][0] else top + 1.25), label, ha="left", va="center", **LAB)
for a_, ticks, lim in ((axa, [0.7, 0.8, 0.9, 1.0], (ACC_LO, ACC_LIM[1])), (axd_, [-0.1, 0, 0.1, 0.2], (-0.13, 0.245))):
    frame(a_, xticks=ticks, xlim=lim, ylim=(ROWS_H + 0.2, -0.4))
    a_.set_yticks([])
    a_.spines["left"].set_visible(False)
axa.set_xlabel("Accuracy", x=(0.85 - ACC_LO) / (ACC_LIM[1] - ACC_LO))
axd_.set_xlabel("Record minus altered")
allow_dead_margin(axa, "x", reason="the records of the three controls are drawn in the left part of the axes")
# the first cell of the pancreas benchmark: the listed genes by value, the masked hormone gene in grey
g_top = E_DY + CONTROL_ROWS[1][3]
g_base, g_h = g_top + 6.45, 3.75
g_pitch = (E_LEFT - 2.0) / len(GENES)
g_max = max(v for _, v, _ in GENES)
for i, (name, v, kept) in enumerate(GENES):
    xg = 0.35 + i * g_pitch
    axm.plot([xg, xg], [g_base, g_base - v / g_max * g_h], color=RECORD_DARK if kept else REMOVED_PART,
             lw=0.45 if kept else 0.9, solid_capstyle="butt", zorder=3 if kept else 4)
    PROV.add("e", "w6-scgpt-hpancreas", "", f"unit u001, gene {i + 1} of {len(GENES)} in the record ({name}): normalized expression"
             + ("" if kept else " (removed by the control, drawn in grey)"), v, None, None,
             "EXP/conversions/w6-scgpt-hpancreas/prompts.jsonl")
# the first chain of the structure benchmark: the C-alpha trace that the control removes, and the residues it keeps
c_top = E_DY + CONTROL_ROWS[2][3]
t_h = 5.3
t_scale = t_h / np.ptp(CHAIN_XY[:, 1])
t_xy = (CHAIN_XY - [CHAIN_XY[:, 0].min(), CHAIN_XY[:, 1].min()]) * t_scale + [0.35, c_top + 2.75]
axm.plot(t_xy[:, 0], t_xy[:, 1], color=REMOVED_PART, lw=0.55, solid_joinstyle="round", solid_capstyle="round", zorder=3)
s_x = float(t_xy[:, 0].max()) + 1.3
n_res = len(CHAIN_SEQ)
while n_res > 1 and s_x + text_mm(CHAIN_SEQ[:n_res] + "…") > E_LEFT - 0.8:
    n_res -= 1
axm.text(s_x, c_top + 2.75 + t_h / 2, CHAIN_SEQ[:n_res] + "…", ha="left", va="center", **LAB)
PROV.add("e", "w5-protein-proteinshake", "", f"unit u001 ({CHAIN_PDB}): residues in the record, drawn as the trace of their C-alpha "
         "coordinates projected on its two principal axes", len(CHAIN_SEQ), None, None,
         "EXP/conversions/w5-protein-proteinshake/prompts.jsonl")
PROV.add("e", "w5-protein-proteinshake", "", f"unit u001 ({CHAIN_PDB}): first residues printed of the sequence the control keeps",
         n_res, None, None, "EXP/controls/conversions/w5-protein-proteinshake-seq/prompts.jsonl")

# ---------------------------------------------------------------------------------------------------
# f: each annual series, original against rescaled
# ---------------------------------------------------------------------------------------------------
F_X, F_W = 143.2, 28.4
axr = MMAX("f_rec", F_X + 9.6, T3 + 3.0, F_W, 6.2)
s_max = float(SERIES_RESCALED.max())
s_x0, s_dx = 7.4, 16.8 / (len(SERIES) - 1)
for vals, filled in ((SERIES, True), (SERIES_RESCALED, False)):
    xs_ = s_x0 + s_dx * np.arange(len(vals))
    ys_ = 5.9 - vals / s_max * 5.4
    axr.plot(xs_, ys_, color=RECORD, lw=1.0, marker="o", markersize=1.5, markerfacecolor=RECORD, markeredgecolor="none",
             zorder=3, solid_joinstyle="round")
    state_dot(axr, xs_[-1] + 1.9, ys_[-1], filled, ms=3.1)
axr.text(0.0, 5.9 - SERIES_RESCALED[0] / s_max * 5.4, f"×{SERIES_FACTOR:g}", ha="left", va="center", **LAB)
for i, (v0, v1) in enumerate(zip(SERIES, SERIES_RESCALED)):
    PROV.add("f", "monash-m1-yearly", "", f"unit u001, year {SERIES_YEAR0 + i}: value in the record (value) and in the rescaled record (hi), factor {SERIES_FACTOR:g}",
             float(v0), None, float(v1), "EXP/conversions/monash-m1-yearly/prompts.jsonl; EXP/probes/m1-rescaled/prompts.jsonl")
ax = AX("f", F_X + 9.6, T3 + 10.0, F_W, F_W)
lo_, hi_ = 0.05, 15.0
if M1.loc[M1["model"].isin(M3), ["mase_original", "mase_rescaled"]].to_numpy().min() < lo_ or \
        M1.loc[M1["model"].isin(M3), ["mase_original", "mase_rescaled"]].to_numpy().max() > hi_:
    raise AssertionError("panel f: an error lies outside the axes")
ax.plot([lo_, hi_], [lo_, hi_], color=GRAY["400"], lw=0.55, ls=(0, (2, 2)), zorder=1)
for m in M3:
    u = M1[M1["model"] == m]
    mk = MARK[m]
    ax.scatter(u["mase_original"], u["mase_rescaled"], s=(2.7 * MS_SCALE[mk]) ** 2, marker=mk, c=HUE[m], edgecolors=INK,
               linewidths=0.25, alpha=0.9, zorder=3, clip_on=False)
    for _, r in u.iterrows():
        PROV.add("f", "monash-m1-yearly", m, f"MASE of series {r['unit']}, original (value) and rescaled by {r['factor']} (hi)",
                 r["mase_original"], None, r["mase_rescaled"], rel(PROBES / "m1_units.csv"))
    PROV.add("f", "monash-m1-yearly", m, "mean MASE, rescaled minus original",
             MEM.loc[("m1-rescaled", m), "probe_minus_record"], MEM.loc[("m1-rescaled", m), "diff_lo"],
             MEM.loc[("m1-rescaled", m), "diff_hi"], F_MEM)
ax.set_xscale("log")
ax.set_yscale("log")
frame(ax, xticks=[0.1, 1, 10], yticks=[0.1, 1, 10], xlim=(lo_, hi_), ylim=(lo_, hi_), xlabels=["0.1", "1", "10"],
      ylabels=["0.1", "1", "10"], xspine=(lo_, hi_), yspine=(lo_, hi_))
ax.text(0.06, 11.5, "$n$ = 40", ha="left", va="top", **LAB)
ax.set_xlabel("Original series (MASE)")
ax.set_ylabel("Rescaled series (MASE)")
allow_dead_margin(ax, "both", reason="both axes on one range so that the identity line is the diagonal")

# ---------------------------------------------------------------------------------------------------
# g: the two tests released after training on one calendar, under the stated cutoffs
# ---------------------------------------------------------------------------------------------------
G_AX_X, G_AX_W = 9.2, 30.0
D0, D1 = dt.date(2026, 2, 20), dt.date(2026, 12, 6)
num = mdates.date2num
CUT_X = num(LATEST_CUTOFF) + 1                                # the end of the last day of the latest stated cutoff
axc = AX("g_cut", G_AX_X, T4 + 5.0, G_AX_W, 5.6)
for k, (m, (a, b)) in enumerate(sorted(CUTOFF.items(), key=lambda kv: kv[1])):
    y = 1.0 + k
    xa, xb = num(a), num(b) + 1
    if b > a:                                                  # a stated month: the month, and a tick on its last day
        axc.plot([xa, xb], [y, y], color=HUE[m], lw=1.0, solid_capstyle="butt", zorder=3)
    axc.plot([xb, xb], [y - 0.36, y + 0.36], color=HUE[m], lw=1.0, solid_capstyle="butt", zorder=3)
    glyph(axc, xa - 9, y, m, ms=3.1)
    PROV.add("g", "stated cutoff", m, "first (lo) and last (hi) day of the stated period, as ordinal dates", b.toordinal(),
             a.toordinal(), b.toordinal(), F_MS + f"; {a.isoformat()} to {b.isoformat()}")
axc.text(num(dt.date(2026, 7, 14)), 2.0, "Stated cutoffs", ha="left", va="center", **LAB)
guide(axc, x=CUT_X, lo=3.45, hi=3.75)
axc.set_xlim(num(D0), num(D1))
axc.set_ylim(3.75, 0.35)
axc.set_axis_off()
axc.set_xticks([])
axc.set_yticks([])
mark_pictorial(axc)
# every window of the test: the measured record in gold, the days to be forecast in ink
axw = AX("g", G_AX_X, T4 + 11.4, G_AX_W, 15.0)
w_lo, w_hi = np.inf, -np.inf
for origin, sid in WINDOWS:
    hist, obs = WINDOW_SERIES[sid]
    first = sid == WIN_ID
    kw = dict(lw=1.0 if first else 0.4, zorder=5 if first else 3, solid_joinstyle="round")
    axw.plot(num(origin) + hist[:, 0], hist[:, 1], color=RECORD, **kw)
    axw.plot(num(origin) + np.arange(len(obs)), obs, color=INK, **kw)
    w_lo, w_hi = min(w_lo, np.nanmin(hist[:, 1]), np.nanmin(obs)), max(w_hi, np.nanmax(hist[:, 1]), np.nanmax(obs))
    for d_, v in hist:
        PROV.add("g", "w4-neon-prospective", "", f"{sid} measured on day {int(d_)} (record, deg C)", round(float(v), 3), None, None,
                 rel(NEON / "records.csv"))
    for d_, v in enumerate(obs):
        PROV.add("g", "w4-neon-prospective", "", f"{sid} observed on day {d_} (target, deg C)", round(float(v), 3), None, None,
                 rel(NEON / "records.csv"))
for o in sorted(set(w[0] for w in WINDOWS)):
    PROV.add("g", "w4-neon-prospective", "", f"windows with forecast start {o.isoformat()} (30 target days each)",
             sum(1 for w in WINDOWS if w[0] == o), None, None, rel(NEON / "records.csv"))
w_ticks = [t_ for t_ in range(0, 41, 10) if t_ >= 10 * np.floor(w_lo / 10) and t_ <= 10 * np.ceil(w_hi / 10)]
guide(axw, x=CUT_X, lo=w_ticks[0], hi=w_ticks[-1])
frame(axw, yticks=w_ticks, xlim=(num(D0), num(D1)), ylim=(w_ticks[0], w_ticks[-1]))
axw.set_xticks([])
axw.spines["bottom"].set_visible(False)
axw.set_ylabel("Temperature (°C)")
axw.text(num(dt.date(2026, 2, 26)), (w_ticks[0] + w_ticks[-1]) / 2, f"{len(WINDOWS)}\nwindows", ha="left", va="center",
         linespacing=1.1, **LAB)
allow_dead_margin(axw, "both", reason="one calendar for the cutoffs, the windows and the chains")
# every chain of the contact test at its first release
axp = AX("g_chain", G_AX_X, T4 + 27.0, G_AX_W, 6.0)
for d_ in sorted(set(RELEASES)):
    k = RELEASES.count(d_)
    axp.plot([num(d_)] * k, 0.55 + np.arange(k), ls="none", marker="o", markersize=1.9, markerfacecolor=INK,
             markeredgecolor="none", zorder=3, clip_on=False)
    PROV.add("g", "w7-protein-post-contacts", "", f"chains first released on {d_.isoformat()}", k, None, None,
             rel(CONT / "source_evidence.json"))
guide(axp, x=CUT_X, lo=0.0, hi=4.6)
axp.text(num(dt.date(2026, 2, 26)), 2.3, f"{len(RELEASES)} chains\nreleased", ha="left", va="center", linespacing=1.1, **LAB)
axp.set_xlim(num(D0), num(D1))
axp.set_ylim(0.0, 4.6)
axp.set_xticks([num(dt.date(2026, mth, 1)) for mth in (4, 7, 10)])
axp.set_xticklabels(["Apr", "Jul", "Oct"])
axp.spines["bottom"].set_bounds(num(dt.date(2026, 3, 1)), num(dt.date(2026, 12, 1)))
axp.set_xticks([num(dt.date(2026, mth, 1)) for mth in range(3, 13)], minor=True)
axp.tick_params(axis="x", which="minor", length=1.4, width=0.5)
axp.set_yticks([])
axp.spines["left"].set_visible(False)
axp.set_xlabel("2026")
allow_dead_margin(axp, "both", reason="one calendar for the cutoffs, the windows and the chains")

# ---------------------------------------------------------------------------------------------------
# h: the first window of the test after training
# ---------------------------------------------------------------------------------------------------
H_X = 40.4
ax = AX("h", H_X + 8.4, T4 + 7.2, 24.0, 25.8)
ax.plot(WIN_HIST[:, 0], WIN_HIST[:, 1], color=RECORD, lw=1.0, zorder=4, marker="o", markersize=1.5, markerfacecolor=RECORD,
        markeredgecolor="none")
days = np.arange(30)
h_lo, h_hi = min(WIN_HIST[:, 1].min(), WIN_OBS.min()), max(WIN_HIST[:, 1].max(), WIN_OBS.max())
for m in M3:
    ens = WIN_FC[m]
    lo_e = np.array([e[0] for e in ens])
    hi_e = np.array([e[-1] for e in ens])
    med = np.array([float(np.median(e)) for e in ens])
    for edge in (lo_e, hi_e):                                   # the range as two outlines, so that no fill overlaps
        ax.plot(days, edge, color=HUE[m], lw=0.4, zorder=3, solid_joinstyle="round")
    ax.plot(days, med, color=HUE[m], lw=1.0, zorder=5)
    at = {M3[0]: 7, M3[1]: 17, M3[2]: 26}[m]                    # the developer's mark, so hue is not the only cue
    glyph(ax, at, med[at], m, ms=3.0, z=7)
    h_lo, h_hi = min(h_lo, lo_e.min()), max(h_hi, hi_e.max())
    for d_ in days:
        PROV.add("h", "w4-neon-prospective", m, f"{WIN_ID} forecast for day {d_}: ensemble median, lowest and highest member (deg C)",
                 round(float(med[d_]), 3), round(float(lo_e[d_]), 3), round(float(hi_e[d_]), 3),
                 rel(NEON / "runs" / m / "predictions.jsonl"))
    PROV.add("h", "w4-neon-prospective", m, f"{WIN_ID} CRPS of the forecast (deg C)", round(NEON_RUN[m]["u001"]["score"], 4),
             None, None, rel(NEON / "runs" / m / "predictions.jsonl"))
ax.plot(days, WIN_OBS, color=INK, lw=1.0, zorder=6, marker="o", markersize=1.5, markerfacecolor=INK, markeredgecolor="none")
for d_, v in WIN_HIST:
    PROV.add("h", "w4-neon-prospective", "", f"{WIN_ID} measured on day {int(d_)} (record, deg C)", round(float(v), 3), None, None,
             rel(NEON / "records.csv"))
for d_, v in zip(days, WIN_OBS):
    PROV.add("h", "w4-neon-prospective", "", f"{WIN_ID} observed on day {d_} (key, deg C)", round(float(v), 3), None, None,
             rel(NEON / "records.csv"))
h_ticks = list(range(int(5 * np.floor(h_lo / 5)), int(5 * np.ceil(h_hi / 5)) + 1, 5))
x_first = int(WIN_HIST[0, 0])
frame(ax, xticks=[x_first, -15, 0, 15, 29], yticks=h_ticks, xlim=(x_first - 1.5, 30), ylim=(h_ticks[0], h_hi + 0.5),
      xlabels=[fmt_tick(x_first), MINUS + "15", "0", "15", "29"])
ax.set_xlabel("Day from forecast start")
ax.set_ylabel("Water temperature (°C)")
i_lab = int(np.argmin(np.abs(WIN_HIST[:, 0] + 21)))
ax.text(WIN_HIST[i_lab, 0], WIN_HIST[i_lab - 8:i_lab + 9, 1].min() - 0.9, "Record", ha="center", va="top", **LAB)
ax.text(12.6, h_ticks[0] + 2.2, "Observed", ha="right", va="center", **LAB)

# ---------------------------------------------------------------------------------------------------
# i: skill on the original windows and on the windows after training, and the error of every window
# ---------------------------------------------------------------------------------------------------
I_X, I_W = 74.6, 22.4
SETS = [("before", "w3-neon-aquatics (original windows, 40)", "Original\nwindows"),
        ("after", "w4-neon-prospective (after training, 40 windows)", "After\ntraining")]
I_POS = {("before", k): float(k) for k in range(3)} | {("after", k): 3.7 + k for k in range(3)}
I_XLIM = (-0.8, 6.5)
axs = AX("i", I_X + 9.0, T4 + 5.0, I_W, 11.0)
s_lo = 0.3
for k, m in enumerate(M3):
    r = PROSP.loc[m]
    pts = []
    for tag, name, _ in SETS:
        x_ = I_POS[(tag, k)]
        y_, lo, hi = r[f"skill_{tag}"], r[f"skill_{tag}_lo"], r[f"skill_{tag}_hi"]
        axs.plot([x_, x_], [lo, hi], color=HUE[m], lw=0.75, solid_capstyle="butt", zorder=3)
        pts.append((x_, y_))
        s_lo = min(s_lo, lo)
        PROV.add("i", name, m, "skill against persistence (1 - mean CRPS of the model / mean CRPS of persistence)", y_, lo, hi, F_PROSP)
    axs.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=HUE[m], lw=0.7, zorder=2)
    for x_, y_ in pts:
        glyph(axs, x_, y_, m, ms=3.2, z=5)
    PROV.add("i", "w4-neon-prospective minus w3-neon-aquatics", m, "difference in skill", r["skill_diff"], r["skill_diff_lo"],
             r["skill_diff_hi"], F_PROSP)
frame(axs, yticks=[0.3, 0.4, 0.5, 0.6], xlim=I_XLIM, ylim=(s_lo - 0.012, 0.615), yspine=(s_lo, 0.6))
axs.set_xticks([])
axs.spines["bottom"].set_visible(False)
axs.set_ylabel("Normalized\nscore", linespacing=1.05)
allow_dead_margin(axs, "both", reason="two sets of windows on a categorical axis")
axv = AX("i_units", I_X + 9.0, T4 + 18.0, I_W, 15.0)
V_LIM = (0.1, 4.2)
V_MM_X, V_MM_Y = I_W / (I_XLIM[1] - I_XLIM[0]), 15.0 / np.log10(V_LIM[1] / V_LIM[0])


def swarm(values, radius, half_width):
    """Offsets (mm) that set marks of one strip side by side: each mark, taken in order of its value,
    goes to the free place nearest the centre line. `values` are heights in mm."""
    out = np.zeros(len(values))
    placed = []
    for idx in np.argsort(values, kind="stable"):
        y = values[idx]
        for step in range(0, 200):
            cand = [0.0] if step == 0 else [step * 0.5 * radius, -step * 0.5 * radius]
            free = [x for x in cand if abs(x) <= half_width
                    and all((x - px) ** 2 + (y - py) ** 2 >= (2.05 * radius) ** 2 for px, py in placed)]
            if free:
                out[idx] = free[0]
                break
        else:
            out[idx] = 0.0
        placed.append((out[idx], y))
    return out


guide(axv, y=1.0, lo=I_XLIM[0], hi=I_XLIM[1])
for k, m in enumerate(M3):
    for tag, name, _ in SETS:
        ratio = np.array([e["model"] / e["persistence"] for e in WINDOW_ERRORS[(tag, m)]])
        if ratio.min() < V_LIM[0] or ratio.max() > V_LIM[1]:
            raise AssertionError(f"panel i: a window of {m} lies outside the axis ({ratio.min():.3f} to {ratio.max():.3f})")
        dx = swarm(np.log10(ratio) * V_MM_Y, 0.29, 1.35) / V_MM_X
        mk = MARK[m]
        axv.plot(I_POS[(tag, k)] + dx, ratio, ls="none", marker=mk, markersize=1.65 * MS_SCALE[mk], markerfacecolor=HUE[m],
                 markeredgecolor="none", zorder=3, clip_on=False)
        for e in WINDOW_ERRORS[(tag, m)]:
            PROV.add("i", name, m, f"{e['window']}: CRPS of the model (value) and of persistence (hi), deg C",
                     round(e["model"], 4), None, round(e["persistence"], 4),
                     rel((ORIG if tag == "before" else NEON) / "runs" / m / "predictions.jsonl"))
axv.set_yscale("log")
frame(axv, yticks=[0.1, 0.3, 1, 3], ylabels=["0.1", "0.3", "1", "3"], xlim=I_XLIM, ylim=V_LIM, yspine=V_LIM)
axv.set_xticks([1.0, 4.7])
axv.set_xticklabels([s[2] for s in SETS], linespacing=1.08)
axv.tick_params(axis="x", length=0, pad=2.2)
axv.spines["bottom"].set_visible(False)
axv.set_ylabel("Relative CRPS")
allow_dead_margin(axv, "both", reason="two sets of windows on a categorical axis; ratio axis on round ticks")

# ---------------------------------------------------------------------------------------------------
# j: contacts of the first chain, true and predicted
# ---------------------------------------------------------------------------------------------------
J_X = 107.8
axq = MMAX("j_key", J_X + 4.3, T4 + 0.1, 32.0, 5.8)
axq.text(0.0, 1.35, "Correct of predicted pairs", ha="left", va="center", **LAB)
qx = 1.0
for m in M3:                                                  # correct pairs of the pairs each model predicted
    ans = CONTACT[m]["real"]["u001"]["answer"] or frozenset()
    s = f"{len(ans & CHAIN_KEY)} of {len(ans)}"
    glyph(axq, qx, 4.25, m, ms=3.1)
    axq.text(qx + 1.5, 4.25, s, ha="left", va="center", **LAB)
    qx += 1.5 + text_mm(s) + 2.6
if qx - 2.6 > 32.0:
    raise AssertionError(f"panel j: the key ({qx - 2.6:.1f} mm) is wider than its place")
ax = AX("j", J_X + 8.2, T4 + 6.4, 26.6, 26.6)
L = CHAIN_LEN
ax.plot([1, L], [1, L], color=GRAY["300"], lw=0.5, zorder=1)
for off in (24, -24):                                       # pairs closer than 24 positions are not scored
    xs_ = np.array([max(1, 1 - off), min(L, L - off)])
    ax.plot(xs_, xs_ + off, color=GRAY["300"], lw=0.5, ls=(0, (2, 2)), zorder=1)
ti = np.array(sorted(CHAIN_KEY))
ax.scatter(ti[:, 1], ti[:, 0], s=1.7, marker="s", c=GRAY["400"], edgecolors="none", zorder=2, clip_on=False)   # true: above the diagonal
PROV.add("j", "w7-protein-post-contacts", "", f"chain {CHAIN_ID}: true contacts (pairs at least 24 apart), {L} residues",
         len(CHAIN_KEY), None, None, rel(CONT / "grading.json"))
for m in M3:
    ans = CONTACT[m]["real"]["u001"]["answer"] or frozenset()
    hit = sorted(p for p in ans if p in CHAIN_KEY)
    miss = sorted(p for p in ans if p not in CHAIN_KEY)
    mk = MARK[m]
    if miss:                                                  # a predicted pair that is not a contact: grey, as a wrong answer
        a_ = np.array(miss)
        ax.scatter(a_[:, 0], a_[:, 1], s=(2.5 * MS_SCALE[mk]) ** 2, marker=mk, c=WRONG_MARK, edgecolors=GRAY["400"],
                   linewidths=0.3, zorder=3, clip_on=False)
    if hit:
        a_ = np.array(hit)
        ax.scatter(a_[:, 0], a_[:, 1], s=(3.4 * MS_SCALE[mk]) ** 2, marker=mk, c=HUE[m], edgecolors=INK, linewidths=0.3,
                   zorder=4, clip_on=False)
    PROV.add("j", "w7-protein-post-contacts", m, f"chain {CHAIN_ID}: predicted pairs that are true contacts (value) of pairs predicted (hi)",
             len(hit), None, len(ans), rel(CONT / "runs" / m / "predictions.jsonl"))
tk = [1, 50, 100, L]
frame(ax, xticks=tk, yticks=tk, xlim=(-3, L + 6), ylim=(L + 6, -3), xlabels=[str(t) for t in tk], ylabels=[str(t) for t in tk])
ax.set_xlabel("Residue")
ax.set_ylabel("Residue")
ax.text(60 + 6.2, 60 - 6.2, "True", ha="center", va="center", rotation=-45, rotation_mode="anchor", **LAB)
ax.text(104 - 6.2, 104 + 6.2, "Predicted", ha="center", va="center", rotation=-45, rotation_mode="anchor", **LAB)

# ---------------------------------------------------------------------------------------------------
# k: precision on the sequences and on the shuffled sequences, against the sequence-blind rule
# ---------------------------------------------------------------------------------------------------
K_X, K_LAB, K_PLOT, K_MAX = 144.4, 21.2, 15.6, 0.45
ax = AX("k", K_X + 0.4, T4 + 5.0, K_LAB + K_PLOT, 28.0)
K_LO = -K_MAX * K_LAB / K_PLOT
RULE = R.ROLE["baseline"]
# rows: the measure that counts a pair not submitted as wrong first, then all submitted pairs and their split
KROWS = [("Top $L$/5", "l5", 0.0), ("All pairs", "all", 2.6),
         (f"No homologue ({PCJ['homolog_counts']['novel_le80']})", "new", 1.0),
         (f"Homologue ({PCJ['homolog_counts']['matched_gt80']})", "hom", 1.0)]
yy = 0.0
for label, kind, gap in KROWS:
    yy += gap
    if kind == "l5":
        rule, rlo, rhi = BLIND["precision_at_L_over_5"]
        rq, rsrc = "precision of the top L/5 pairs, mean over chains", F_PCJ
    elif kind == "all":
        rule, rlo, rhi = BLIND["pooled_precision"], None, None
        rq, rsrc = f"precision of all pairs 24 to 48 positions apart ({BLIND['tp_total']} of {BLIND['pred_total']})", F_PC
    else:
        tp_, pr_ = BLIND_SPLIT[kind]
        rule, rlo, rhi = tp_ / pr_, None, None
        rq, rsrc = (f"precision of all pairs 24 to 48 positions apart on the chains {'without' if kind == 'new' else 'with'} "
                    f"an earlier homologue ({tp_} of {pr_})"), rel(CONT / "grading.json")
    ax.plot([rule, rule], [yy - 0.75, yy + 2.75], color=RULE, lw=1.0, solid_capstyle="butt", zorder=2)
    PROV.add("k", "w7-protein-post-contacts", "sequence-blind rule", rq, round(float(rule), 5), rlo, rhi, rsrc)
    for mi, m in enumerate(M3):
        y = yy + mi
        c = CONTACT[m]
        marks = []                                            # (value, lo, hi, filled, quantity, source)
        if kind == "l5":
            v, lo, hi = PCJ["models"][m]["real"]["precision_at_L_over_5"]
            marks.append((v, lo, hi, True, "precision of the top L/5 pairs, mean over chains", F_PCJ))
            v, lo, hi = PCJ["models"][m]["shuffled"]["precision_at_L_over_5"]
            marks.append((v, lo, hi, False, "precision of the top L/5 pairs on shuffled sequences, mean over chains", F_PCJ))
        elif kind == "all":
            marks.append((PC.loc[m, "real_precision"], None, None, True,
                          f"precision of all predicted pairs ({int(PC.loc[m, 'tp_total'])} of {int(PC.loc[m, 'pred_total'])})", F_PC))
            marks.append((PC.loc[m, "shuffled_precision"], None, None, False,
                          f"precision on shuffled sequences ({c['shuffled'][0]} of {c['shuffled'][1]})", F_PC))
        else:
            tp_, pr_ = c[kind]
            n_ch = PCJ["homolog_counts"]["novel_le80" if kind == "new" else "matched_gt80"]
            marks.append((tp_ / pr_, None, None, True,
                          f"precision on the {n_ch} chains {'without' if kind == 'new' else 'with'} an earlier homologue ({tp_} of {pr_})",
                          rel(CONT / "runs" / m / "predictions.jsonl")))
        for v, lo, hi, filled, q, src in marks:
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=HUE[m], lw=0.75, solid_capstyle="butt", zorder=3)
            glyph(ax, v, y, m, filled=filled, ms=2.9, z=6 if filled else 5, lw=0.25 if filled else 0.7)
            PROV.add("k", "w7-protein-post-contacts", m, q, round(float(v), 5), lo, hi, src)
    ax.text(-0.032, yy + 1, label, ha="right", va="center", **LAB)
    yy += 3
K_BOT = yy - 0.3
frame(ax, xticks=[0, 0.2, 0.4], xlim=(K_LO, K_MAX), ylim=(K_BOT, -2.9))
ax.text(BLIND["precision_at_L_over_5"][0] + 0.012, -1.75, "Blind rule", ha="left", va="center", **LAB)
ax.plot([BLIND["precision_at_L_over_5"][0]] * 2, [-2.6, -0.75], color=RULE, lw=1.0, solid_capstyle="butt", zorder=2)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Precision", x=(0.2 - K_LO) / (K_MAX - K_LO))
allow_dead_margin(ax, "x", reason="precision from zero; the row labels sit inside the axes")

# ---------------------------------------------------------------------------------------------------
# Extended Data: the secondary analyses that qualify one comparison each
# ---------------------------------------------------------------------------------------------------
ED_BLOCKS = [("sequence", "Enzyme class\nfrom sequence"), ("identifier", "Enzyme class\nfrom accession"),
             ("named", "Accession\nfrom sequence")]
M5 = ["claude-opus-5-5", "claude-opus-4-5", "gpt-6.2-sol", "gpt-5.6-sol", "gemini-4-neon"]   # models of the recall checks
HUE5 = {m: R.ROLE.get(m, R.GENERATION_SHADE.get(m)) for m in M5}
MARK5 = {m: {"Claude": "o", "GPT": "s", "Gemini": "D"}[R.developer(m)] for m in M5}


def extended_data():
    """Secondary analyses of Figure 4, written to out/ed_fig4_secondary.pdf and .png.

    a  mean F1 per chain on real and shuffled sequences and by earlier homologue, against the
       sequence-blind rule (EXP/post_contacts.json), with the paired differences.
    b  controls on two benchmarks outside the suite (data/channel_controls.csv) and the identifier check
       on HINT phase I, also outside the suite (data/memory_checks.csv).
    c  the three identifier checks on enzyme class for all five models that took them.
    d  naive baselines stronger than the benchmark's trivial baseline (data/strong_baselines.csv).
    """
    prov = Provenance()
    W, H = 181.9, 106.0
    f2 = plt.figure(figsize=(W * MM, H * MM))
    axd = {}

    def ax_(key, x, y, w, h):
        a_ = f2.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
        axd[key] = a_
        return a_

    def letter(x, y, s_):
        t_ = f2.text(x / W, 1 - y / H, s_, **{**LABEL_PROPS, "va": "top"})
        t_._ying_panel_letter = True

    def mark(axis, x, y, m, filled=True, ms=3.0, colours=HUE5, marks=MARK5):
        mk = marks[m]
        axis.plot([x], [y], ls="none", marker=mk, markersize=ms * MS_SCALE[mk], zorder=5, clip_on=False,
                  markerfacecolor=colours[m] if filled else "white", markeredgecolor=INK if filled else colours[m],
                  markeredgewidth=0.3 if filled else 0.75)

    def rows_axis(key, x, y, label_w, plot_w, h, lim, ticks, n_rows_units, xlabel):
        """An axes whose left part holds the row labels; returns (axes, data x of the label edge)."""
        a_ = ax_(key, x, y, label_w + plot_w, h)
        lo = lim[1] - (lim[1] - lim[0]) * (label_w + plot_w) / plot_w
        frame(a_, xticks=ticks, xlim=(lo, lim[1]), ylim=(n_rows_units, -0.8))
        a_.set_yticks([])
        a_.spines["left"].set_visible(False)
        a_.set_xlabel(xlabel, x=((ticks[0] + ticks[-1]) / 2 - lo) / (lim[1] - lo))
        allow_dead_margin(a_, "both", reason="the row labels sit inside the axes")
        return a_, lo

    # ---- a: F1 on the contact test against the sequence-blind rule
    OTHER4 = [m for m in R.FRONTIER if m not in M3]
    cont_scores = read_json(CONT / "scores.json")["models"]
    HUE7 = {m: R.ROLE[m] for m in R.FRONTIER}

    def f1_stored(m):
        v = cont_scores[m]["views"]["record"]
        return (v["value"], *v["interval"])

    for m in M3:
        check_close(f1_stored(m)[0], PCJ["models"][m]["real"]["f1"][0], f"stored F1 of {m}", tol=1e-9)
    groups = [("Sequence", lambda m: PCJ["models"][m]["real"]["f1"], True, M3),
              ("Shuffled sequence", lambda m: PCJ["models"][m]["shuffled"]["f1"], False, M3),
              ("New chains", lambda m: PCJ["models"][m]["by_homolog"]["novel_le80_f1"], True, M3),
              ("Earlier homologue", lambda m: PCJ["models"][m]["by_homolog"]["matched_gt80_f1"], True, M3),
              ("Four other models", f1_stored, True, OTHER4)]
    n_units = 4 * 3 + 4 + 4 * 0.9 - 0.2
    a1, lo1 = rows_axis("a", 2.0, 5.0, 26.5, 20.5, 47.0, (-0.008, 0.245), [0, 0.1, 0.2], n_units, "F1, mean over chains")
    b_v, b_lo, b_hi = BLIND["f1"]
    a1.add_patch(Rectangle((b_lo, -0.8), b_hi - b_lo, n_units + 0.8, facecolor=GRAY["100"], edgecolor="none", zorder=1))
    a1.plot([b_v, b_v], [-0.8, n_units], color=R.ROLE["baseline"], lw=0.8, zorder=2)
    prov.add("a", "w7-protein-post-contacts", "sequence-blind rule", "mean F1 per chain", b_v, b_lo, b_hi, F_PCJ)
    yy = 0.0
    for label, getter, filled, models in groups:
        for i, m in enumerate(models):
            v, lo, hi = getter(m)
            a1.plot([lo, hi], [yy + i] * 2, color=HUE7[m], lw=0.75, solid_capstyle="butt", zorder=3)
            mark(a1, v, yy + i, m, filled, colours=HUE7, marks=R.MODEL_MARKER)
            if models is not M3:                                 # two models share a developer's hue and mark: name them
                a1.text(hi + 0.008, yy + i, R.MODEL_SHORT[m], ha="left", va="center", **LAB)
            prov.add("a", "w7-protein-post-contacts", m, f"mean F1 per chain, {label.lower()}", v, lo, hi,
                     F_PCJ if models is M3 else rel(CONT / "scores.json"))
        a1.text(lo1, yy + (len(models) - 1) / 2, label, ha="left", va="center", **LAB)
        yy += len(models) + 0.9
    for m in M3:
        check_close(PCJ["models"][m]["real"]["f1"][0], PC.loc[m, "real_f1"], f"F1 of {m}", tol=1e-9)
    a2, lo2 = rows_axis("a_diff", 2.0 + 47.0 + 1.6, 5.0, 20.0, 18.4, 39.0, (-0.062, 0.2), [0, 0.1, 0.2],
                        39.0 / 47.0 * (n_units + 0.8) - 0.8,
                        "Paired difference in F1")
    guide(a2, x=0, lo=-0.8, hi=39.0 / 47.0 * (n_units + 0.8) - 0.8)
    for row, (key, label) in enumerate((("real_minus_blind", "Minus rule"), ("real_minus_shuffled", "Minus shuffled"))):
        for i, m in enumerate(M3):
            d = PCJ["models"][m][key]
            a2.plot([d["lo"], d["hi"]], [row * 3.9 + i] * 2, color=HUE[m], lw=0.75, solid_capstyle="butt", zorder=3)
            mark(a2, d["diff"], row * 3.9 + i, m, True, colours=HUE, marks=MARK)
            prov.add("a", "w7-protein-post-contacts", m, "paired difference in F1, sequence minus "
                     + ("sequence-blind rule" if row == 0 else "shuffled sequence"), d["diff"], d["lo"], d["hi"], F_PCJ)
        a2.text(lo2, row * 3.9 + 1, label, ha="left", va="center", **LAB)

    # ---- b: controls and the identifier check on benchmarks outside the suite
    hint = [(m, -MEM.loc[("hint-id", m), "probe_minus_record"], -MEM.loc[("hint-id", m), "diff_hi"],
             -MEM.loc[("hint-id", m), "diff_lo"]) for m in M5]
    out_rows = [("Trial identifier\nonly", hint, F_MEM, "g3-w2-hint-phase-i")]
    for key, label in (("microbench_image_vs_choices", "Image\nremoved"), ("dnam_full_vs_donor", "Donor header\nonly")):
        sub = CC[CC["control"] == key]
        out_rows.append((label, [(r["model"], r["full_minus_control_better_pos"], r["lo"], r["hi"]) for _, r in sub.iterrows()],
                         F_CC, sub["test"].iloc[0]))
    n_b = sum(len(r[1]) for r in out_rows) + 2 * 0.9 - 0.2
    b1, lo_b = rows_axis("b", 92.0, 5.0, 20.4, 20.6, 39.0, (-0.38, 0.72), [-0.3, 0, 0.3, 0.6], n_b, "Record minus altered record")
    guide(b1, x=0, lo=-0.8, hi=n_b)
    yy = 0.0
    for label, items, src, bench in out_rows:
        for i, (m, v, lo, hi) in enumerate(items):
            b1.plot([lo, hi], [yy + i] * 2, color=HUE5[m], lw=0.75, solid_capstyle="butt", zorder=3)
            mark(b1, v, yy + i, m)
            prov.add("b", bench + " (outside the suite)", m, "paired difference, record minus altered record", v, lo, hi, src)
        b1.text(lo_b, yy + (len(items) - 1) / 2, label, ha="left", va="center", linespacing=1.08, **LAB)
        yy += len(items) + 0.9

    # ---- c: the identifier checks on enzyme class, five models
    c_lab, c_mat, c_tot = 20.6, 21.6, 3.6
    c1 = ax_("c", 134.4, 5.0, c_lab + c_mat + c_tot, 39.0)
    unit = 40 / c_mat
    c1.set_xlim(-c_lab * unit, 40 + c_tot * unit)
    yy = 0.0
    for cond, label in ED_BLOCKS:
        for i, m in enumerate(M5):
            if cond == "sequence":
                vals = {u: o["score"] for u, o in per_unit("care-enzyme-class", m, "record")[0].items()}
                ref = MEM.loc[("care-id", m), "record_score"]
            else:
                vals = probe_units("care-id" if cond == "identifier" else "care-name", m)
                ref = MEM.loc[("care-id" if cond == "identifier" else "care-name", m), "score"]
            check_close(statistics.fmean(vals.values()), ref, f"ED c {cond} {m}")
            for ui, u in enumerate(RECALL_UNITS):
                c1.add_patch(Rectangle((ui + 0.07, yy + i + 0.09), 0.86, 0.82, facecolor=HUE5[m] if vals[u] == 1.0 else WRONG,
                                       edgecolor="none", zorder=3))
            mark(c1, -1.9, yy + i + 0.5, m, ms=2.6)
            c1.text(41.2, yy + i + 0.5, str(int(sum(vals.values()))), ha="left", va="center", fontsize=6, color=INK)
            prov.add("c", "care-enzyme-class", m, f"units right of 40, {label.replace(chr(10), ' ').lower()}",
                     int(sum(vals.values())), None, None, F_MEM)
        c1.text(-4.4, yy + 2.5, label, ha="right", va="center", linespacing=1.08, **LAB)
        yy += 5 + 0.7
    c1.set_ylim(yy - 0.7, 0)
    c1.set_axis_off()
    c1.set_xticks([])
    c1.set_yticks([])
    c1.text(20, yy - 0.7 + 0.45, "Enzyme sequences ($n$ = 40)", ha="center", va="top", **LAB)
    mark_pictorial(c1)

    # ---- d: naive baselines stronger than the trivial baseline of two benchmarks
    SB = R.table("strong_baselines.csv")
    F_SB = rel(R.DATA / "strong_baselines.csv")
    names = {"training_mean_sample40": "Training mean", "naive_persistence_last_value": "Last value", "linear_drift": "Linear drift",
             "recent_7d_ensemble": "Last 7 days", "linear_drift_5member_spread": "Linear drift"}
    m1 = SCORES[(SCORES["test"] == "monash-m1-yearly") & (SCORES["condition"] == "record")].set_index("model")
    neon_scores = read_json(NEON / "scores.json")["models"]
    blocks = [("Annual series (MASE)", "monash-m1-yearly", [(m, m1.loc[m, "score"], m1.loc[m, "lo"], m1.loc[m, "hi"]) for m in M3],
               F_SCORES, [2, 5, 10], (1.6, 11.5)),
              ("Water temperature after training (CRPS, \u00b0C)", "w4-neon-prospective",
               [(m, neon_scores[m]["views"]["record"]["value"], *neon_scores[m]["views"]["record"]["interval"])
                for m in R.FRONTIER],
               rel(NEON / "scores.json"), [1, 1.5, 2], (0.78, 2.35))]
    for bi, (xlabel, test, models, src, ticks, lim) in enumerate(blocks):
        base = [(names[r["baseline"]], float(r["score"]), F_SB) for _, r in SB[SB["test"] == test].iterrows()]
        if test == "w4-neon-prospective":
            base.insert(0, ("Last value", float(PROSP.loc["baseline (persistence)", "crps"]), F_PROSP))
            for m, v, lo, hi in models:
                if m in M3:
                    check_close(v, PROSP.loc[m, "crps"], f"ED d CRPS of {m}")
        d1 = ax_(f"d{bi}", 24.0 + bi * 90.0, 64.0, 62.0, 2.7 * (len(base) + len(models)) + 1.0)
        d1.set_xscale("log")
        for i, (nm, v, s_) in enumerate(base):
            d1.plot([v], [i], ls="none", marker="D", markersize=3.0, markerfacecolor=R.ROLE["baseline"], markeredgecolor=INK,
                    markeredgewidth=0.3, zorder=4, clip_on=False)
            prov.add("d", test, nm, "score of the naive baseline", v, None, None, s_)
        for i, (m, v, lo, hi) in enumerate(models):
            y = len(base) + i
            d1.plot([lo, hi], [y, y], color=R.ROLE[m], lw=0.75, solid_capstyle="butt", zorder=3)
            mark(d1, v, y, m, colours=R.ROLE, marks=R.MODEL_MARKER)
            prov.add("d", test, m, "score with the record", v, lo, hi, src)
        frame(d1, xticks=ticks, xlim=lim, ylim=(len(base) + len(models) - 0.4, -0.6), xlabels=[fmt_tick(t_) for t_ in ticks])
        d1.set_yticks(range(len(base) + len(models)))
        d1.set_yticklabels([b_[0] for b_ in base] + [R.MODEL_SHORT[m] for m, *_ in models])
        d1.tick_params(axis="y", length=0, pad=2.5)
        d1.spines["left"].set_visible(False)
        d1.set_xlabel(xlabel)
        allow_dead_margin(d1, "both", reason="categorical rows; log score axis on round ticks")

    letter(0.0, 0.0, "a")
    letter(89.4, 0.0, "b")
    letter(132.2, 0.0, "c")
    letter(0.0, 60.5, "d")
    prov.write(R.PROVENANCE / "ed_fig4_secondary_values.csv")
    if DRAFT:
        f2.savefig(R.OUT / "ed_fig4_secondary_draft.png", dpi=300, facecolor="white")
        print(figure_preflight(f2, axd, verbose=False)["text"])
    else:
        save_figure(f2, str(R.OUT / "ed_fig4_secondary.pdf"), axes_dict=axd)
        f2.savefig(R.OUT / "ed_fig4_secondary.png", dpi=300, facecolor="white")
    plt.close(f2)
    return prov


# ---------------------------------------------------------------------------------------------------
# panel letters
# ---------------------------------------------------------------------------------------------------
LETTER(0.0, T1, "a")
LETTER(0.0, T2, "b")
LETTER(0.0, T3, "c")
LETTER(D_X - 0.6, T3, "d")
LETTER(E_X - 0.8, T3, "e")
LETTER(F_X - 0.4, T3, "f")
LETTER(0.0, T4, "g")
LETTER(H_X - 0.4, T4, "h")
LETTER(I_X - 0.6, T4, "i")
LETTER(J_X - 0.2, T4, "j")
LETTER(K_X - 0.2, T4, "k")

prov_path = PROV.write(R.PROVENANCE / "fig4_values.csv")
R.OUT.mkdir(parents=True, exist_ok=True)
if NO_TINT:
    fig.savefig(NO_TINT, dpi=300, facecolor="white")
    sys.exit(0)
if DRAFT:
    fig.savefig(R.OUT / "fig4_draft.png", dpi=300, facecolor="white", bbox_inches=None)
    rep = figure_preflight(fig, AXD, verbose=False)
    print(rep["text"])
    print("rows in provenance:", len(PROV.rows), "| values below the axis in b:", n_below)
    if os.environ.get("ED"):
        extended_data()
    sys.exit(0)
save_figure(fig, str(R.OUT / "fig4.pdf"), axes_dict=AXD)
fig.savefig(R.OUT / "fig4.png", dpi=300, facecolor="white")
print("wrote", R.OUT / "fig4.pdf", "and", prov_path, "| rows:", len(PROV.rows), "| below the axis in b:", n_below)
ed = extended_data()
print("wrote", R.OUT / "ed_fig4_secondary.pdf", "| rows:", len(ed.rows))
