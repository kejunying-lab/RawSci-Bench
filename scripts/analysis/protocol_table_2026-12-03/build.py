#!/usr/bin/env python3
"""Protocol table asked for by the Cell editor (2 December 2026): for each benchmark why it was chosen, the input, the
output, the success criterion and the ground truth. Every cell comes from the conversion card (card.json) or from the
selection records (wave6_canon_*.csv: quoted evidence that a field evaluates its specialist models on the benchmark).
Nothing is filled in by hand; a missing value stays empty and is counted. Output: protocol_table.csv beside this script."""
import os
import collections, csv, glob, importlib.util, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(P / "analysis"))
from paper_suite import EXCLUSIONS, PENDING, REPLACEMENTS, TRUTH, TRUTH_FIELDS
W = (Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[3])) / "experiment/exp1")).parent); C = W / "exp1/conversions"
spec = importlib.util.spec_from_file_location("m", P / "analysis/metrics_by_domain_2026-12-03/build.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
OUTPUT = {"label": "One class label", "text_exact": "One text answer", "number": "One number", "number_list": "A list of numbers", "probability": "One probability", "index_pairs": "A list of position pairs", "structured": "A structured answer (JSON)"}
tests = {r["test"]: r for r in csv.DictReader(open(P / "data/tests.csv"))}
truth = {r["conversion"]: r for r in csv.DictReader(TRUTH.open())}
ids = [(t, "analysed") for t in tests] + [
    (t, "excluded from main analysis" if t in EXCLUSIONS else "incomplete runs")
    for t in PENDING if t not in tests
]
canon = {}
for f in sorted(glob.glob(str(W / "wave6_canon*.csv"))):
    for r in csv.DictReader(open(f)):
        ev = [(r.get(f"standing_evidence_{i}_url") or "", r.get(f"standing_evidence_{i}_quote") or "") for i in (1, 2, 3)]
        ev = [e for e in ev if e[0]]
        for k in (r.get("conversion_id"), r.get("test_id")):
            if k and ev and len(ev) > len(canon.get(k.strip(), [])): canon[k.strip()] = ev
rows, empty = [], collections.Counter()
for cid, status in ids:
    d = json.load(open(C / cid / "card.json")); base = re.sub(r"-(allgenes|revisions|resumed)$", "", cid)
    metric = d.get("metric"); key = metric if isinstance(metric, str) else (metric or {}).get("name") or (metric or {}).get("id") or ""
    t = tests.get(cid, {}); name = m.NAME.get(t.get("metric") or key, m.NAME.get(key, ("", "")))[0]
    direction = t.get("direction") or (metric or {}).get("direction", "") if not isinstance(metric, str) else t.get("direction", "")
    obs = "; ".join(f"{o.get('name')} ({o.get('kind')})" for o in d.get("observations") or [])
    ev = canon.get(cid) or canon.get(base) or []
    src = d.get("source") or {}; sp = d.get("split") or {}; tgt = d.get("target") or {}
    row = {"domain": t.get("domain") or d.get("domain", ""), "benchmark": t.get("title") or d.get("title", ""), "conversion": cid, "status": status,
           "why chosen": f"The field evaluates its specialist models on it ({len(ev)} quoted source{'s' if len(ev) != 1 else ''})" if ev else "From the catalogue of raw-record benchmarks",
           "evidence": " | ".join(f"{u}: {q}" for u, q in ev), "question": d.get("question_text", ""), "input": f"{d.get('unit', '')}: {obs}",
           "output": OUTPUT.get(tgt.get("type"), ""), "ground truth": f"{src.get('name', '')}; {sp.get('description', '')}".strip("; "),
           "success criterion": name, "better": "higher" if str(direction).startswith("h") else "lower" if direction else "",
           "test units": sp.get("test_units_total", ""), "source": src.get("url", ""), "licence": src.get("licence", ""),
           **{field: truth.get(cid, {}).get(field, "") for field in TRUTH_FIELDS}}
    for k, v in row.items():
        if v in ("", None) and k != "evidence": empty[k] += 1
    rows.append(row)
out = HERE / "protocol_table.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(sorted(rows, key=lambda r: (r["domain"], r["benchmark"])))
print(len(rows), "benchmarks;", sum(bool(r["evidence"]) for r in rows), "with quoted evidence; empty cells:", dict(empty))
