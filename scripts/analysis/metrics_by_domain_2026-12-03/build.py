#!/usr/bin/env python3
"""Supplementary table of the metric of each benchmark, grouped by domain and by kind of metric
(requested by co-author Eric Sun, 2 December 2026).

Input: data/tests.csv (domain, title, metric, direction, floor, test_units_total, units_sampled),
rebuilt by analysis/refresh.sh. Output: metrics_by_domain.csv beside this script, with a readable
metric name and a metric family for every benchmark. A metric string missing from NAME stops the
build, so a new benchmark cannot enter the table with an unreadable metric code."""
import csv
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data"

# metric string in tests.csv -> (readable name, family)
NAME = {
    "accuracy": ("Accuracy", "Classification"),
    "Accuracy": ("Accuracy", "Classification"),
    "Balanced multiclass accuracy": ("Balanced accuracy over classes", "Classification"),
    "Epoch accuracy": ("Accuracy per 30-s epoch", "Classification"),
    "Matthews correlation coefficient": ("Matthews correlation coefficient", "Classification"),
    "Pooled nucleotide MCC": ("Matthews correlation coefficient over nucleotides", "Classification"),
    "f1": ("F1 score", "Classification"),
    "Global micro-averaged multilabel F1": ("Micro-averaged F1 over labels", "Classification"),
    "Event 1 minimum of sensitivity and positive predictive value": ("Minimum of sensitivity and positive predictive value", "Classification"),
    "auroc": ("Area under the ROC curve", "Classification"),
    "ROC AUC": ("Area under the ROC curve", "Classification"),
    "ROC-AUC": ("Area under the ROC curve", "Classification"),
    "Macro AUROC": ("Macro-averaged area under the ROC curve", "Classification"),
    "Macro one-vs-rest ROC AUC": ("Macro-averaged one-vs-rest area under the ROC curve", "Classification"),
    "CAFA3 protein-centric molecular-function F-max": ("Protein-centric F-max (CAFA3)", "Multilabel prediction"),
    "Pooled per-residue Q3 accuracy": ("Three-state accuracy per residue", "Sequence labelling"),
    "Mean per-strand exact base-pair F1": ("F1 of exact base pairs, mean over strands", "Structure prediction"),
    "mae": ("Mean absolute error", "Regression"),
    "MAE in eV per atom": ("Mean absolute error (eV per atom)", "Regression"),
    "Caco-2 mean absolute error": ("Mean absolute error", "Regression"),
    "Mean absolute error in years": ("Mean absolute error (years)", "Regression"),
    "Activity-cliff RMSE": ("Root-mean-square error on activity-cliff compounds", "Regression"),
    "Pearson correlation": ("Pearson correlation", "Regression"),
    "Pooled nucleotide Pearson correlation": ("Pearson correlation over nucleotides", "Regression"),
    "Pooled Spearman correlation": ("Spearman correlation", "Ranking"),
    "Pooled Spearman rank correlation": ("Spearman correlation", "Ranking"),
    "list_spearman": ("Spearman correlation within each list, averaged", "Ranking"),
    "Top-1 exact canonical SMILES accuracy": ("Top-1 accuracy of canonical SMILES", "Exact structure"),
    "Top-1 molecular graph accuracy": ("Top-1 accuracy of the molecular graph", "Exact structure"),
    "Top-1 molecular structure accuracy": ("Top-1 accuracy of the molecular structure", "Exact structure"),
    "Top-1 reaction equivalence accuracy": ("Top-1 accuracy of the completed reaction", "Exact structure"),
    "Reaction-graph isomorphism accuracy": ("Accuracy of the atom-mapped reaction graph", "Exact structure"),
    "Rank-one connectivity accuracy": ("Top-1 accuracy of the structure connectivity", "Exact structure"),
    "Peptide recall at full coverage": ("Peptide recall at full coverage", "Exact structure"),
    "mase": ("Mean absolute scaled error", "Forecast"),
    "crps_quantile": ("Continuous ranked probability score", "Forecast"),
    "Mean seven-quantile WIS": ("Weighted interval score across seven quantiles", "Forecast"),
    "Relative weighted interval score on log-transformed admissions": ("Relative weighted interval score", "Forecast"),
    "Stargazer pass rate": ("Share of systems recovered (Stargazer pass rate)", "Inference of parameters"),
}


def main():
    rows = sorted(csv.DictReader(open(D / "tests.csv")), key=lambda r: (r["domain"], r["title"]))
    missing = sorted({r["metric"] for r in rows} - set(NAME))
    if missing:
        sys.exit(f"metric strings without a readable name: {missing}")
    out = Path(__file__).with_name("metrics_by_domain.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "benchmark", "metric", "kind of metric", "better", "trivial baseline", "test units in the official split", "units sampled"])
        for r in rows:
            name, family = NAME[r["metric"]]
            w.writerow([r["domain"], r["title"], name, family, "higher" if r["direction"].lower().startswith("h") else "lower",
                        r["floor"], r["test_units_total"], r["units_sampled"]])
    print(out, len(rows))


if __name__ == "__main__":
    main()
