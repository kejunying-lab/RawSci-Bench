"""Wrap the PTB-XL benchmark's pooled macro AUROC for a fixed ECG sample."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rawbench_scorer import main
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
SELECTION = json.loads((HERE / "selection.json").read_text())
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
PRIORS = [SELECTION["train_positive_counts"][label] / SELECTION["eligible_training"]
          for label in CLASSES]


def load_official_evaluator():
    # Load the published function without unrelated training and plotting imports.
    source = HERE / "source" / "benchmarking-utils.py"
    function = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "evaluate_experiment")
    scope = {"roc_auc_score": roc_auc_score, "pd": pd}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), scope)
    return scope[function.name]


def scores_or_prior(answer):
    if (isinstance(answer, list) and len(answer) == len(CLASSES)
            and all(type(value) in (int, float) and 0 <= value <= 1 for value in answer)):
        return answer
    return PRIORS


def score_units(units):
    if len(units) != len(SELECTION["selected"]):
        raise ValueError("macro AUROC requires the full common sample of 40 ECGs")
    truth = np.asarray([unit["key"] for unit in units])
    if truth.shape != (len(units), len(CLASSES)) or not np.isin(truth, [0, 1]).all():
        raise ValueError("expected five binary keys per record")
    if not ((truth.sum(axis=0) > 0) & (truth.sum(axis=0) < len(units))).all():
        raise ValueError("macro AUROC requires both outcomes in each class")
    scores = np.asarray([scores_or_prior(unit["answer"]) for unit in units])
    return float(load_official_evaluator()(truth, scores)["macro_auc"].iat[0])


if __name__ == "__main__":
    main(score_units=score_units)
