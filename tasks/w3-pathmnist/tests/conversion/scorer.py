"""Adapt PathMNIST probability answers to the published MedMNIST AUC scorer."""

import ast
import math
from pathlib import Path

import numpy as np
from rawbench_scorer import main
from sklearn.metrics import roc_auc_score


EVALUATOR = Path(__file__).parent / "source" / "official_evaluator.py"
CLASS_COUNT = 9

# Load the official function verbatim. The rest of the upstream module deals
# with dataset installation, CLI files, and metrics outside this conversion.
tree = ast.parse(EVALUATOR.read_text(encoding="utf-8"), filename=str(EVALUATOR))
auc, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "getAUC")
namespace = {"roc_auc_score": roc_auc_score}
exec(compile(ast.Module(body=[auc], type_ignores=[]), str(EVALUATOR), "exec"), namespace)
official_auc = namespace["getAUC"]


def is_probability_vector(value):
    return (
        isinstance(value, list)
        and len(value) == CLASS_COUNT
        and all(type(x) in (float, int) and 0 <= x <= 1 for x in value)
        and math.isclose(sum(value), 1.0, rel_tol=0, abs_tol=1e-6)
    )


def score_units(units):
    labels = []
    scores = []
    for unit in units:
        label = unit["key"].index(1)
        labels.append(label)
        answer = unit["answer"]
        if not is_probability_vector(answer):
            # Rank an invalid response below every valid score for the true
            # class and above every valid score for each other class.
            answer = [2] * CLASS_COUNT
            answer[label] = -1
        scores.append(answer)
    return float(official_auc(np.array(labels), np.array(scores), "multi-class"))


if __name__ == "__main__":
    main(score_units=score_units)
