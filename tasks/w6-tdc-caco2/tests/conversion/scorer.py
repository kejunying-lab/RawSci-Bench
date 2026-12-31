"""Call scikit-learn MAE, which is PyTDC's Caco2_Wang evaluator."""

import ast
from pathlib import Path

from rawbench_scorer import main
from sklearn.metrics import mean_absolute_error


def verify_tdc_dispatch():
    source = Path(__file__).resolve().parent / "source/tdc-evaluator.py"
    tree = ast.parse(source.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.If) or ast.unparse(node.test) != "self.name == 'mae'":
            continue
        assert len(node.body) == 1
        assert ast.unparse(node.body[0]) == "self.evaluator_func = mean_absolute_error"
        return
    raise ValueError("The pinned PyTDC code no longer dispatches MAE to scikit-learn")


verify_tdc_dispatch()


def score_units(units):
    valid = [unit for unit in units if unit["answer"] is not None]
    if not valid:
        return None
    return float(mean_absolute_error([unit["key"] for unit in valid],
                                     [unit["answer"] for unit in valid]))


if __name__ == "__main__":
    main(score_units=score_units)
