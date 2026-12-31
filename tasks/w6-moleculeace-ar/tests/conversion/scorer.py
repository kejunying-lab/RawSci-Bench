"""Compute MoleculeACE's cliff-subset RMSE with the released scoring functions."""

import ast
from pathlib import Path
from typing import List, Union
import warnings

import numpy as np
from rawbench_scorer import main


def load_official_metric():
    source = Path(__file__).resolve().parent / "source/official_utils.py"
    names = {"calc_rmse", "calc_cliff_rmse"}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid escape sequence.*", category=SyntaxWarning)
        tree = ast.parse(source.read_text(), filename=str(source))
    bodies = [node for node in tree.body
              if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in bodies} == names
    namespace = {"np": np, "List": List, "Union": Union}
    exec(compile(ast.Module(body=bodies, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["calc_cliff_rmse"]


calc_cliff_rmse = load_official_metric()


def score_units(units):
    valid = [unit for unit in units if unit["answer"] is not None]
    if not valid:
        return None
    keys = [unit["key"] for unit in valid]
    predictions = [unit["answer"] for unit in valid]
    return float(calc_cliff_rmse(predictions, keys, cliff_mols_test=[1] * len(valid)))


if __name__ == "__main__":
    main(score_units=score_units)
