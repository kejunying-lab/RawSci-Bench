"""Use the NMRArena notebook's stereo-independent top-1 comparison."""

import ast
from functools import lru_cache
import json
from pathlib import Path

from rdkit import Chem, RDLogger

from rawbench_scorer import main

RDLogger.DisableLog("rdApp.*")


def load_official_score():
    source = Path(__file__).resolve().parent / "source/data_analysis.ipynb"
    notebook = json.loads(source.read_text())
    names = {"canonical", "hit_rank", "hit_at_k"}
    functions = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = "".join(cell["source"])
        if not any(f"def {name}(" in text for name in names):
            continue
        functions.extend(node for node in ast.parse(text).body
                         if isinstance(node, ast.FunctionDef) and node.name in names)
    assert {node.name for node in functions} == names and len(functions) == len(names)
    namespace = {"Chem": Chem, "lru_cache": lru_cache}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["hit_at_k"]


hit_at_k = load_official_score()


def score_unit(unit):
    return int(hit_at_k(unit["key"], [unit["answer"]] if unit["answer"] else [], 1))


if __name__ == "__main__":
    main(score_unit=score_unit)
