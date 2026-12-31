"""Wrap TorchDrug's published pooled Spearman correlation."""

import ast
from pathlib import Path

import torch

from rawbench_scorer import main


def scatter_mean(values, index, *, dim, dim_size):
    output = values.new_zeros(dim_size)
    return output.scatter_reduce(dim, index, values, reduce="mean", include_self=False)


def load_metric():
    source = Path(__file__).with_name("source") / "official-metric.py"
    definition = next(node for node in ast.parse(source.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == "spearmanr")
    definition.decorator_list = []
    namespace = {"torch": torch, "scatter_mean": scatter_mean}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["spearmanr"]


spearmanr = load_metric()
torch.set_num_threads(1)


def score_units(units):
    # Minus infinity gives abstentions the joint lowest rank without discarding units.
    prediction = [float("-inf") if unit["answer"] is None else unit["answer"] for unit in units]
    targets = [unit["key"] for unit in units]
    return spearmanr(torch.tensor(prediction, dtype=torch.float64),
                     torch.tensor(targets, dtype=torch.float64)).item()


if __name__ == "__main__":
    main(score_units=score_units)
