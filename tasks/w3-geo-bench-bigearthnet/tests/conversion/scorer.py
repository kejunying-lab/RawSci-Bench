"""Score the benchmark's multilabel classification predictions."""

from pathlib import Path
import os


os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.venv/matplotlib'))

import torch
from torchmetrics import F1Score

from rawbench_scorer import main


NUM_LABELS = 43


def is_category_list(answer):
    return (isinstance(answer, list)
            and all(type(label) is int and 1 <= label <= NUM_LABELS for label in answer)
            and len(answer) == len(set(answer)))


def binary_row(categories):
    indices = set(categories)
    return [int(index in indices) for index in range(1, NUM_LABELS + 1)]


def score_units(units):
    targets = [binary_row(unit['key']) for unit in units]
    predictions = [binary_row(unit['answer']) if is_category_list(unit['answer'])
                   else [1 - value for value in truth]
                   for unit, truth in zip(units, targets, strict=True)]
    metric = F1Score(task='multilabel', num_labels=NUM_LABELS)
    return float(metric(torch.tensor(predictions), torch.tensor(targets)))


if __name__ == '__main__':
    main(score_units=score_units)
