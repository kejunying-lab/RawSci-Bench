"""Wrap the exact pooled MCC function used by the BEND trainer."""
from functools import lru_cache

import numpy as np
from sklearn.metrics import matthews_corrcoef

from rawbench_scorer import main


@lru_cache(maxsize=256)
def unit_counts(key, answer):
    truth = np.frombuffer(key.encode("ascii"), dtype=np.uint8) - ord("0")
    valid = isinstance(answer, str) and len(answer) == len(key)
    valid = valid and all(symbol in "012345678" for symbol in answer)
    predicted = (np.frombuffer(answer.encode("ascii"), dtype=np.uint8) - ord("0")
                 if valid else np.full(len(key), 9, dtype=np.uint8))
    return np.bincount(truth * 10 + predicted, minlength=90)


def score_units(units):
    counts = np.sum([unit_counts(row["key"], row["answer"]) for row in units], axis=0)
    cells = np.flatnonzero(counts)
    return float(matthews_corrcoef(cells // 10, cells % 10, sample_weight=counts[cells]))


if __name__ == "__main__":
    main(score_units=score_units)
