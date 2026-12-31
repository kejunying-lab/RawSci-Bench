"""Use the EternaBench Pearson function on the frozen Round 1 mask."""
import json
from functools import lru_cache

import numpy as np
from scipy.stats import pearsonr

from rawbench_scorer import main


@lru_cache(maxsize=4096)
def inclusions(value):
    return np.array(json.loads(value), dtype=bool)


def probabilities(value, length):
    if (not isinstance(value, (tuple, list)) or len(value) != length
            or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in value)):
        return None
    return np.asarray(value, dtype=float)


def score_units(units):
    measurements, estimates = [], []
    for row in units:
        meta = row["meta"]
        mask = inclusions(meta["score_mask"])
        key = probabilities(row["key"], len(mask))
        assert key is not None
        answer = probabilities(row["answer"], len(mask))
        if answer is None:
            answer = np.array(json.loads(meta["floor_profile"]), dtype=float)
        measurements.append(key[mask])
        estimates.append(answer[mask])
    x, y = np.concatenate(measurements), np.concatenate(estimates)
    if len(y) < 2 or not np.ptp(x) or not np.ptp(y):
        return 0.0
    return float(pearsonr(x, y).statistic)


if __name__ == "__main__":
    main(score_units=score_units)
