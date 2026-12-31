"""FluSight relative WIS for the complete peer panel bundled with RawSci-Bench."""

import json
import math

from rawbench_scorer import main, number

LOWER = (0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)


def valid_forecast(answer):
    return (
        isinstance(answer, list)
        and len(answer) == 23
        and all(type(value) in (int, float) and 0 <= value and math.isfinite(value) for value in answer)
        and all(a <= b for a, b in zip(answer, answer[1:]))
    )


def wis(observed, forecast):
    """Median loss and eleven weighted central interval scores on the log1p scale."""
    y = math.log1p(observed)
    q = [math.log1p(value) for value in forecast]
    terms = [0.5 * abs(q[11] - y)]
    for i, p in enumerate(LOWER):
        lo, hi = q[i], q[-i - 1]
        terms.append(p * (hi - lo) + max(0.0, lo - y, y - hi))
    return math.fsum(terms) / 11.5


def score_units(units):
    candidate, reference = [], []
    peer_names = None
    positive = set()
    for unit in units:
        baseline = json.loads(unit["meta"]["baseline_quantiles"])
        truth = unit["key"]
        peers = json.loads(unit["meta"]["peer_wis"])
        if not valid_forecast(baseline) or not valid_forecast(truth) or truth.count(truth[0]) != len(truth):
            raise ValueError(f"Invalid source forecast or truth for {unit['item_id']}")
        if peer_names is None:
            peer_names = set(peers)
        if not peers or set(peers) != peer_names or any(number(value) < 0 for value in peers.values()):
            raise ValueError(f"Expected a complete WIS panel for {unit['item_id']}")
        positive.update(name for name, value in peers.items() if value > 0)
        answer = unit["answer"]
        reference.append(wis(truth[0], baseline))
        candidate.append(wis(truth[0], answer) if valid_forecast(answer) else reference[-1])

    # All models share every observation. Each pairwise ratio is S_i / S_j,
    # where S is total WIS. The geometric means for the two models therefore
    # have the same denominator, which cancels when scaled to the baseline.
    # A perfect forecast has zero loss, the limiting relative score.
    total = math.fsum(reference)
    if positive != peer_names or total <= 0:
        raise ValueError("Relative WIS requires positive baseline and peer totals")
    return math.fsum(candidate) / total


if __name__ == "__main__":
    main(score_units=score_units)
