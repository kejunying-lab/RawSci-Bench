"""Score corrections shared by the revision and the evaluation CLI."""

import math
from statistics import fmean


def effective_interval(lo, hi, exact_lo=None, exact_hi=None):
    """Use an available exact interval only for a collapsed bootstrap interval."""

    def finite(value):
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    if not (finite(lo) and finite(hi)):
        return None, None
    if lo == hi and finite(exact_lo) and finite(exact_hi):
        return exact_lo, exact_hi
    return lo, hi


def expected_floor(card, units, rb):
    """Uniform expectation over all permutations, including fixed points."""
    floor = card.get("bars", {}).get("floor") or {}
    if (floor.get("answers") or {}).get("strategy") != "shuffled_key":
        return None
    keys = list(rb.stored_keys(card, units).values())
    if not keys:
        raise ValueError(f"{card['id']}: no grading keys for permutation baseline")
    metric = card["metric"]
    if metric["id"] == "list_spearman":
        # Each target receives every answer list with probability 1/n. All
        # per-list correlations must be defined for this linear average.
        if len({len(key) for key in keys}) != 1 or any(len(set(key)) < 2 for key in keys):
            raise ValueError(f"{card['id']}: unequal lengths or constant ranks")
        return fmean(rb.metric_value(metric, [actual], [guess]) for actual in keys for guess in keys)
    if card["id"] == "w8-flip-meltome-mixed" and metric["id"] == "native":
        # The expected centered rank at each position is zero. Use the
        # unrounded Spearman expectation, not a single rounded shuffle.
        return 0.0
    raise ValueError(f"{card['id']}: unsupported permutation metric {metric['id']}")


def corrected_bars(card, units, rb, references):
    """Replace only the permutation baseline, preserving the frozen card."""
    direction, best, floor, specialist = references
    expected = expected_floor(card, units, rb)
    return direction, best, floor if expected is None else expected, specialist


def sequence_validity(card, units, answers):
    """Count whole answers accepted by the BEND or TAPE native scorer."""
    alphabet = {"w6-bend": "012345678", "w6-tape": "HEC"}.get(card["id"])
    if alphabet is None:
        return {}
    valid = 0
    for uid, unit in units.items():
        answer = answers.get(uid)
        if (
            isinstance(answer, str)
            and len(answer) == len(unit["target"])
            and all(symbol in alphabet for symbol in answer)
        ):
            valid += 1
    return {"valid_units": valid, "invalid_units": len(units) - valid, "standing_eligible": valid > 0}
