"""Apply the FLIP regression evaluator's Spearman calculation."""

from pathlib import Path
import sys

from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tool"))
from rawbench_scorer import main


def score_units(units):
    expected = [unit["key"] for unit in units]
    predictions = [unit["answer"] if unit["answer"] is not None
                   else float(unit["meta"]["training_median"]) for unit in units]
    # Undefined correlations carry zero in rawbench's finite-score interface.
    if len(set(expected)) < 2 or len(set(predictions)) < 2:
        return 0.0
    return round(float(spearmanr(predictions, expected).statistic), 2)


if __name__ == "__main__":
    main(score_units=score_units)
