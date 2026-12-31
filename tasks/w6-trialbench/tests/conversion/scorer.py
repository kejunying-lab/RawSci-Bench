"""Score the released TrialBench regression task with its published MAE call."""

from sklearn.metrics import mean_absolute_error

from rawbench_scorer import main


def score_trials(units):
    observed = [unit["key"] for unit in units]
    predicted = [
        float(unit["meta"]["training_median_years"]) if unit["answer"] is None else unit["answer"]
        for unit in units
    ]
    return float(mean_absolute_error(observed, predicted))


if __name__ == "__main__":
    main(score_units=score_trials)
