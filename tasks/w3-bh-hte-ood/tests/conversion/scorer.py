"""Score reaction success probabilities as in the published performance code."""

from sklearn.metrics import accuracy_score, roc_auc_score

from rawbench_scorer import main


def score_units(units):
    truth = [int(unit["key"]) for unit in units]
    probabilities = [unit["answer"] if unit["answer"] is not None else 1 - key
                     for unit, key in zip(units, truth, strict=True)]
    if len(set(truth)) == 2:
        return float(roc_auc_score(truth, probabilities))
    return float(accuracy_score(truth, [int(value > 0.5) for value in probabilities]))


if __name__ == "__main__":
    main(score_units=score_units)
