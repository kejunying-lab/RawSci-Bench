"""PhysioNet 2012 Event 1 as defined by the published Score1 formula."""

from rawbench_scorer import main


def event_one(units):
    true_positives = 0
    observed_deaths = 0
    predicted_deaths = 0
    for unit in units:
        observed = unit["key"]
        predicted = unit["answer"]
        if observed not in ("0", "1") or predicted not in (None, "0", "1"):
            raise ValueError("expected binary mortality labels")
        if predicted is None:
            predicted = "0" if observed == "1" else "1"
        observed_deaths += observed == "1"
        predicted_deaths += predicted == "1"
        true_positives += observed == predicted == "1"

    denominator = max(observed_deaths, predicted_deaths)
    return true_positives / denominator if denominator else 0.0


if __name__ == "__main__":
    main(score_units=event_one)
