"""Use the Pearson scorer named in the released DeepSTARR notebook."""

from scipy.stats import pearsonr

from rawbench_scorer import main


def score_units(units):
    truth = [unit['key'] for unit in units]
    predicted = [unit['answer'] if unit['answer'] is not None else 0.0 for unit in units]
    if len(set(truth)) < 2 or len(set(predicted)) < 2:
        return 0.0
    return float(pearsonr(truth, predicted).statistic)


if __name__ == '__main__':
    main(score_units=score_units)
