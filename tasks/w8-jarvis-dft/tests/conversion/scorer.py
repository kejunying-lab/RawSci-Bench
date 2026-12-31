"""Invoke the JARVIS leaderboard's MAE function on aligned prediction rows."""

import json
from pathlib import Path

from sklearn.metrics import mean_absolute_error

from rawbench_scorer import main


TRAINING_MEDIAN = json.loads(Path('card.json').read_text())['bars']['floor']['answers']['value']


def score_units(units):
    return float(mean_absolute_error(
        [unit['key'] for unit in units],
        [TRAINING_MEDIAN if unit['answer'] is None else unit['answer'] for unit in units],
    ))


if __name__ == '__main__':
    main(score_units=score_units)
