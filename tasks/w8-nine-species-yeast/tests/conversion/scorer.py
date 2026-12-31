"""Run the official InstaNovo 0.1.7 peptide recall scorer on one spectrum."""

import ast
import re
from pathlib import Path

import numpy as np

from rawbench_scorer import main


source = Path(__file__).with_name('source')
official = source / 'instanovo-code-metrics.py'
definition = next(node for node in ast.parse(official.read_text()).body
                  if isinstance(node, ast.ClassDef) and node.name == 'Metrics')
namespace = {'np': np, 're': re}
exec(compile(ast.Module(body=[definition], type_ignores=[]), str(official), 'exec'), namespace)
config = (source / 'instanovo-base.yaml').read_text()
residue_section = config.split('\nresidues:\n', 1)[1].split('\nn_log:', 1)[0]
residue_masses = {key: float(mass) for key, mass in
                  re.findall(r'^  "([^"]+)": (\d+\.\d+)', residue_section, re.MULTILINE)}
metric = namespace['Metrics'](residue_masses, [0, 1])
aliases = {'C(+57.02)': 'C', 'M(+15.99)': 'M(ox)', 'N(+0.98)': 'N(+.98)', 'Q(+0.98)': 'Q(+.98)'}


def tokens(sequence):
    return [aliases.get(x, x) for x in metric._split_peptide(sequence)]


def score_unit(unit):
    target = tokens(unit['key'])
    prediction = tokens(unit['answer'])
    if not all(x in residue_masses for x in target):
        raise ValueError('Reference contains an unknown residue token')
    if not all(x in residue_masses for x in prediction):
        return 0.0
    return metric.compute_precision_recall([target], [prediction])[2]


if __name__ == '__main__':
    main(score_unit=score_unit)
