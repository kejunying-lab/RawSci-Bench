"""Use the BPfold release's pair-count scorer with the frozen tool protocol."""

import ast
from pathlib import Path

from rawbench_scorer import main


official = Path(__file__).with_name('source') / 'loss_and_metric.py'
selected = {'_cal_metric_from_tp', 'cal_metric_pairwise'}
definitions = [node for node in ast.parse(official.read_text()).body
               if isinstance(node, ast.FunctionDef) and node.name in selected]
if len(definitions) != len(selected):
    raise ValueError('BPfold metric definitions are missing')
namespace = {}
exec(compile(ast.Module(body=definitions, type_ignores=[]), str(official), 'exec'), namespace)
pairwise = namespace['cal_metric_pairwise']


def partners(pairs, length):
    connections = [0] * length
    for left, right in pairs:
        if not 1 <= left < right <= length or connections[left - 1] or connections[right - 1]:
            return None
        connections[left - 1] = right
        connections[right - 1] = left
    return connections


def score_unit(unit):
    length = int(unit['meta']['length'])
    truth = partners(unit['key'], length)
    if truth is None:
        raise ValueError('Invalid reference structure')
    answer = partners(unit['answer'], length)
    return 0.0 if answer is None else pairwise(answer, truth)[2]


if __name__ == '__main__':
    main(score_unit=score_unit)
