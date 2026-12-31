"""Expose Graph2SMILES exact-match scoring to rawbench."""

import ast
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from rdkit import Chem, RDLogger

from rawbench_scorer import main


RDLogger.DisableLog('rdApp.*')


def upstream_score():
    utils_path = Path('source/g2s-data-utils.py')
    predict_path = Path('source/g2s-predict.py')
    utils_tree = ast.parse(utils_path.read_text())
    predict_tree = ast.parse(predict_path.read_text())
    canonicalizer, = [node for node in utils_tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == 'canonicalize_smiles']
    predictor, = [node for node in predict_tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == 'main']
    block, = [node for node in predictor.body
              if isinstance(node, ast.If) and ast.unparse(node.test) == 'args.do_score']
    namespace = {'np': np, 'Chem': Chem, 'logging': logging}
    exec(compile(ast.Module(body=[canonicalizer], type_ignores=[]), str(utils_path), 'exec'), namespace)
    return compile(ast.Module(body=block.body, type_ignores=[]), str(predict_path), 'exec'), namespace


SCORING, NAMESPACE = upstream_score()


def score_units(units):
    with TemporaryDirectory(dir=Path.cwd()) as temp:
        targets = Path(temp) / 'target'
        predictions = Path(temp) / 'prediction'
        targets.write_text(''.join(f"{unit['key']}\n" for unit in units))
        answers = [unit['answer'] or '' for unit in units]
        # The upstream file format uses commas for beams. This task accepts one SMILES.
        predictions.write_text(''.join('\n' if any(ch in '\r\n,' for ch in x) else x + '\n'
                                       for x in answers))
        namespace = {**NAMESPACE, 'args': SimpleNamespace(test_tgt=targets, result_file=predictions, n_best=1)}
        exec(SCORING, namespace)
        return namespace['mean_accuracies'][0].item()


if __name__ == '__main__':
    main(score_units=score_units)
