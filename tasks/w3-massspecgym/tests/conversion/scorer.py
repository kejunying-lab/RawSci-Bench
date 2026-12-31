"""Run MassSpecGym's exact graph match at rank one."""

import ast
from pathlib import Path

from rdkit import Chem, RDLogger

from rawbench_scorer import main

sources = Path(__file__).with_name("source")
utils_path = sources / "utils.py"
base_path = sources / "de_novo_base.py"
inchi_helper = next(node for node in ast.parse(utils_path.read_text()).body
                   if isinstance(node, ast.FunctionDef) and node.name == "mol_to_inchi_key")
accuracy = next(node.value for node in ast.walk(ast.parse(base_path.read_text()))
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.ListComp)
                and any(isinstance(target, ast.Name) and target.id == "in_top_k" for target in node.targets))
namespace = {"Chem": Chem}
exec(compile(ast.Module(body=[inchi_helper], type_ignores=[]), str(utils_path), "exec"), namespace)
exact_match = compile(ast.Expression(body=accuracy), str(base_path), "eval")
RDLogger.DisableLog("rdApp.*")


def score_unit(unit):
    key = Chem.MolFromSmiles(unit["key"][0])
    if key is None:
        raise ValueError(f"Invalid reference molecule for {unit['item_id']}")
    answer = unit["answer"]
    if not isinstance(answer, list) or not 1 <= len(answer) <= 10:
        return 0.0
    if any(not isinstance(smiles, str) for smiles in answer):
        return 0.0
    prediction = Chem.MolFromSmiles(answer[0])
    return float(eval(exact_match, {**namespace, "mol_true": [key], "mols_pred_top_k": [[prediction]]})[0])


if __name__ == "__main__":
    main(score_unit=score_unit)
