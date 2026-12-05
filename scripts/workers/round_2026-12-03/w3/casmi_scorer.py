"""Score rank-one CASMI answers by the connectivity block of a standard InChIKey."""

from rdkit import Chem, rdBase
from rawbench_scorer import main


def connectivity(smiles):
    if not smiles:
        return None
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        key = Chem.MolToInchiKey(molecule) if molecule is not None else ""
    return key.split("-")[0] if key else None


def score_unit(unit):
    key = connectivity(unit["key"])
    if key is None:
        raise ValueError("invalid official CASMI structure")
    return float(connectivity(unit["answer"]) == key)


if __name__ == "__main__":
    main(score_unit=score_unit)
