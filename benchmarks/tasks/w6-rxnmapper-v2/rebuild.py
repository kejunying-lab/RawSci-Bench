"""Prepare the Golden split and a first-match atom-mapping baseline."""

import argparse
from collections import defaultdict, deque
from pathlib import Path
import sys

from rdkit import Chem
from rdkit.Chem import AllChem

from h3_util import read_csv, write_csv


def remove_maps(reaction):
    parsed = AllChem.ReactionFromSmarts(reaction, useSmiles=True)
    def render(side):
        molecules = []
        for mol in side:
            copy = Chem.Mol(mol)
            for atom in copy.GetAtoms():
                atom.SetAtomMapNum(0)
            molecules.append(Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True))
        return ".".join(sorted(molecules))
    return ">".join(render(side) for side in (parsed.GetReactants(), parsed.GetAgents(), parsed.GetProducts()))


def first_element_match(reaction):
    def molecules(side):
        return [Chem.MolFromSmiles(mol) for mol in side.split(".")] if side else []

    reactants, agents, products = reaction.split(">")
    left, right = molecules(reactants), molecules(products)
    available = defaultdict(deque)
    next_map = 1
    for mol in left:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(next_map)
            available[atom.GetAtomicNum()].append(next_map)
            next_map += 1
    for mol in right:
        for atom in mol.GetAtoms():
            matches = available[atom.GetAtomicNum()]
            if matches:
                atom.SetAtomMapNum(matches.popleft())

    def render(side):
        return ".".join(Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True) for mol in side)
    return ">".join((render(left), agents, render(right)))


def prepare(folder, tool_dir):
    sys.path.insert(0, str(tool_dir))
    sys.path.insert(0, str(folder))
    from scorer import score_unit

    source = folder / "source"
    rows = []
    for row in read_csv(source / "golden.csv"):
        uid = "golden-" + row["original_id"]
        key = row["mapped_rxn"]
        reaction = remove_maps(key)
        baseline = first_element_match(reaction)
        if score_unit(dict(key=key, answer=key)) != 1:
            raise ValueError(f"{uid}: reference self-match failed")
        rows.append(dict(id=uid, reaction=reaction, mapped=key, element_match=baseline))
    assert len(rows) == 1758 and len({r["id"] for r in rows}) == len(rows)
    write_csv(folder / "records.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing source/ and scorer.py")
    parser.add_argument("--tool-dir", type=Path, required=True, help="Bundled tool folder containing rawbench_scorer.py")
    args = parser.parse_args()
    try:
        prepare(args.folder.resolve(), args.tool_dir.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
