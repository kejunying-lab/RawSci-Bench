"""Score reaction completions with CompleteRXN's public v2 scorer."""

from pathlib import Path
import sys

from rdkit import RDLogger

from rawbench_scorer import main

sys.path.insert(0, str(Path(__file__).resolve().parent / "source" / "official" / "src"))
from completerxn.scoring import evaluate_rows

RDLogger.DisableLog("rdApp.*")


def score_pairs(references, predictions):
    return evaluate_rows(references, predictions, stereo=True)


def score_unit(unit):
    uid = unit["item_id"]
    rows, _ = score_pairs(
        [{"reaction_id": uid, "reference": unit["key"]}],
        [{"reaction_id": uid, "prediction": unit["answer"]}],
    )
    return rows[0]["equivalence"]


if __name__ == "__main__":
    main(score_unit=score_unit)
