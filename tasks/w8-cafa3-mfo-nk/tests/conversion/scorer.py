"""Run CAFA3's published protein-centric scorer in full mode."""

import builtins
import contextlib
import io
from pathlib import Path
import re
import shutil
import sys
import tempfile
from types import ModuleType

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "source/upstream"
sys.path[:0] = [str(HERE.parent.parent / "tool"), str(UPSTREAM)]

from rawbench_scorer import main


def load_official():
    path = UPSTREAM / "precrec/precRec.py"
    source = path.read_text()
    cwd = "os.chdir('/home/nzhou/CAFA_assessment_tool')"
    if source.count(cwd) != 1:
        raise ValueError("CAFA3 scorer no longer matches the pinned source")
    # Older Biopython exposed these Python 3 built-ins from this module.
    bridge = ModuleType("Bio._py3k")
    bridge.range, bridge.filter, bridge.basestring = builtins.range, builtins.filter, str
    sys.modules[bridge.__name__] = bridge
    module = ModuleType("official_prec_rec")
    exec(compile(source.replace(cwd, "", 1), str(path), "exec"), module.__dict__)
    return module


OFFICIAL = load_official()
ROOT = "GO:0003674"
ANCESTORS = HERE / "source/mfo-ancestors.txt"


def prepare_ontology():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        graph = Path(tmp) / "go.obo"
        shutil.copyfile(UPSTREAM / "precrec/go_cafa3.obo", graph)
        _, _, mfo_count = OFFICIAL.go_ontology_ancestors_split_write(str(graph))
        path = Path(tmp) / "go_ancestors_mfo.txt"
        lines = []
        for row in path.read_text().splitlines():
            term, ancestors = row.split("\t", 1)
            lines.append(f"{term}\t{','.join(sorted(ancestors.split(',')))}")
        lines.sort()
        assert len(lines) == mfo_count
        ANCESTORS.write_text("\n".join(lines) + "\n")


def terms(value):
    if not isinstance(value, dict):
        return {}
    return {
        term: round(confidence, 2)
        for term, confidence in value.items()
        if re.fullmatch(r"GO:\d{7}", term)
        and type(confidence) in (int, float) and 0 < confidence <= 1
    }


def score_units(units):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        key = Path(tmp) / "key.tsv"
        predictions = Path(tmp) / "predictions.tsv"
        # Give repeated draws different IDs so the official dict retains multiplicity.
        key.write_text("".join(f"{idx}\t{term}\n"
                               for idx, unit in enumerate(units)
                               for term in terms(unit["key"])))
        bench = OFFICIAL.benchmark(str(ANCESTORS), str(key))
        mfo_terms = set(bench.ancestors)
        bench.propagate()
        if len(bench.true_terms) != len(units):
            raise ValueError("Every CAFA3 unit must carry a nonempty molecular-function key")
        predictions.write_text("".join(
            f"{idx}\t{term}\t{confidence:.2f}\n"
            for idx, unit in enumerate(units)
            for term, confidence in terms(unit["answer"]).items()
            if term != ROOT and term in mfo_terms and confidence > 0
        ))
        # The upstream prints status for empty responses and the final threshold.
        with contextlib.redirect_stdout(io.StringIO()):
            evaluator = OFFICIAL.PrecREC(bench, str(predictions), len(mfo_terms))
            return float(evaluator.Fmax_output("full")[2])


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare-ontology"]:
        prepare_ontology()
    else:
        main(score_units=score_units)
