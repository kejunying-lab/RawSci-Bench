"""Grade a single Harbor artifact in the fresh verifier container."""

import json
import math
from pathlib import Path
import sys

import rawbench as rb
import paper_parser
import metrics

paper_parser.install(vars(rb))
ROOT = Path(__file__).resolve().parent
MAX_BYTES = 16 * 1024 * 1024


def read_answers(path, ids):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("missing or oversized submission")
    answers = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=rb.unique_object)
        if not isinstance(row, dict) or set(row) != {"unit", "answer"}:
            raise ValueError("bad fields")
        unit, answer = row["unit"], row["answer"]
        if not isinstance(unit, str) or unit not in ids or ids[unit] in answers:
            raise ValueError("bad unit")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("bad answer")
        answer.encode("utf-8")
        answers[ids[unit]] = {"prediction": answer, "tool_use": False}
    if len(answers) != len(ids):
        raise ValueError("incomplete submission")
    return answers


def grade(path):
    spec = rb.load_json(ROOT / "private.json")
    card, units = spec["card"], spec["units"]
    metric = card["metric"]
    base, best = spec["baseline"], spec["best"]
    result = dict(task=card["id"], view=spec["view"], units=len(units),
                  metric=metric.get("name", metric["id"]), baseline=base, best=best,
                  simulated_source=spec["simulated_source"], score=None, reward=0.0)
    try:
        rows = read_answers(path, spec["ids"])
        parsed, accepted = rb.scoring_answers(card, units, rows)
        if (set(parsed) != set(units) or any(x is None for x in parsed.values())
                or metrics.sequence_validity(card, units, accepted).get("invalid_units", 0)):
            raise ValueError("unparseable prediction")
    except (ValueError, OverflowError, RecursionError):
        return dict(result, status="invalid_submission")

    # Missing dependencies and scorer failures must surface as verifier errors.
    keys = rb.stored_keys(card, units)
    if "scorer" in metric:
        metric["scorer"]["argv"] = [sys.executable, "-B", "scorer.py"]
        value, _ = rb.native_result(ROOT / "conversion", metric, units, keys, units, accepted)
    else:
        value = rb.builtin_estimate(card, units, keys, list(units), accepted, replicates=0)["value"]
    if value is None or not math.isfinite(value):
        return dict(result, status="undefined_metric")
    skill = (value - base) / (best - base)
    return dict(result, status="scored", score=value, reward=max(0.0, min(skill, 1.0)))


if __name__ == "__main__":
    result = grade(Path("/logs/artifacts/answers.jsonl"))
    out = Path("/logs/verifier")
    out.mkdir(parents=True, exist_ok=True)
    (out / "score.json").write_bytes(rb.json_bytes(result))
    (out / "reward.txt").write_text(f"{result['reward']}\n")
