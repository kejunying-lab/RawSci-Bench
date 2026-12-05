"""Input and output for a rawbench command scorer."""

import json
import math
from pathlib import Path
import statistics
import sys


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite numeric score")
    return value


def read_units(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("units"), list) or not payload["units"]:
        raise ValueError("expected a nonempty units array")
    units = {}
    for unit in payload["units"]:
        if (not isinstance(unit, dict) or set(unit) != {"item_id", "answer", "key", "meta"} or
                not isinstance(unit["item_id"], str) or not unit["item_id"] or
                not isinstance(unit["meta"], dict)):
            raise ValueError("expected units with item_id, answer, key, and meta")
        if unit["item_id"] in units:
            raise ValueError("duplicate item_id")
        units[unit["item_id"]] = unit
    return units


def main(*, score_unit=None, score_units=None):
    """Pass one callable accepting a unit or a list of units. Pooled scores may be undefined."""
    try:
        if (score_unit is None) == (score_units is None):
            raise ValueError("provide exactly one of score_unit and score_units")
        if len(sys.argv) != 3:
            raise ValueError("expected input.json and output.json arguments")
        payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        units = read_units(payload)
        if score_unit is not None:
            if "resamples" in payload:
                raise ValueError("mean scorer does not accept resamples")
            per_unit = {item_id: number(score_unit(unit)) for item_id, unit in units.items()}
            result = {"score": statistics.fmean(per_unit.values()), "per_unit": per_unit}
        else:
            def pooled(sample):
                value = score_units(sample)
                return None if value is None else number(value)

            result = {"score": pooled(list(units.values()))}
            if "resamples" in payload:
                draws = payload["resamples"]
                if not isinstance(draws, list) or any(
                        not isinstance(draw, list) or len(draw) != len(units) or
                        any(not isinstance(item_id, str) or item_id not in units for item_id in draw)
                        for draw in draws):
                    raise ValueError("each resample must contain known item ids and match the sample size")
                result["resample_scores"] = [pooled([units[item_id] for item_id in draw])
                                             for draw in draws]
        Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
    except Exception as error:
        detail = str(error).splitlines()
        print(detail[0] if detail else type(error).__name__, file=sys.stderr)
        raise SystemExit(1) from None
