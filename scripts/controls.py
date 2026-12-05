#!/usr/bin/env python3
"""Coordinates against residue identities on the ProteinShake enzyme-class units.

w5-protein-proteinshake gives the C-alpha coordinates with the residue identity of each position, the input the
published specialist reads. The control conversion controls/conversions/w5-protein-proteinshake-seq gives the same
40 units with the identities alone. For each model that completed both, this scores every unit under both records
and reports the paired difference (coordinates minus identities), percentile bootstrap over units, 2,000
resamples, seed 20261123. Writes exp1/controls.json. Calls no model.
"""
import json, os, random, statistics, sys
from pathlib import Path

X = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
os.environ["RAWBENCH_WORK"] = str(X.parent)
sys.path.insert(0, str(X))
import compare_pairs as cp  # noqa: E402

rb = cp.rb
WITH = X / "conversions" / "w5-protein-proteinshake"
WITHOUT = X / "controls" / "conversions" / "w5-protein-proteinshake-seq"
MODELS = ["claude-opus-5-5", "claude-opus-4-5", "claude-opus-5", "gpt-6.2-sol", "gpt-5.6-sol", "gpt-6-sol",
          "gemini-4-neon"]
SEED, REPS = 20261123, 2000


def boot(values):
    rng = random.Random(SEED)
    n = len(values)
    draws = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(REPS))
    return statistics.fmean(values), draws[int(0.025 * REPS)], draws[int(0.975 * REPS) - 1]


def correct(conv, model, keys, items):
    got = cp.answers(conv, conv["folder"] / "runs" / model, "record")
    if got is None:
        return None
    return {u: float(got.get(u) is not None and got[u] == keys[u]) for u in items}


def main():
    a, b = cp.load(WITH), cp.load(WITHOUT)
    items = sorted(a["units"])
    assert [a["units"][u]["source_id"] for u in items] == [b["units"][u]["source_id"] for u in items]
    assert [a["units"][u]["target"] for u in items] == [b["units"][u]["target"] for u in items]
    akeys, bkeys = rb.stored_keys(a["card"], a["units"]), rb.stored_keys(b["card"], b["units"])
    out = {"units": len(items), "models": {}}
    for model in MODELS:
        first, second = correct(b, model, bkeys, items), correct(a, model, akeys, items)
        if first is None or second is None:
            continue
        m, lo, hi = boot([second[u] - first[u] for u in items])
        out["models"][model] = {"identities": boot([first[u] for u in items]),
                                "coordinates": boot([second[u] for u in items]),
                                "difference": {"diff": m, "lo": lo, "hi": hi,
                                               "verdict": "higher" if lo > 0 else "lower" if hi < 0 else
                                               "no difference"}}
        e = out["models"][model]
        print(f"{model:16} identities {e['identities'][0]:.3f} [{e['identities'][1]:.3f}, {e['identities'][2]:.3f}]"
              f"  coordinates {e['coordinates'][0]:.3f} [{e['coordinates'][1]:.3f}, {e['coordinates'][2]:.3f}]"
              f"  difference {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    (X / "controls.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
