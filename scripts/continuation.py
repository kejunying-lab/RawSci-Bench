#!/usr/bin/env python3
"""Question against continuation prompt on the Tu and Chen next-amino-acid cuts.

w4-tu-next-residue asks which amino acid comes next (one label, the protocol of every test); w4-tu-continuation
gives the same 40 cuts with the authors' request to write the next 10 residues and scores the first. For each model
that completed both, this scores each unit as correct or not under both prompts and reports the paired difference
(continuation minus question), percentile bootstrap over units, 2,000 resamples, seed 20261123.
Writes exp1/continuation.json. Calls no model.
"""
import json, os, random, statistics, sys
from pathlib import Path

X = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
os.environ["RAWBENCH_WORK"] = str(X.parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_pairs as cp  # noqa: E402

rb = cp.rb
QUESTION, CONTINUATION = "w4-tu-next-residue", "w4-tu-continuation"
MODELS = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
SEED, REPS = 20261123, 2000


def boot(values):
    rng = random.Random(SEED)
    n = len(values)
    draws = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(REPS))
    return statistics.fmean(values), draws[int(0.025 * REPS)], draws[int(0.975 * REPS) - 1]


def main():
    q, c = cp.load(X / "conversions" / QUESTION), cp.load(X / "conversions" / CONTINUATION)
    assert [q["units"][u]["source_id"] for u in sorted(q["units"])] == [c["units"][u]["source_id"] for u in sorted(c["units"])]
    items = sorted(q["units"])
    qkeys, ckeys = rb.stored_keys(q["card"], q["units"]), rb.stored_keys(c["card"], c["units"])
    out = {"units": len(items), "models": {}}
    for model in MODELS:
        qa = cp.answers(q, q["folder"] / "runs" / model, "record")
        ca = cp.answers(c, c["folder"] / "runs" / model, "record")
        if qa is None or ca is None:
            continue
        qs = {u: float(qa.get(u) is not None and qa[u] == qkeys[u]) for u in items}
        _, cs = rb.native_result(c["folder"], c["card"]["metric"], c["units"], ckeys, items, ca)
        d = [cs[u] - qs[u] for u in items]
        m, lo, hi = boot(d)
        out["models"][model] = {"question": boot([qs[u] for u in items]), "continuation": boot([cs[u] for u in items]),
                                "difference": {"diff": m, "lo": lo, "hi": hi,
                                               "verdict": "better" if lo > 0 else "worse" if hi < 0 else "no difference"}}
        e = out["models"][model]
        print(f"{model:16} question {e['question'][0]:.3f}  continuation {e['continuation'][0]:.3f} "
              f"[{e['continuation'][1]:.3f}, {e['continuation'][2]:.3f}]  difference {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    (X / "continuation.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
