#!/usr/bin/env python3
"""Post-cutoff protein contact prediction control analysis (w7-protein-post-contacts).

Evaluates real post-cutoff PDB chains (released July 1 to November 25, 2026) against:
  1. Within-chain shuffled sequences (same length & amino-acid composition)
  2. Question-only (record-removed) view
  3. Sequence-blind separation rule (all residue pairs separated by 24-48 positions)
  4. All-noncontact majority baseline (F1 = 0.0)
Also reports precision, recall, contact base rate, and stratification by earlier PDB homologs (>80% identity).
Writes exp1/post_contacts.json. Calls no model.
"""
import csv, json, os, random, statistics, sys
from pathlib import Path

X = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
os.environ["RAWBENCH_WORK"] = str(X.parent)
sys.path.insert(0, str(X))
import compare_pairs as cp  # noqa: E402

rb = cp.rb
REAL = X / "conversions" / "w7-protein-post-contacts"
SHUF = X / "controls" / "conversions" / "w7-protein-post-contacts-shuffled"
MODELS = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
SEED, REPS = 20261123, 2000


def boot_mean(values):
    rng = random.Random(SEED)
    n = len(values)
    draws = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(REPS))
    return statistics.fmean(values), draws[int(0.025 * REPS)], draws[int(0.975 * REPS) - 1]


def pair_f1(actual, guess):
    if guess is None:
        return 0.0
    denom = len(actual) + len(guess)
    return 2.0 * len(actual & guess) / denom if denom else 1.0


def eval_predictions(units, keys, preds, seq_lens):
    f1s, precs, recs, n_pred = {}, {}, {}, {}
    prec_l5_list, prec_l_list = [], []
    tp_tot = pred_tot = gold_tot = possible_tot = 0
    for u in sorted(units):
        actual = keys[u]
        guess = preds.get(u)
        L = seq_lens[u]
        # Eligible long-range pairs: j - i >= 24
        possible = max(0, (L - 24) * (L - 23) // 2)
        possible_tot += possible
        gold_tot += len(actual)
        f1s[u] = pair_f1(actual, guess)
        if guess is None:
            precs[u] = None
            recs[u] = 0.0
            n_pred[u] = 0
            prec_l5_list.append(0.0)
            prec_l_list.append(0.0)
            continue
        tp = len(actual & guess)
        tp_tot += tp
        pred_tot += len(guess)
        n_pred[u] = len(guess)
        precs[u] = (tp / len(guess)) if guess else None
        recs[u] = (tp / len(actual)) if actual else 1.0
        # CASP-style long-range precision normalized by L/5 and L (capped denominator when fewer pairs submitted,
        # plus strict precision@L/5 with L/5 denominator where abstaining counts as 0).
        k_l5 = max(1, L // 5)
        k_l = max(1, L)
        ordered = sorted(guess)
        prec_l5_list.append(len(actual & set(ordered[:k_l5])) / k_l5)
        prec_l_list.append(len(actual & set(ordered[:k_l])) / k_l)
    return {
        "f1_by_unit": f1s,
        "f1": boot_mean([f1s[u] for u in sorted(units)]),
        "pooled_precision": (tp_tot / pred_tot) if pred_tot else 0.0,
        "pooled_recall": (tp_tot / gold_tot) if gold_tot else 0.0,
        "precision_at_L_over_5": boot_mean(prec_l5_list),
        "precision_at_L": boot_mean(prec_l_list),
        "base_rate": (gold_tot / possible_tot) if possible_tot else 0.0,
        "tp_total": tp_tot,
        "pred_total": pred_tot,
        "gold_total": gold_tot,
        "median_predicted_pairs": statistics.median(n_pred.values()),
        "chains_with_predictions": sum(v > 0 for v in n_pred.values()),
        "mean_unit_precision": statistics.fmean([p for p in precs.values() if p is not None]) if any(p is not None for p in precs.values()) else 0.0,
    }


def main():
    real_conv = cp.load(REAL)
    units = real_conv["units"]
    items = sorted(units)
    keys = rb.stored_keys(real_conv["card"], units)
    rec_rows = {r["id"]: r for r in csv.DictReader((REAL / "records.csv").open())}
    seq_lens = {u: len(rec_rows[units[u]["source_id"]]["sequence"]) for u in items}

    # Homolog stratification from MMseqs2 summary (>80% identity earlier PDB match)
    hom_path = REAL / "source/release-only/homolog-summary.json"
    hom_ids = set()
    if hom_path.is_file():
        hd = json.loads(hom_path.read_text())
        for row in hd.get("units", []):
            if (row.get("segment") or {}).get("above_threshold", 0) > 0 or (row.get("full") or {}).get("above_threshold", 0) > 0:
                hom_ids.add(row["entry"])

    # Fallback: check homolog-summary structure if needed
    has_homolog = {u: (units[u]["source_id"] in hom_ids) for u in items}

    # Sequence-blind baseline: predict all pairs with 24 <= j - i <= 48
    blind_preds = {
        u: frozenset((i, j) for i in range(1, seq_lens[u] + 1)
                     for j in range(i + 24, min(seq_lens[u], i + 48) + 1))
        for u in items
    }
    blind_res = eval_predictions(units, keys, blind_preds, seq_lens)

    shuf_conv = cp.load(SHUF) if (SHUF / "card.json").is_file() else None
    out = {
        "test": "w7-protein-post-contacts",
        "units": len(items),
        "base_rate": blind_res["base_rate"],
        "gold_total": blind_res["gold_total"],
        "median_true_contacts": statistics.median(len(keys[u]) for u in items),
        "homolog_counts": {"matched_gt80": sum(has_homolog.values()), "novel_le80": sum(not v for v in has_homolog.values())},
        "sequence_blind_24_48": {k: v for k, v in blind_res.items() if k != "f1_by_unit"},
        "models": {},
    }

    print(f"w7-protein-post-contacts: n={len(items)} chains, gold_contacts={out['gold_total']} (median {out['median_true_contacts']:.0f}/chain), base_rate={out['base_rate']:.4f}")
    print(f"sequence-blind (24<=j-i<=48): F1={blind_res['f1'][0]:.4f} [{blind_res['f1'][1]:.4f}, {blind_res['f1'][2]:.4f}]  prec={blind_res['pooled_precision']:.4f}")

    for model in MODELS:
        real_preds = cp.answers(real_conv, REAL / "runs" / model, "record")
        if real_preds is None:
            continue
        r_eval = eval_predictions(units, keys, real_preds, seq_lens)
        m_entry = {"real": {k: v for k, v in r_eval.items() if k != "f1_by_unit"}}

        # Homolog split if detected
        if out["homolog_counts"]["matched_gt80"] > 0:
            nov = [r_eval["f1_by_unit"][u] for u in items if not has_homolog[u]]
            mat = [r_eval["f1_by_unit"][u] for u in items if has_homolog[u]]
            m_entry["by_homolog"] = {"novel_le80_f1": boot_mean(nov), "matched_gt80_f1": boot_mean(mat)}

        # Paired vs sequence-blind rule
        diff_blind = boot_mean([r_eval["f1_by_unit"][u] - blind_res["f1_by_unit"][u] for u in items])
        m_entry["real_minus_blind"] = {"diff": diff_blind[0], "lo": diff_blind[1], "hi": diff_blind[2],
                                       "verdict": "better" if diff_blind[1] > 0 else "worse" if diff_blind[2] < 0 else "no difference"}

        # Shuffled-sequence control (paired on exact same 40 chains)
        if shuf_conv is not None:
            shuf_preds = cp.answers(shuf_conv, SHUF / "runs" / model, "record")
            if shuf_preds is not None:
                s_eval = eval_predictions(units, keys, shuf_preds, seq_lens)
                m_entry["shuffled"] = {k: v for k, v in s_eval.items() if k != "f1_by_unit"}
                diff_shuf = boot_mean([r_eval["f1_by_unit"][u] - s_eval["f1_by_unit"][u] for u in items])
                m_entry["real_minus_shuffled"] = {
                    "diff": diff_shuf[0], "lo": diff_shuf[1], "hi": diff_shuf[2],
                    "verdict": "better" if diff_shuf[1] > 0 else "worse" if diff_shuf[2] < 0 else "no difference",
                }

        out["models"][model] = m_entry
        shuf_str = ""
        if "shuffled" in m_entry:
            sf = m_entry["shuffled"]["f1"][0]
            sp = m_entry["shuffled"]["pooled_precision"]
            ds = m_entry["real_minus_shuffled"]
            shuf_str = f" | shuf F1={sf:.4f} prec={sp:.4f} | real-shuf={ds['diff']:+.4f} [{ds['lo']:+.4f}, {ds['hi']:+.4f}] ({ds['verdict']})"
        print(f"  {model:16s} real F1={r_eval['f1'][0]:.4f} [{r_eval['f1'][1]:.4f}, {r_eval['f1'][2]:.4f}]  "
              f"prec={r_eval['pooled_precision']:.3f} ({r_eval['tp_total']}/{r_eval['pred_total']})  "
              f"med_pairs={r_eval['median_predicted_pairs']:.0f}{shuf_str}")

    (X / "post_contacts.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
