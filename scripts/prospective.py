#!/usr/bin/env python3
"""Prospective NEON test: water temperatures measured after every model's stated training cutoff.

For conversions/w4-neon-prospective, scores the stored answers of the newest models unit by unit with the
conversion's own scorer (rawbench native_result, the same call rawbench score makes), and compares them, on the
same units, with the record-removed answers and the persistence baseline. No forecast submitted to the EFI challenge
covers a complete sampled unit, so the test has no specialist bar. Lower CRPS is better; differences are
signed so that a positive value favours the language model. Paired percentile bootstrap over units, 2,000
resamples, seed 20261123. Writes exp1/prospective.json. Calls no model.
"""
import csv, json, os, random, statistics, sys
from pathlib import Path

X = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
os.environ["RAWBENCH_WORK"] = str(X.parent)
sys.path.insert(0, str(X))
import compare_pairs as cp  # noqa: E402

rb = cp.rb
CID, RETRO = "w4-neon-prospective", "w3-neon-aquatics"
MODELS = ["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"]
SEED, REPS = 20261123, 2000


def boot_mean(values):
    rng = random.Random(SEED)
    n = len(values)
    draws = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(REPS))
    return statistics.fmean(values), draws[int(0.025 * REPS)], draws[int(0.975 * REPS) - 1]


def paired(first, second, units):
    """Mean of first minus second over units (first is the comparator, second the model): positive favours second."""
    d = [first[u] - second[u] for u in units]
    m, lo, hi = boot_mean(d)
    return {"diff": m, "lo": lo, "hi": hi, "units": len(d),
            "verdict": "better" if lo > 0 else "worse" if hi < 0 else "no difference"}


def site_skills(folder, model):
    """Per-unit CRPS of the model and of persistence, with each unit's site, for one NEON conversion."""
    conv = cp.load(folder)
    units = conv["units"]
    items = list(units)
    keys = rb.stored_keys(conv["card"], units)
    rec = cp.answers(conv, folder / "runs" / model, "record")
    if rec is None:
        return None
    records = {r["id"]: r for r in csv.DictReader((folder / "records.csv").open())}
    _, m = rb.native_result(folder, conv["card"]["metric"], units, keys, items, rec)
    _, b = rb.native_result(folder, conv["card"]["metric"], units, keys, items,
                            {u: json.loads(records[units[u]["source_id"]]["persistence"]) for u in items})
    return [(units[u]["source_id"].split("-")[0], m[u], b[u]) for u in items]


def clustered(pro, retro):
    """Skill (1 - model CRPS / persistence CRPS) on each set and their difference, with 95% intervals from a
    site-cluster bootstrap that resamples the union of sites jointly (preserving pairing across shared sites),
    2,000 resamples, seed 20261123."""
    def by_site(rows):
        out = {}
        for site, m, b in rows:
            out.setdefault(site, []).append((m, b))
        return out

    def skill(groups):
        ms = [m for g in groups for m, _ in g]
        bs = [b for g in groups for _, b in g]
        return 1 - statistics.fmean(ms) / statistics.fmean(bs) if bs and statistics.fmean(bs) else None

    P, R = by_site(pro), by_site(retro)
    all_sites = sorted(set(P) | set(R))
    shared = len(set(P) & set(R))
    rng = random.Random(SEED)
    draws = []
    for _ in range(REPS):
        sampled = [all_sites[rng.randrange(len(all_sites))] for _ in all_sites]
        p_grp = [P[s] for s in sampled if s in P]
        r_grp = [R[s] for s in sampled if s in R]
        if not p_grp or not r_grp:
            continue
        sp, sr = skill(p_grp), skill(r_grp)
        draws.append((sp, sr, sp - sr))
    ci = lambda k: (sorted(d[k] for d in draws)[int(0.025 * len(draws))],
                    sorted(d[k] for d in draws)[int(0.975 * len(draws)) - 1])
    sp0, sr0 = skill(list(P.values())), skill(list(R.values()))
    return {"sites_after": len(P), "sites_before": len(R), "shared_sites": shared,
            "after": (sp0, *ci(0)), "before": (sr0, *ci(1)), "difference": (sp0 - sr0, *ci(2))}


def main():
    folder = X / "conversions" / CID
    conv = cp.load(folder)
    card, units = conv["card"], conv["units"]
    keys = rb.stored_keys(card, units)
    metric = card["metric"]
    items = list(units)

    def scores(answers):
        _, values = rb.native_result(folder, metric, units, keys, items, answers)
        return values

    records = {r["id"]: r for r in csv.DictReader((folder / "records.csv").open())}
    base = scores({u: json.loads(records[units[u]["source_id"]]["persistence"]) for u in items})

    # The EFI archive holds no submitted forecast covering a complete sampled unit, so the card has no specialist.
    assert card["bars"]["specialist"] is None
    out = {"test": CID, "units": len(items), "baseline": boot_mean([base[u] for u in items]), "models": {}}
    retro = json.loads((X / "results.json").read_text())["tests"].get(RETRO, {}).get("zero", {})
    for model in MODELS:
        rec = cp.answers(conv, folder / "runs" / model, "record")
        if rec is None:
            continue
        s = scores(rec)
        entry = {"score": boot_mean([s[u] for u in items]),
                 "vs_baseline": paired(base, s, items), "retrospective": retro.get(model)}
        base_mean = out["baseline"][0]
        entry["skill"] = (entry["score"][0] - base_mean) / (0 - base_mean)
        pro_rows, retro_rows = site_skills(folder, model), site_skills(X / "conversions" / RETRO, model)
        if pro_rows and retro_rows:
            entry["clustered"] = clustered(pro_rows, retro_rows)
            c = entry["clustered"]
            print(f"  {model}: skill after {c['after'][0]:.2f} [{c['after'][1]:.2f}, {c['after'][2]:.2f}] "
                  f"before {c['before'][0]:.2f} [{c['before'][1]:.2f}, {c['before'][2]:.2f}] "
                  f"difference {c['difference'][0]:+.2f} [{c['difference'][1]:+.2f}, {c['difference'][2]:+.2f}] "
                  f"(sites {c['sites_after']} and {c['sites_before']})")
        rem = cp.answers(conv, folder / "runs" / model, "metadata")
        if rem is not None:
            r = scores(rem)
            entry["removed"] = boot_mean([r[u] for u in items])
            entry["vs_removed"] = paired(r, s, items)
        out["models"][model] = entry
        print(f"{model:18s} CRPS {entry['score'][0]:.3f} [{entry['score'][1]:.3f}, {entry['score'][2]:.3f}]  "
              f"skill {entry['skill']:.2f} (retrospective {(entry['retrospective'] or {}).get('skill')})  "
              f"vs baseline {entry['vs_baseline']['verdict']} ({entry['vs_baseline']['diff']:+.3f} "
              f"[{entry['vs_baseline']['lo']:+.3f}, {entry['vs_baseline']['hi']:+.3f}])"
              + (f"  removed {entry['removed'][0]:.3f} ({entry['vs_removed']['verdict']})" if "removed" in entry else ""))
    print(f"baseline {out['baseline'][0]:.3f}  units {len(items)}")
    (X / "prospective.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
