"""Rebuild frozen sensitivities and separate revised results from verified runs only."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3

from campaign import REPO, ROOT, rb, check, verified_run, failed_unit, RETIRED
from paper_suite import FRONTIER
import eval_paper as paper
import metrics
from prepare import TASKS, LENGTH
from diagnostics import HERG, STAR, RXN


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if any(r.get("test", r.get("task")) == STAR for r in rows):
        rows = [dict(r, simulated_source=r.get("test", r.get("task")) == STAR) for r in rows]
    stream = io.StringIO(newline="")
    if rows:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    rb.atomic_write(path, stream.getvalue().encode())


def number(v):
    return None if v in ("", None) else float(v)


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def status(jobs):
    states = []
    for job in jobs:
        run = ROOT / "conversions" / job["task"] / "runs" / job["model"]
        db = run / "predictions.jsonl.checkpoint.sqlite3"
        count = 0
        state = job["status"]
        if db.exists():
            with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=30) as sql:
                count = sql.execute("select count(*) from result").fetchone()[0]
        if (run / "run.json").is_file():
            meta = rb.load_json(run / "run.json")
            check(meta["prompts_sha256"] == job["prompts_sha256"], "stale run")
            state = meta["state"]
            if state == "completed":
                check(verified_run(job, run.parent.parent), "unverified")
                check(count == job["calls"], "incomplete checkpoint")
        states.append({**job, "status": state, "completed_calls": count, "views": ",".join(job["views"])})
    return states


def verify_gaps(job, folder):
    """Accept only fully attempted runs with documented, repeated client failures."""
    directory = folder / "runs" / job["model"]
    check(rb.sha_file(folder / "prompts.jsonl") == job["prompts_sha256"], "changed prompts")
    prompts = [json.loads(x) for x in (folder / "prompts.jsonl").read_bytes().splitlines()]
    grading = rb.load_json(folder / "grading.json")
    meta, rows = rb.read_run(directory, prompts, grading)
    expected = {(v, i) for v in job["views"] for i in grading["units"]}
    check(meta["alias"] == job["model"] and meta["state"] == "failed" and rows.keys() < expected
          and len(expected) == job["calls"], "not a final incomplete run")
    attempts = defaultdict(list)
    db = directory / "predictions.jsonl.checkpoint.sqlite3"
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as sql:
        for idx, payload in sql.execute("select idx,row_json from attempt order by number"):
            r = json.loads(payload)
            key = r["view"], r["item_id"]
            q = prompts[idx]
            check(key in expected and (q["view"], q["item_id"]) == key
                  and r["model"] == job["model"] and r["prompt_sha256"] == rb.sha_bytes(q["prompt"].encode()),
                  "wrong checkpoint identity")
            attempts[key].append(r)
        saved = [json.loads(x) for x, in sql.execute("select row_json from result order by idx")]
    check(rb.sha_bytes(rb.jsonl_bytes(saved)) == meta["predictions_sha256"], "changed results")
    check(sum(map(len, attempts.values())) == meta["attempts"], "attempt count")
    gaps = []
    for v, i in sorted(expected - rows.keys()):
        tried = attempts[v, i]
        reasons = [failed_unit(r) for r in tried]
        check(len(tried) >= 3 and all(reasons), f"{directory} needs follow-up on {v}/{i}")
        gaps.append(dict(test=job["task"], model=job["model"], view=v, item_id=i, attempts=len(tried),
                         reasons="|".join(reasons), simulated_source=job["task"] == STAR,
                         prompt_sha256=tried[-1]["prompt_sha256"]))
    return (meta, rows, grading), gaps


def summarize(standing):
    best = {}
    for r in sorted(
        standing, key=lambda r: (r.get("standing_eligible") is False, FRONTIER.index(r["model"]))
    ):
        if not r["n_published"]:
            continue
        name = r["test"]
        if (
            name not in best
            or (
                (number(r["score"]) - number(best[name]["score"])) * (1 if r["direction"] == "higher" else -1)
            )
            > 0
        ):
            best[name] = r
    rows = list(best.values())
    n = lambda k: sum(float(r[k]) >= 0.5 for r in rows if r[k] is not None)
    return dict(
        lists=len(rows),
        every=sum(r["share"] == 1 for r in rows),
        half=n("share"),
        any=sum(r["share"] > 0 for r in rows),
        matches=sum(r["n_outranked"] for r in rows),
        total=sum(r["n_published"] for r in rows),
        intervals=sum(r["share_lo"] is not None for r in rows),
        lower_half=n("share_lo"),
        upper_half=n("share_hi"),
        by_channel={
            kind: dict(
                half=sum(r["share"] >= 0.5 for r in rows if r["channel_class"] == kind),
                total=sum(r["channel_class"] == kind for r in rows),
            )
            for kind in ["sparse", "dense"]
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--require-final", action="store_true")
    mode.add_argument("--report-gaps", action="store_true",
                      help="Allow documented client failures and score only complete conditions.")
    a = p.parse_args()
    exp = a.experiment.resolve()
    output = a.output.resolve()
    check(output != exp and exp not in output.parents, "cannot edit archive")
    dest = output / "data"
    dest.mkdir(parents=True, exist_ok=True)
    jobs = rb.load_json(ROOT / "schedule.json")
    if (ROOT / "supplement.json").is_file():
        jobs += rb.load_json(ROOT / "supplement.json")
    states = status(jobs)
    partial, gaps = {}, []
    if a.report_gaps:
        for j, state in zip(jobs, states, strict=True):
            if state["status"] in ("completed", "retired"):
                continue
            verified, misses = verify_gaps(j, ROOT / "conversions" / j["task"])
            partial[j["task"], j["model"]] = verified
            gaps.extend(misses)
            state["status"] = "incomplete"
    write(dest / "missing_responses.csv", gaps)
    write(dest / "progress.csv", states)
    totals = dict(
        completed_calls=sum(z["completed_calls"] for z in states),
        requested_calls=sum(z["calls"] for z in states if z["status"] != "retired"),
        retired_calls=sum(z["calls"] for z in states if z["status"] == "retired"),
        jobs=Counter(z["status"] for z in states),
        updated=rb.utcnow(),
    )
    totals["missing_calls"] = totals["requested_calls"] - totals["completed_calls"]
    if a.report_gaps:
        check(totals["missing_calls"] == len(gaps), "unexplained missing calls")
    print(totals, flush=True)
    rb.atomic_write(dest / "progress.json", rb.json_bytes(totals))
    old = read(REPO / "data/standing.csv")
    cohort = {(r["test"], r["model"]): r for r in old}
    tests = {r["test"]: r for r in read(REPO / "data/tests.csv")}
    original = read(REPO / "data/scores.csv")
    origin = exp / "conversions"
    analysis = module(exp / "analyze.py")
    pairs = module(exp / "compare_pairs.py")
    pairs.rb = rb
    os.environ["RAWBENCH_WORK"] = str(ROOT)
    speciality = defaultdict(list)
    for r in read(output / "benchmarks/specialists/published_specialists.csv"):
        if r["test"] in tests and r["included"] == "True":
            speciality[r["test"]].append(float(r["score"]))
    check(len(speciality) == 56 and sum(map(len, speciality.values())) == 1268, "wrong comparison list")

    @lru_cache(None)
    def context(folder):
        card = rb.load_json(folder / "card.json")
        grading = rb.load_json(folder / "grading.json")
        prompts = [json.loads(line) for line in (folder / "prompts.jsonl").read_bytes().splitlines()]
        return dict(folder=folder, card=card, grading=grading, units=grading["units"], prompts=prompts)

    @lru_cache(None)
    def recorded(t, m):
        c = context(origin / t)
        return rb.read_run(c["folder"] / "runs" / m, c["prompts"], c["grading"])

    def validity(c, rows, v):
        if c["card"]["id"] not in LENGTH:
            return {}
        group = {i: r for (view, i), r in rows.items() if view == v and not r.get("rejected")}
        parsed, _ = rb.scoring_answers(c["card"], c["units"], group)
        return metrics.sequence_validity(c["card"], c["units"], parsed)

    def ranked(r):
        t, m = r["test"], r["model"]
        d = tests[t]["direction"]
        bounds = metrics.effective_interval(*(number(r[k]) for k in ("lo", "hi", "exact_lo", "exact_hi")))
        s = paper.standing(number(r["score"]), bounds, speciality[t], d)
        if r.get("standing_eligible") is False and s["n_published"]:
            s.update(
                n_outranked=0,
                share=0.0,
                standing="no valid sequence",
                share_lo=0.0 if bounds[0] is not None else None,
                share_hi=0.0 if bounds[1] is not None else None,
            )
        return {
            **r,
            **s,
            "effective_lo": bounds[0],
            "effective_hi": bounds[1],
            "direction": d,
            **{k: cohort[t, m][k] for k in ("channel_class", "regime")},
        }

    floors = {}
    for t, d in tests.items():
        card = rb.load_json(origin / t / "card.json")
        floor = card["bars"].get("floor") or {}
        if (floor.get("answers") or {}).get("strategy") == "shuffled_key":
            c = context(origin / t)
            refs = metrics.corrected_bars(card, c["units"], rb, analysis.bars(card, origin / t))
            floors[t] = refs
            d.update(floor=refs[2], floor_method="expectation over uniform permutations")
        if t in (RXN, "w6-eternabench"):
            d["floor_method"] = "input-dependent: " + floor["kind"]
        if t == "w8-casmi-2016-cat1-resumed":
            d.update(
                specialist="", specialist_name="", specialist_locator="",
                comparator_type="different protocol", comparability="different protocol"
            )
    check(len(floors) == 3, "missing permutation benchmarks")
    write(dest / "tests.csv", list(tests.values()))
    replay = []
    sequence = []
    for src in original:
        r = dict(src, origin="archived", simulated_source=src["test"] == STAR)
        t, m = r["test"], r["model"]
        v = "metadata" if r["condition"] == "record removed" else "record"
        if t in LENGTH:
            c = context(origin / t)
            x = validity(c, recorded(t, m)[1], v)
            r.update(x)
            sequence.append({k: r[k] for k in ("test", "model", "condition", *x)})
        if t in floors:
            val = dict(
                value=number(r["score"]), interval=[number(r["lo"]), number(r["hi"])], units=int(r["units"])
            )
            adjusted = analysis.measures(val, *floors[t])
            check(adjusted is not None, t)
            for k in ["skill", "position", "above_floor"]:
                r[k] = adjusted[k]
            r["origin"] = "archived_recomputed_floor"
        if t == "w8-casmi-2016-cat1-resumed":
            r["position"] = None
        replay.append(r)
    write(dest / "archived_sequence_validity.csv", sequence)
    write(dest / "archived_scores.csv", replay)
    sensitivity = [
        ranked(r) for r in replay if (r["test"], r["model"]) in cohort and r["condition"] == "record"
    ]
    check(len(sensitivity) == 469, "frozen coverage")
    write(dest / "archived_standing.csv", sensitivity)
    summary = dict(summarize(sensitivity), simulated_tests=[STAR])
    check((summary["lists"], summary["matches"], summary["half"]) == (56, 596, 23), summary)
    rb.atomic_write(dest / "archived_summary.json", rb.json_bytes(summary))
    print("archived", summary, flush=True)

    # hERG uses the identical questions. Keep all 40 in the official analysis
    # and replay both conditions on the same 38 nonconflicting units.
    base = context(origin / HERG)
    keys = {i: v for i, v in base["units"].items() if v["source_id"] not in ("herg_0065", "herg_0071")}
    check(len(keys) == 38, "unexpected hERG sample")
    excluded = []
    for t, m in cohort:
        if t != HERG:
            continue
        meta, rows = recorded(t, m)
        rows = {k: r for k, r in rows.items() if k[1] in keys}
        results = rb.score_run(base["card"], keys, meta, rows, base["folder"])
        for v, arm in results["views"].items():
            if arm["answered"] or arm.get("rejected"):
                excluded.append(
                    dict(
                        test=t,
                        model=m,
                        view=v,
                        protocol="archived_excluding_conflicts",
                        **analysis.measures(arm, *analysis.bars(base["card"], base["folder"])),
                    )
                )
    write(dest / "herg_excluding_conflicts.csv", excluded)

    # Pair bootstraps can be expensive for pooled scorers. Reuse them only
    # while both prediction files, the rejection decisions and scorer match.
    cache = ROOT / "pair_cache"
    cache.mkdir(exist_ok=True)
    fresh = []
    digests = {}
    arms = {}
    unscored = []
    for j in jobs:
        t, m = j["task"], j["model"]
        if j["status"] == "retired":
            continue
        folder = ROOT / "conversions" / t
        verified = partial.get((t, m)) or verified_run(j, folder)
        if not verified:
            continue
        meta, rows, g = verified
        complete = {v for v in j["views"] if all((v, i) in rows for i in g["units"])}
        for v in sorted(set(j["views"]) - complete):
            unscored.append(dict(test=t, model=m, view=v, reason="incomplete condition"))
        if not complete:
            continue
        if (t, m) in partial:
            rows = {k: r for k, r in rows.items() if k[0] in complete}
        c = context(folder)
        card = c["card"]
        refs = analysis.bars(card, folder)
        cached = folder / "runs" / m / "revision_score.json"
        sc = rb.load_json(cached) if cached.exists() and (t, m) not in partial else rb.score_run(card, g["units"], meta, rows, folder)
        check(
            sc["predictions_sha256"] == meta["predictions_sha256"]
            and sc["run_fingerprint"] == meta["fingerprint"],
            str(cached),
        )
        for v in j["views"]:
            if v not in complete:
                continue
            cond = (
                "record with 8 examples"
                if t.endswith("-k8")
                else ("record" if v == "record" else "record removed")
            )
            est = analysis.measures(
                sc["views"][v], *refs, metric_name=card["metric"].get("name", card["metric"]["id"])
            )
            if not est:
                unscored.append(dict(test=t, model=m, view=v, reason="no defined estimate"))
                continue
            fresh.append(
                dict(
                    test=t.removesuffix("-k8"),
                    condition=cond,
                    model=m,
                    origin="new_response",
                    prompts_sha256=j["prompts_sha256"],
                    predictions_sha256=meta["predictions_sha256"],
                    simulated_source=t == STAR,
                    **est,
                    **validity(c, rows, v),
                )
            )
            group = {i: r for (view, i), r in rows.items() if view == v}
            digests[t, m, v] = [
                meta["predictions_sha256"],
                meta["prompts_sha256"],
                v,
                sorted(i for i, r in group.items() if r.get("rejected") or r.get("excluded")),
            ]
            arms[t, m, v] = paper.accepted(card, g["units"], rows, v)
    write(dest / "undefined_estimates.csv", unscored)
    write(dest / "new_scores.csv", fresh)
    fresh_rank = [
        ranked(r) for r in fresh if r["condition"] == "record" and (r["test"], r["model"]) in cohort
    ]
    write(dest / "new_standing.csv", fresh_rank)
    ready = False
    for tier in ("main", "all"):
        considered = [
            j for j in states if (j["task"].removesuffix("-k8"), j["model"]) in cohort or tier == "all"
        ]
        if any(j["status"] not in ("completed", "retired", "incomplete") for j in considered):
            continue
        if tier == "main":
            ready = True
            full = [r for r in sensitivity if r["test"] not in TASKS] + fresh_rank
            check(len(full) == len({(r["test"], r["model"]) for r in full}), "duplicate record results")
            check({r["test"] for r in full} == set(tests), "missing benchmarks")
            write(dest / "standing.csv", full)
            eligible = {m for _, m in cohort} - {RETIRED}
            shared = {t for t in tests if eligible <= {r["model"] for r in full if r["test"] == t}}
            panel = [r for r in full if r["test"] in shared and r["model"] in eligible]
            check(len(panel) == len(eligible) * len(shared), "unequal common panel")
            write(dest / "common_standing.csv", panel)
            for name, rows, scope in (("summary", full, "available complete conditions"),
                                      ("common_summary", panel, "common active models")):
                info = dict(summarize(rows), scope=scope, rows=len(rows),
                            missing_responses=totals["missing_calls"], retired_responses=totals["retired_calls"],
                            models=sorted({r["model"] for r in rows}),
                            tasks=len({r["test"] for r in rows}),
                            excluded_tests=sorted(set(tests) - {r["test"] for r in rows}),
                            simulated_tests=[STAR] if any(r["test"] == STAR for r in rows) else [])
                rb.atomic_write(dest / (name + ".json"), rb.json_bytes(info))
        elif (ROOT / "supplement.json").exists():
            write(dest / "scores.csv", [r for r in replay if r["test"] not in TASKS] + fresh)
    @lru_cache(None)
    def matched_specialist(t):
        c = context(ROOT / "conversions" / t)
        folder, card, units = c["folder"], c["card"], c["units"]
        ref = card["bars"]["specialist"]
        column = ref["predictions_column"]
        with (folder / "records.csv").open(encoding="utf-8-sig", newline="") as stream:
            records = {r["id"]: r[column] for r in csv.DictReader(stream)}
        predictions = {
            uid: rb.decode_prediction_cell(records[x["source_id"]], card, x)
            for uid, x in units.items()
        }
        sample = rb.measured_bar(folder, card, units, rb.stored_keys(card, units), predictions)
        return ref, predictions, sample

    # Re-evaluate the same specialist predictions on each revised set of
    # questions. Declines are imputed only in the single-arm point estimate.
    matched = []
    skipped = []
    points = {(r["test"], r["model"]): r["score"] for r in fresh if r["condition"] == "record"}
    archived_pairs = read(REPO / "data/paired_specialist.csv")
    for row in archived_pairs:
        t, m = row["test"], row["model"]
        if t not in TASKS or (t, m) not in points:
            continue
        ref, predictions, sample = matched_specialist(t)
        check(ref["name"] == row["specialist"] and float(row["published_full_split"]) == ref["score"]
              and round(sample, 4) == float(row["specialist_on_sample"]), t + " changed specialist")
        c = context(ROOT / "conversions" / t)
        key = (t, m, "record")
        result = None
        if predictions.keys() & arms[key].keys():
            deps = [Path(rb.__file__), Path(pairs.__file__), Path(paper.__file__),
                    REPO / "scripts/analysis/paper_parser.py", c["folder"] / "card.json",
                    c["folder"] / "grading.json", c["folder"] / "scorer.py"]
            digest = rb.sha_bytes(rb.json_bytes(
                ["matched", digests[key], rb.sha_file(c["folder"] / "records.csv")] + [rb.sha_file(f) for f in deps if f.exists()]
            ))
            memo = cache / (digest + ".json")
            if not memo.exists():
                rb.atomic_write(memo, rb.json_bytes(pairs.difference(c, predictions, arms[key])))
            result = rb.load_json(memo)
        if not result:
            skipped.append(dict(test=t, model=m, reason="no defined paired estimate"))
            continue
        matched.append(dict(
            row, specialist_on_sample=round(sample, 4), model_on_sample=round(points[t, m], 4),
            model_minus_spec_better_pos=round(result["diff"], 4),
            lo=round(result["lo"], 4) if result["lo"] is not None else None,
            hi=round(result["hi"], 4) if result["hi"] is not None else None,
            units=result["units"], verdict=result["verdict"],
        ))
    write(dest / "new_paired_specialist.csv", matched)
    write(dest / "undefined_paired_specialist.csv", skipped)
    pair_rows = []
    for old_pair in read(REPO / "data/pairs_strict.csv"):
        t, m, k = old_pair["test"], old_pair["pair"], old_pair["comparison"]
        if t not in TASKS:
            continue
        if k == "generation":
            older, newer = m.split(" -> ")
            a1, a2 = (t, older, "record"), (t, newer, "record")
        elif k == "examples":
            a1, a2 = (t, m, "record"), (t + "-k8", m, "record")
        else:
            a1, a2 = (t, m, "metadata"), (t, m, "record")
        if not (arms.get(a1) and arms.get(a2) and arms[a1].keys() & arms[a2].keys()):
            continue
        c = context(ROOT / "conversions" / t)
        if k == "examples":
            check(c["units"] == context(ROOT / "conversions" / (t + "-k8"))["units"], "example key order")
        dependencies = [
            Path(rb.__file__),
            Path(pairs.__file__),
            Path(paper.__file__),
            REPO / "scripts/analysis/paper_parser.py",
            c["folder"] / "card.json",
            c["folder"] / "grading.json",
            c["folder"] / "scorer.py",
        ]
        signature = rb.sha_bytes(
            rb.json_bytes([digests[a1], digests[a2]] + [rb.sha_file(p) for p in dependencies if p.exists()])
        )
        memo = cache / (signature + ".json")
        if not memo.is_file():
            rb.atomic_write(memo, rb.json_bytes(pairs.difference(c, arms[a1], arms[a2])))
        result = rb.load_json(memo)
        if result:
            pair_rows.append(
                dict(
                    test=t,
                    comparison=k,
                    pair=m,
                    removed_from="R2" if k == "record" else "",
                    diff_better_positive=result.pop("diff"),
                    **result,
                )
            )
    write(dest / "new_pairs_strict.csv", pair_rows)
    if ready:
        all_pairs = [x for x in read(REPO / "data/pairs_strict.csv") if x["test"] not in TASKS] + pair_rows
        write(dest / "pairs_strict.csv", all_pairs)
        write(dest / "paired_specialist.csv", [r for r in archived_pairs if r["test"] not in TASKS] + matched)
        eligible = [
            r
            for r in all_pairs
            if r["comparison"] == "record" and r["verdict"] in ("better", "no difference", "worse")
        ]
        invalid = {(r["test"], r["model"]) for r in fresh if r.get("standing_eligible") is False}
        abridged = [r for r in eligible if (r["test"], r["pair"]) not in invalid]
        rb.atomic_write(
            dest / "record_control_summary.json",
            rb.json_bytes(
                {
                    key: dict(pairs=len(rows), verdicts=dict(Counter(x["verdict"] for x in rows)))
                    for key, rows in [("native", eligible), ("exclude_zero_valid_sequences", abridged)]
                }
            ),
        )
    if a.require_final or a.report_gaps:
        allowed = {"retired", "completed"} | ({"incomplete"} if a.report_gaps else set())
        check(all(j["status"] in allowed for j in states), "unresolved jobs")
        check(
            len(fresh) + len(unscored) == sum(len(j["views"]) for j in jobs if j["status"] != "retired"),
            "revised arm count",
        )
        expected_pairs = sum(r["test"] in TASKS and (r["test"], r["model"]) in points for r in archived_pairs)
        check(len(matched) + len(skipped) == expected_pairs, "incomplete revised specialist comparisons")
        check((dest / "standing.csv").is_file() and (dest / "scores.csv").is_file(), "incomplete campaign")


if __name__ == "__main__":
    main()
