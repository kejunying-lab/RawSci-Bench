#!/usr/bin/env python3
"""Experiment 1: zero-shot runs under the corrected runner, across model generations.

Runs each (conversion, model, views) job listed by jobs() with the frozen tool in
exp1/tool, one model at a time per client group, groups in parallel. Finished runs
are skipped, so the script resumes. A group that reports a quota or login stop is
parked. Extra job files exp1/jobs_*.json ([[conversion, model, [views]], ...]) are
picked up while it runs; it stops when exp1/DONE exists and nothing is left, or
when exp1/STOP exists.
"""
import json, os, subprocess, sys, threading, time
from pathlib import Path

X = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1"))
os.environ["RAWBENCH_WORK"] = str(X.parent)
RB = Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py"
OLD = ["ecg200", "llm4mat-mp-fepa", "longebench-nhanes-mortality", "matbench-bulk-modulus", "matbench-discovery-stability",
       "genomic-benchmarks-mouse-enhancers", "care-enzyme-class", "chemllmbench-iupac", "g3-w2-hint-phase-i",
       "g4-german-covid-nowcast", "monash-m1-yearly"]
NEW_TEXT = ["w3-archiveii", "w3-bh-hte-ood", "w3-massspecgym", "w3-neon-aquatics", "w3-stargazer-easy",
            "w4-tu-next-residue"]
IMAGES = ["w3-micro-bench", "w3-pathmnist", "w3-geo-bench-bigearthnet"]
LONG = ["w3-longevity-dnam"]
GROUPS = {  # client group -> (models newest first then oldest, parallel calls)
    "claude": (["claude-opus-5-5", "claude-opus-4-5", "claude-opus-5"], 6),
    "codex": (["gpt-6.2-sol", "gpt-5.6-sol", "gpt-6-sol"], 6),
    "agy": (["gemini-4-neon"], 8),
}
NEWEST = {"claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"}
LOG = X / "run_exp.log"
lock = threading.Lock()
parked = {}


def log(msg):
    with lock:
        with LOG.open("a") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def jobs(group):
    """Newest model's zero-shot first, then the job files (worked examples), then the older generations."""
    out = []
    models = GROUPS[group][0]
    extra = [(c, m, v) for f in sorted(X.glob("jobs_*.json")) for c, m, v in json.loads(f.read_text()) if m in models]
    if os.environ.get("EXTRA_FIRST") == "1":  # job files (worked examples) before everything else
        out, extra = extra, []
    for m in models:
        if m not in NEWEST and extra:
            out += extra
            extra = []
        for cid in OLD:  # the newest models also take the record-removed view under this runner
            out.append((cid, m, ["record", "metadata"] if m in NEWEST else ["record"]))
        for cid in NEW_TEXT:  # no earlier run exists for these, so the newest models also take the record-removed view
            out.append((cid, m, ["record", "metadata"] if m in NEWEST else ["record"]))
        if m in NEWEST:
            out += [(cid, m, ["record"]) for cid in LONG]
            if group != "agy":  # agy has no way to attach an image
                out += [(cid, m, ["record"]) for cid in IMAGES]
    return out + extra


def done(conv, model, views):
    r = conv / "runs" / model / "run.json"
    if not r.exists():
        return False
    d = json.loads(r.read_text())
    return d.get("state") == "completed" and d.get("last_limit") is None and set(views) <= set(d.get("last_views") or [])


MAX_TRIES = 3  # a job that stays incomplete after three passes (e.g. one unit always times out) is left for later


def work(group):
    workers = GROUPS[group][1]
    tries = {}
    while not (X / "STOP").exists():
        todo = [(c, m, v) for c, m, v in jobs(group) if not done(X / "conversions" / c, m, v)]
        skip = set(filter(None, os.environ.get("SKIP", "").split(",")))  # conversion/model pairs already given up
        todo = [j for j in todo if tries.get((j[0], j[1]), 0) < MAX_TRIES and f"{j[0]}/{j[1]}" not in skip]
        if not todo:
            if (X / "DONE").exists():
                left = [f"{c}/{m}" for (c, m), n in tries.items() if n >= MAX_TRIES and not done(X / "conversions" / c, m, ["record"])]
                log(f"{group} stopping; incomplete after {MAX_TRIES} passes: {left}")
                return
            time.sleep(30)
            continue
        cid, m, views = todo[0]
        tries[(cid, m)] = tries.get((cid, m), 0) + 1
        conv = X / "conversions" / cid
        t0 = time.time()
        p = subprocess.run([sys.executable, str(RB), "run", str(conv), "--model", m, "--views", ",".join(views), "--workers", str(workers)],
                           capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
        log(f"{group} {cid} {m} {'+'.join(views)} exit={p.returncode} {time.time() - t0:.0f}s {tail[0][:160]}")
        subprocess.run([sys.executable, str(RB), "score", str(conv)], capture_output=True, text=True)
        if not done(conv, m, views):
            r = conv / "runs" / m / "run.json"
            state = json.loads(r.read_text()).get("state", "") if r.exists() else ""
            if state == "paused":
                parked[group] = f"{m} paused on {cid}: {tail[0][:200]}"
                log(f"{group} PARKED {parked[group]}")
                return
            time.sleep(20)


only = os.environ.get("RUN_GROUPS")  # e.g. RUN_GROUPS=claude to restart one parked group
if os.environ.get("RUN_WORKERS"):  # e.g. RUN_WORKERS=claude=3,agy=4
    set_to = dict(pair.split("=") for pair in os.environ["RUN_WORKERS"].split(","))
    GROUPS = {g: (models, int(set_to.get(g, n))) for g, (models, n) in GROUPS.items()}
threads = [threading.Thread(target=work, args=(g,)) for g in GROUPS if not only or g in only.split(",")]
for t in threads:
    t.start()
for t in threads:
    t.join()
log("finished; parked=" + json.dumps(parked))
print("finished", json.dumps(parked))
