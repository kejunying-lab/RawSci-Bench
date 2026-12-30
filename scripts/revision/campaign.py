"""Run corrected prompts through the subscription clients with resumable checkpoints."""
import argparse
from collections import Counter
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from prepare import TASKS, check

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'rawbench'),str(REPO/'scripts/analysis')]
import rawbench as rb
import paper_parser
paper_parser.install(vars(rb))
ROOT = rb.WORK_ROOT
RETIRED = 'gemini-3.8-flash'


def inventory():
    pre = rb.load_json(ROOT/'preflight.json')
    verified = {x['task']:x for x in pre['verified']}
    check(not pre['errors'] and set(verified)==set(TASKS),'incomplete preflight')
    with (REPO/'data/standing.csv').open() as f:
        frontier = {(r['test'],r['model']) for r in csv.DictReader(f)}
    jobs = {}
    with (REPO/'data/scores.csv').open() as f:
        for row in csv.DictReader(f):
            model, name = row['model'],row['test']
            if (name,model) not in frontier:
                continue
            if row['condition']=='record with 8 examples':
                name += '-k8'
            if name not in TASKS:
                continue
            check(row['condition'] in ('record','record removed','record with 8 examples'),row)
            spec = jobs.setdefault((name,model),dict(task=name,model=model,client=rb.MODELS[model],
                       status='retired' if model==RETIRED else 'scheduled',views=[],calls=0,
                       prompts_sha256=verified[name]['prompts_sha256']))
            view = 'metadata' if row['condition']=='record removed' else 'record'
            check(view not in spec['views'], row)
            spec['views'].append(view)
            spec['calls'] += verified[name]['units']
    order = ['gpt-6.3-astra','claude-opus-5-5','gemini-4-neon','gpt-6.2-sol',
             'claude-fable-5-2','gemini-4-hydrogen','gpt-6.2-astra',RETIRED]
    return sorted(jobs.values(),key=lambda j:(TASKS.index(j['task']),order.index(j['model'])))


def status(lane, message):
    now = rb.utcnow()
    print(now, lane, message,flush=True)
    rb.atomic_write(ROOT/(lane+'.status'),(now+' '+message+'\n').encode())


def guard(lane):
    output = subprocess.check_output(['memory_pressure'],text=True,timeout=30)
    free = int(re.search(r'free percentage:\s*(\d+)%',output)[1])
    if free < 60:
        return f'memory free {free}%'
    if lane=='claude':
        output = subprocess.check_output(['cswap','list'],text=True,timeout=90)
        active = re.search(r'\(active\)[^\n]*\n((?:[ \t]+[^\n]+\n?)+)',output)
        used = [int(p) for p in re.findall(r'(\d+)%',active[1])] if active else []
        if not used or max(used)>=90:
            return 'Claude usage unavailable or >=90%'
    return None


def verified_run(job, folder):
    directory = folder/'runs'/job['model']
    path = directory/'run.json'
    if not path.exists() or rb.load_json(path)['state'] != 'completed':
        return False
    check(rb.sha_file(folder/'prompts.jsonl')==job['prompts_sha256'],'changed prompt file')
    prompts = [json.loads(x) for x in (folder/'prompts.jsonl').read_bytes().splitlines()]
    grading = rb.load_json(folder/'grading.json')
    meta, rows = rb.read_run(directory,prompts,grading)
    expected = {(v,i) for v in job['views'] for i in grading['units']}
    check(rows.keys()==expected and len(rows)==job['calls'] and meta['alias']==job['model'],
          f'{directory} incomplete')
    return meta, rows, grading


def is_output_limit(row):
    return (row.get('model', '').startswith('claude-')
            and row.get('error') == 'claude exited with status 1'
            and int((row.get('usage') or {}).get('output_tokens') or 0) >= 256000
            and not row.get('tool_use')
            and row.get('served_models')
            and all(rb.served_model_matches(row['model'], name) for name in row['served_models']))


def failed_unit(row):
    if is_output_limit(row):
        return "OUTPUT_LIMIT"
    if (row.get("error") or "").startswith("Claude served ") and not row.get("tool_use"):
        return "WRONG_MODEL"
    return None


def do_job(job,lane):
    folder = ROOT/'conversions'/job['task']
    if verified_run(job,folder):
        return True
    check(rb.sha_file(folder/'prompts.jsonl')==job['prompts_sha256'],'prompt hash mismatch')
    tag = job['task']+' '+job['model']
    status(lane,'RUNNING '+tag)
    base = rb.invoke
    last = 0
    def guarded(alias,command,row,cancel,**kw):
        nonlocal last
        while time.monotonic()-last > 180 or not last:
            reason = guard(job['client'])
            if reason is None:
                last = time.monotonic()
                break
            status(lane,'WAITING '+tag+' '+reason)
            time.sleep(300)
        reply = base(alias,command,row,cancel,**kw)
        if reply['error'] and not reply['pause']:
            # Preserve the failed attempt without stopping later questions or
            # creating a result. The caller must retry or report the gap.
            if failed_unit(reply):
                status(lane, failed_unit(reply)+' '+tag+' '+row['view']+' '+row['item_id'])
            else:
                reply['pause'] = 'client error'
        status(lane,'RUNNING '+tag+' '+row['view']+' '+row['item_id'])
        return reply
    rb.invoke = guarded
    try:
        code = rb.run_model(folder,job['model'],job['views'],1,None)
    finally:
        rb.invoke = base
    if code:
        return False
    result = verified_run(job,folder)
    check(result,'missing completion')
    meta,rows,grading = result
    score = rb.score_run(rb.load_json(folder/'card.json'),grading['units'],meta,rows,folder)
    rb.atomic_write(folder/'runs'/job['model']/'revision_score.json',rb.json_bytes(score))
    status(lane,'VERIFIED '+tag+' '+str(job['calls']))
    return True


def main():
    p=argparse.ArgumentParser()
    p.add_argument('lane',choices=['plan','claude','other','codex','agy'])
    lane=p.parse_args().lane
    jobs=inventory()
    path=ROOT/'schedule.json'
    if lane=='plan':
        rb.atomic_write(path,rb.json_bytes(jobs))
        print(Counter({name:sum(j['calls'] for j in jobs if j['client']==name and j['status']=='scheduled')
                       for name in ['claude','codex','agy']}))
        print(len(jobs),sum(j['calls'] for j in jobs if j['status']=='retired'),'retired calls')
        return
    check(jobs==rb.load_json(path),'schedule mismatch')
    clients = ['codex','agy'] if lane=='other' else [lane]
    jobs = [j for j in jobs if j['client'] in clients and j['status']=='scheduled']
    with (ROOT/('claude.lock' if lane=='claude' else 'other.lock')).open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            blocked=set()
            for job in jobs:
                if job['model'] in blocked:
                    continue
                if job['client']=='agy' and not (ROOT/'agy_probe.json').is_file():
                    blocked.add(job['model'])
                    continue
                if not do_job(job,lane):
                    blocked.add(job['model'])
            if blocked:
                status(lane,'FAILED paused models '+' '.join(sorted(blocked)))
                return 75
            check(all(verified_run(j,ROOT/'conversions'/j['task']) for j in jobs),'missing run')
            status(lane,'DONE '+str(sum(j['calls'] for j in jobs))+' verified')
        except BaseException:
            status(lane,'FAILED see log')
            raise


if __name__ == '__main__':
    sys.exit(main())
