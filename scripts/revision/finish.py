"""Continue each lane under its existing lock, then rebuild the tables."""
import argparse
from collections import Counter
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import campaign as run
from campaign import rb, ROOT, REPO, TASKS, check
HERE=Path(__file__).resolve().parent
STATUS=ROOT/'complete.status'


def supplement():
    panel={job['model'] for job in rb.load_json(ROOT/'schedule.json')}
    pre={row['task']:row for row in rb.load_json(ROOT/'preflight.json')['verified']}
    jobs=[]
    with (REPO/'data/scores.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            t,m=row['test'],row['model']
            if t not in TASKS or m in panel:continue
            check(row['condition']=='record','unexpected control')
            jobs.append(dict(task=t,model=m,client=rb.MODELS[m],status='scheduled',views=['record'],
                             calls=pre[t]['units'],prompts_sha256=pre[t]['prompts_sha256']))
    check(len({(j['task'],j['model']) for j in jobs})==len(jobs)==28,'unexpected supplement')
    return jobs


def note(text):
    print(rb.utcnow(),text,flush=True)
    rb.atomic_write(STATUS,(rb.utcnow()+' '+text+'\n').encode())


def probe(j,lane):
    model=j['model']
    path=ROOT/'checks'/(model+'.json')
    path.parent.mkdir(exist_ok=True)
    if path.exists() and rb.load_json(path)['passed']:
        return True
    while run.guard(j['client']):
        time.sleep(300)
    result=[]
    cancel=threading.Event()
    for name,prompt in rb.PROBES:
        row=dict(prompt=prompt,task_id='probe',version='0',view='record',item_id=name)
        answer=rb.invoke(model,rb.model_command(model),row,cancel)
        reason,passed=rb.probe_verdict(name,answer)
        result.append(dict(test=name,verdict=reason,passed=passed))
        if not passed:break
    passed=all(r['passed'] for r in result)
    rb.atomic_write(path,rb.json_bytes(dict(model=model,passed=passed,results=result)))
    return passed


def extend(lane):
    prefix='extension-'+lane
    run.status(prefix,'WAITING '+lane)
    with (ROOT/(lane+'.lock')).open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        failed=set()
        for name in ('schedule.json','supplement.json'):
            for j in rb.load_json(ROOT/name):
                if (j['client']=='claude')!=(lane=='claude') or j['status']=='retired':
                    continue
                if j['model'] in failed: continue
                if run.verified_run(j,ROOT/'conversions'/j['task']): continue
                if name=='supplement.json' and not probe(j,lane):
                    failed.add(j['model'])
                    continue
                if j['client']=='agy':
                    check(rb.load_json(ROOT/'agy_probe.json')['exclude_tool_calls'],'missing Gemini exception')
                success=run.do_job(j,prefix)
                if not success:
                    failed.add(j['model'])
        run.status(prefix,('FAILED '+' '.join(sorted(failed))) if failed else 'DONE')
        return not failed


def child(lane):
    try:
        return 0 if extend(lane) else 75
    except BaseException:
        run.status('extension-'+lane,'FAILED see complete.log')
        raise


def update(experiment,out,final=False):
    import shutil
    import sqlite3
    args=['--experiment',str(experiment),'--output',str(out)]
    jobs=rb.load_json(ROOT/'schedule.json')+rb.load_json(ROOT/'supplement.json')
    completed=sum((ROOT/'conversions'/j['task']/'runs'/j['model']/'revision_score.json').exists() for j in jobs)
    if final or not (out/'data/diagnostic_checks.json').exists() or completed!=getattr(update,'completed',-1):
        subprocess.run([sys.executable,'-B',str(HERE/'diagnostics.py'),'--repo',str(REPO),
                        '--revised',str(ROOT/'conversions'),*args],check=True)
        update.completed=completed
    subprocess.run([sys.executable,'-B',str(HERE/'collect.py'),*args,*(['--require-final'] if final else [])],check=True)
    progress=rb.load_json(out/'data/progress.json')
    note('RUNNING {completed_calls}/{requested_calls} '.format(**progress)+str(progress['jobs']))
    return progress


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--lane',choices=('claude','other'))
    p.add_argument('--plan',action='store_true')
    p.add_argument('--experiment',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.lane:
        return child(a.lane)
    if a.plan:
        jobs=supplement()
        rb.atomic_write(ROOT/'supplement.json',rb.json_bytes(jobs))
        print({client:sum(j['calls'] for j in jobs if j['client']==client) for client in ('claude','codex')})
        return
    with (ROOT/'finish.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(supplement()==rb.load_json(ROOT/'supplement.json'),'supplement changed')
        out=a.output.resolve()
        exp=a.experiment.resolve()
        out.mkdir(parents=True,exist_ok=True)
        for name in ['preflight.json','schedule.json','supplement.json','agy_probe.json']:
            rb.atomic_write(out/name,(ROOT/name).read_bytes())
        subprocess.run([sys.executable,'-B',str(HERE/'specialists.py'),'--repo',str(REPO),'--output',str(out)],check=True)
        procs=[subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--lane',lane])
               for lane in ['claude','other']]
        while any(p.poll() is None for p in procs):
            try:
                update(exp,out)
            except Exception as error:
                note('RUNNING aggregation error '+str(error)[:300])
            for proc in procs:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        pass
                    break
        passed=all(proc.wait()==0 for proc in procs)
        result=update(exp,out,final=passed)
        if passed and result['completed_calls']==result['requested_calls']:
            note('DONE '+str(result['completed_calls'])+' verified')
            return 0
        note('FAILED see progress.csv and checks')
        return 75

if __name__=='__main__':
    try:
        code=main()
    except Exception:
        if '--lane' not in sys.argv: note('FAILED see complete.log')
        raise
    sys.exit(code)
