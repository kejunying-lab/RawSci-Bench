# Empirical reanalysis: climatology ensemble baseline for the NEON post-cutoff water-temperature test.
# Uses only observations dated before (origin - 3 days), same site, day of year within +/-W days, prior years.
import csv,gzip,json,datetime as dt,statistics,random,sys
import os
from pathlib import Path
X=str(Path(os.environ.get("RAWSCI_EXPERIMENT", Path(__file__).resolve().parents[2] / "experiment/exp1")) / "conversions") + "/"
def load_targets(path):
    obs={}
    with gzip.open(path,"rt") as f:
        for r in csv.DictReader(f):
            if r["variable"]!="temperature" or r["observation"] in ("NA",""): continue
            d=dt.date.fromisoformat(r["datetime"][:10]); obs.setdefault(r["site_id"],{})[d]=float(r["observation"])
    return obs
def crps(y,ens):
    n=len(ens); return statistics.fmean((v-y)*2*((y<v)-(i-0.5)/n) for i,v in enumerate(sorted(ens),1))
def run(conv,W=7):
    obs=load_targets(X+conv+"/source/aquatics-targets.csv.gz")
    g=json.load(open(X+conv+"/grading.json"))["units"]
    out={}
    for u,v in g.items():
        site,orig=v["source_id"].split("-",1); o=dt.date.fromisoformat(orig)
        key=[e[0] for e in json.loads(v["target"])]
        last_ok=o-dt.timedelta(days=4)
        so=obs[site]; scores=[]
        nmin=10**9
        for h in range(30):
            day=o+dt.timedelta(days=h)
            ens=[t for d,t in so.items() if d<=last_ok and d.year<day.year and abs((d.replace(year=2000)-day.replace(year=2000)).days)<=W]
            nmin=min(nmin,len(ens))
            if len(ens)<2: scores=None; break
            scores.append(crps(key[h],ens))
        out[u]=(statistics.fmean(scores) if scores else None, nmin)
    return out
def mean_ci(vals,seed=20261129):
    rng=random.Random(seed); n=len(vals)
    b=sorted(statistics.fmean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(2000))
    return statistics.fmean(vals),b[50],b[1949]
for conv in ["w4-neon-prospective"]:
    for W in (7,15):
        r=run(conv,W)
        ok=[u for u,(s,n) in r.items() if s is not None]
        print(conv,"W=",W,"units with climatology:",len(ok),"of",len(r),"min ensemble size",min(n for s,n in r.values()))
        print("  climatology CRPS mean [95%%]: %.3f [%.3f, %.3f]"%mean_ci([r[u][0] for u in ok]))
        json.dump({u:r[u][0] for u in ok},open(f"clim_{conv}_W{W}.json","w"))
