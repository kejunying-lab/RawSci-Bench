#!/usr/bin/env python3
"""Run models across the clean v2 51+2 raw-data manifest (skipping completed runs and agy image tests)."""
import json, os, subprocess, sys, time
from pathlib import Path

EXP = (Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1")))
MANIFEST = json.loads((EXP / "kept_v2_manifest.json").read_text())
ALL_53 = MANIFEST["main_51"] + MANIFEST["post_cutoff_2"]
RB = str(Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py")


def has_images(conv_dir: Path) -> bool:
    card = json.loads((conv_dir / "card.json").read_text())
    return any(o.get("kind") in ("image", "image_file", "file") for o in card.get("observations", []))


def is_done(conv_dir: Path, model: str, views: str) -> bool:
    rj = conv_dir / "runs" / model / "run.json"
    if not rj.is_file():
        return False
    try:
        d = json.loads(rj.read_text())
        if d.get("state") != "completed":
            return False
        want = set(views.split(","))
        have_views = set(d.get("last_views") or [])
        need_n = 40 if len(want) == 1 else 80
        # Allow n=20/32 benchmarks (stargazer=20, moleculeace=32)
        card = json.loads((conv_dir / "card.json").read_text())
        samp = card["split"].get("sample", 40)
        min_ans = samp * len(want)
        return want <= have_views and (d.get("counts") or {}).get("answered", 0) >= min_ans
    except Exception:
        return False


def main():
    args = sys.argv[1:]
    workers = "6"
    views = "record"
    models = []
    for a in args:
        if a.startswith("--workers="):
            workers = a.split("=", 1)[1]
        elif a.startswith("--views="):
            views = a.split("=", 1)[1]
        else:
            models.append(a)
    env = dict(os.environ)
    env["RAWBENCH_WORK"] = str(EXP.parent)
    env["RAWBENCH_DIRECT_TIMEOUT"] = os.environ.get("RAWBENCH_DIRECT_TIMEOUT", "450")

    for model in models:
        is_agy = model.startswith("gemini")
        print(f"=== Starting {model} (views={views}, workers={workers}) on v2 51+2 manifest ===", flush=True)
        for idx, cid in enumerate(ALL_53, 1):
            conv_dir = EXP / "conversions" / cid
            if is_agy and has_images(conv_dir):
                continue
            if is_done(conv_dir, model, views):
                continue
            print(f"[{model}] ({idx}/{len(ALL_53)}) running {cid} ({views})...", flush=True)
            rc = subprocess.run(
                [sys.executable, RB, "run", str(conv_dir),
                 "--model", model, "--views", views, "--workers", workers],
                cwd=str(EXP), env=env,
            )
            if rc.returncode == 75:
                print(f"[{model}] QUOTA PAUSED (rc=75) on {cid}; sleeping 300s then retrying once...", flush=True)
                time.sleep(300)
                rc = subprocess.run(
                    [sys.executable, RB, "run", str(conv_dir),
                     "--model", model, "--views", views, "--workers", workers],
                    cwd=str(EXP), env=env,
                )
            elif rc.returncode != 0:
                print(f"[{model}] Transient failure (rc={rc.returncode}) on {cid}; retrying once from checkpoint...", flush=True)
                time.sleep(5)
                rc = subprocess.run(
                    [sys.executable, RB, "run", str(conv_dir),
                     "--model", model, "--views", views, "--workers", workers],
                    cwd=str(EXP), env=env,
                )
            if rc.returncode == 0:
                subprocess.run([sys.executable, RB, "score", str(conv_dir)],
                               cwd=str(EXP), env=env, stdout=subprocess.DEVNULL)
            else:
                print(f"[{model}] WARN {cid} exited {rc.returncode}", flush=True)
        print(f"=== Finished {model} ===", flush=True)


if __name__ == "__main__":
    main()
