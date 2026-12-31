#!/usr/bin/env python3
"""Prepare user-supplied data for local Docker runs of RawSci-Bench Hub tasks."""

import argparse
import base64
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

sys.dont_write_bytecode = True
import byod_download as sources
import rebuild_local as local

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2.1.0"
DATASET = f"rawsci-bench/rawsci-bench-byod@{VERSION}"
INDEX = ROOT / "benchmarks/BYOD.tsv"
INDEX_SHA256 = "cf264a408c87ecec4ac2bd185a8bdfda9862251e681910a03575711cdc79c6ef"


def images(task):
    return [f"localhost/rawsci-bench/{task}-{kind}:{VERSION}" for kind in ("agent", "verifier")]


def oracle_var(task):
    return "RAWSCI_ORACLE_" + task.upper().replace("-", "_")


def docker_local():
    host = subprocess.check_output(
        ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True).strip()
    if not host.startswith(("unix://", "npipe://")):
        raise ValueError("Use a local Docker engine for private task images")
    return ["docker", "--host", host]


def prepare(task, inputs, source_dir, out):
    if not os.environ.get("RAWSCI_DATA"):
        raise ValueError("Set RAWSCI_DATA to the extracted RawSci-Bench data archive")
    data = Path(os.environ["RAWSCI_DATA"]).expanduser().resolve()
    index = {r["path"]: r["sha256"] for r in local.table(data / "MANIFEST.tsv", local.INDEX_SHA256)}
    rows = local.table(data / "REBUILD.tsv", index["REBUILD.tsv"])
    recipe, = [r for r in rows if r["benchmark"] == task]
    for item in inputs:
        sources.verify_source(source_dir / task / item["path"], item)
    docker = docker_local()
    if os.environ.get("BUILDKIT_HOST"):
        raise ValueError("Unset BUILDKIT_HOST to build images on the local Docker engine")
    local.build(data, source_dir, index, recipe, out, runtime_inputs=inputs)
    build_images(task, out, docker)


def build_images(task, out, docker):
    # The two image contexts are disjoint. Neither ever includes solution/.
    folder = out / task
    agent, verifier = images(task)
    commands = [*docker, "build", "--builder", "default", "--quiet"]
    subprocess.run([*commands, "--tag", agent, folder / "environment"], check=True)
    tests = folder / "tests"
    command = [*commands, "--tag", verifier, "--file", "-", tests]
    if (tests / "Dockerfile").exists():
        recipe = (tests / "Dockerfile").read_bytes()
    else:
        from harbor_tasks import BASE
        recipe = f"FROM {BASE}\nWORKDIR /app\nCOPY . /tests/\n".encode()
    subprocess.run(command, input=recipe, check=True)
    print(f"Built {agent} and {verifier} locally. Keep both images and {out} private.")


def oracle(task, folder):
    # Pass the key only to Harbor's oracle solution process. Model runs never need it.
    docker = docker_local()
    subprocess.run([*docker, "image", "inspect", *images(task)], stdout=subprocess.DEVNULL, check=True)
    answers = folder / task / "solution/answers.jsonl"
    payload = base64.b64encode(answers.read_bytes()).decode("ascii")
    if not payload or len(payload) > 90000:
        raise ValueError(f"Invalid reference file: {answers}")
    jobs = folder / "jobs"
    name = "oracle-" + uuid.uuid4().hex[:12]
    # Never export keys in a shell profile or persist them in the public package.
    # Only this one task and its solution process request this one variable.
    env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "DOCKER_CONFIG") if k in os.environ}
    env["DOCKER_HOST"] = docker[-1]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        env_file = Path(tmp) / "answers.env"
        with env_file.open("x", encoding="ascii") as output:
            output.write(f"{oracle_var(task)}={payload}\n")
        subprocess.run(["harbor", "run", "-d", DATASET, "-i", f"rawsci-bench/{task}",
                        "--agent", "oracle", "-n", "1", "--jobs-dir", jobs,
                        "--job-name", name, "--env-file", env_file], check=True, env=env, cwd=tmp)
    job = jobs / name
    result = json.loads((job / "result.json").read_text())
    if result["stats"]["n_errored_trials"] or result["stats"]["n_completed_trials"] != 1:
        raise ValueError(f"Oracle run failed. Inspect {job}")
    score_file, = job.glob("*/verifier/score.json")
    score = json.loads(score_file.read_text())
    if score["task"] != task or score["status"] != "scored" or score["reward"] != 1:
        raise ValueError(f"Unexpected oracle score in {score_file}")
    print(f"{task}: reference reward 1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sources", "download", "prepare", "oracle"):
        command = sub.add_parser(name)
        command.add_argument("--task", required=True)
        if name in ("prepare", "download"):
            command.add_argument("--sources", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--out", type=Path, required=True)
        if name == "oracle":
            command.add_argument("--local", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        task = args.task
        items = [r for r in local.table(INDEX, INDEX_SHA256) if r["benchmark"] == task]
        if not items:
            raise ValueError(f"Unknown BYOD task {task}. See benchmarks/BYOD.tsv")
        if args.command == "sources":
            with (ROOT / "benchmarks/REBUILD.tsv").open(encoding="utf-8") as f:
                row, = [r for r in csv.DictReader(f, delimiter="\t") if r["benchmark"] == task]
            print(json.dumps(dict(task=task, dependencies=json.loads(row["dependencies"]), inputs=items), indent=2))
        elif args.command == "oracle":
            oracle(task, args.local.expanduser().resolve())
        else:
            source_dir = args.sources.expanduser().resolve()
            if source_dir.is_relative_to(ROOT):
                raise ValueError("Keep your private source directory outside this checkout")
            if args.command == "download":
                sources.download(source_dir, task, items)
                print(f"Verified {len(items)} files in {source_dir / task}")
            else:
                prepare(task, items, source_dir, args.out.expanduser().absolute())
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"rawsci-byod: {error}\n")


if __name__ == "__main__":
    main()
