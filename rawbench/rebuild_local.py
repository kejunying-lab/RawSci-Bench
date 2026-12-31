#!/usr/bin/env python3
"""Check privately obtained RawSci inputs or rebuild one local Harbor task."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CONVERSIONS = Path("experiment/exp1/conversions")
# Pin the public 2026-12 archive index before trusting its recipes or code.
INDEX_SHA256 = "16823ab0cd0d46c4acaa82ed6b724dda63b7e51e6bb200177972f154c2837a79"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if not path.is_file():
        raise ValueError(f"Cannot proceed - required data file not found: {path}")
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def table(path, expected):
    verify(path, expected)
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def frozen_bundle(folder):
    """Generate just the stored view pair and keys. The caller checks all frozen hashes."""
    import rawbench as rb

    card = rb.load_json(folder / "card.json")
    rb.validate_card(card)
    if "examples" in card:
        raise ValueError("Only the frozen zero-shot conversions support this path")
    records = rb.read_records(folder / "records.csv", card)
    selected = rb.sample_records(records, card["split"])
    attachments = [obs for obs in card["observations"] if obs["kind"] in rb.ATTACHMENT_KINDS]
    manifests = rb.record_attachments(folder, attachments, records, selected) if attachments else {}
    prompts, grading = rb.make_bundle(card, selected, manifests)
    (folder / "prompts.jsonl").write_bytes(rb.jsonl_bytes(prompts))
    (folder / "grading.json").write_bytes(rb.json_bytes(grading))


def build(data, sources, index, row, out, *, runtime_inputs=None):
    task = row["benchmark"]
    relative = CONVERSIONS / task
    if out.is_symlink() or out.exists():
        raise ValueError(f"output already exists: {out}")
    out = out.resolve()
    if any(out.is_relative_to(root) for root in (data, sources, HERE.parent)):
        raise ValueError("choose a private output outside the archive, sources and checkout")
    os.umask(0o077)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rawsci-", dir=out.parent) as tmp:
        work = Path(tmp)
        folder = work / relative
        tool = work / "code/tool"
        folder.mkdir(parents=True)
        tool.mkdir(parents=True)

        # Copy only verified code and inputs. Frozen checks reject external symlinks.
        files = [Path("code/tool/rawbench.py"), Path("code/tool/rawbench_scorer.py")]
        for name in ("card.json", "checks.json", "rebuild.py", "h3_util.py",
                     "scorer.py", "scorer_requirements.txt", "source-manifest.json", "source_manifest.json"):
            if str(relative / name) in index:
                files.append(relative / name)
        for path in files:
            shutil.copyfile(data / path, work / path)
            verify(work / path, index[str(path)])
        inputs = json.loads(row["inputs"])
        if runtime_inputs is not None:
            from byod_download import verify_source
            original = {i["path"]: i["sha256"] for i in inputs}
            for item in runtime_inputs:
                if item["path"] not in original or (item["check"] == "sha256"
                                                    and original[item["path"]] != item["sha256"]):
                    raise ValueError(f"Unknown source or changed digest: {item['path']}")
            inputs = runtime_inputs
        for item in inputs:
            dest = folder / item["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sources / task / item["path"], dest)
            if runtime_inputs is None:
                verify(dest, item["sha256"])
            else:
                verify_source(dest, item)

        # Use the caller's Python environment, never an executable from the inputs.
        if runtime_inputs is None and json.loads(row["dependencies"]).get("build_scorer_python"):
            if sys.prefix != sys.base_prefix:
                (folder / ".venv").symlink_to(sys.prefix, target_is_directory=True)
            else:
                (folder / ".venv/bin").mkdir(parents=True)
                (folder / ".venv/bin/python").symlink_to(sys.executable)
        env = dict(os.environ, RAWSCI_DATA=str(work), RAWBENCH_WORK=str(work / "experiment"),
                   PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(work))
        env.pop("PYTHONPATH", None)

        def run(*args):
            subprocess.run([sys.executable, "-B", *args], cwd=folder, env=env, check=True)

        expected = json.loads((folder / "checks.json").read_text())
        extra = ["--tool-dir", str(tool)] if task == "w6-rxnmapper-v2" else []
        run("rebuild.py", ".", *extra)
        verify(folder / "records.csv", row["records_sha256"])
        if runtime_inputs is None:
            run(tool / "rawbench.py", "build", ".")
        else:
            # The published source audit also covers old webpages and local provenance
            # notes. Recreate the payload from the verified records. Require byte
            # identity with the original bundle without claiming a new source audit.
            if task == "w8-casmi-2016-cat1-resumed":
                # This changing catalogue was checked against all 19 (name, size)
                # pairs and consumed by rebuild.py. Keep it out of the frozen tree.
                (folder / "source/massive-files.html").rename(work / "massive-files.html")
            frozen_bundle(folder)
        for name, key in (("records.csv", "records"), ("prompts.jsonl", "prompts"),
                          ("grading.json", "grading"), ("card.json", "card")):
            verify(folder / name, expected[key + "_sha256"])
        # The builder stages a clean bundle and renames it only on success.
        run(HERE / "harbor_tasks.py", "build", "--task", task, "--out", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", help="one local-only benchmark ID (default: check all)")
    parser.add_argument("--sources", type=Path, help="directory of <benchmark>/<input path> trees")
    parser.add_argument("--out", type=Path, help="new private directory for one task, using the active Python environment")
    args = parser.parse_args()
    if not os.environ.get("RAWSCI_DATA"):
        parser.error("set RAWSCI_DATA to the extracted rawsci-bench-2026-12 archive")
    if args.out and not args.task:
        parser.error("--out requires --task")
    data = Path(os.environ["RAWSCI_DATA"]).expanduser().resolve()
    sources = (args.sources or data / CONVERSIONS).expanduser().resolve()
    try:
        index = {r["path"]: r["sha256"] for r in table(data / "MANIFEST.tsv", INDEX_SHA256)}
        rows = table(data / "REBUILD.tsv", index["REBUILD.tsv"])
        if args.task:
            rows = [r for r in rows if r["benchmark"] == args.task]
            if not rows:
                parser.error(f"unknown local benchmark: {args.task}")
        failures = 0
        for row in rows:
            task = row["benchmark"]
            inputs = json.loads(row["inputs"])
            passed = 0
            for item in inputs:
                try:
                    verify(sources / task / item["path"], item["sha256"])
                    passed += 1
                except (OSError, ValueError) as exc:
                    print(exc, file=sys.stderr)
                    failures += 1
            print(f"{task}: {passed}/{len(inputs)} inputs verified", flush=True)
        if failures:
            parser.exit(1, f"{failures} missing or invalid inputs. See REBUILD.tsv for source details.\n")
        if args.out:
            build(data, sources, index, rows[0], args.out.expanduser())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"rawsci-local: {exc}\n")


if __name__ == "__main__":
    main()
