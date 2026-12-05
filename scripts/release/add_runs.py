#!/usr/bin/env python3
"""Copy completed archived runs and update the release inventory."""
import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RULES = {
    "email": (re.compile(rb"(?i)(?<![\w.%+\-])[a-z0-9._%+\-]{1,64}(?:@|%40|&#64;)[a-z0-9.\-]{1,160}\.[a-z]{2,24}(?![a-z0-9_\-])"), b"[redacted-email]"),
    "work directory": (re.compile(rb"/Users/[^/\s]+/Documents/Manual Library/Dendron/\.cache/raw-data-bench-2026-11-22/rawbench-work/exp1"), b"experiment/exp1"),
    "project directory": (re.compile(rb"/Users/[^/\s]+/Desktop/Projects/Manuscripts/2026_raw_data_bench"), b"."),
    "home directory": (re.compile(rb"(?<![a-zA-Z0-9./_\-])/(?:Users|home)/[^/\s\"'\\<>:,;]+"), b"~"),
    "temporary directory": (re.compile(rb"/(?:private/)?var/folders/[^/\s]+/[^/\s]+/T"), b"./tmp"),
    "credential pattern": (re.compile(rb"(?<![\w\-])(?:sk-(?:proj-|ant-|svcacct-)?[A-Za-z0-9_\-]{20,}|AIza[A-Za-z0-9_\-]{35}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{25,}|xox[baprs]-[A-Za-z0-9\-]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})(?![\w\-])"), b"[redacted-credential]"),
    "credential assignment": (re.compile(rb'''(?i)(?<=["'])(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|authorization)["']\s*:\s*["'](?:Bearer )?[a-z0-9_.\-+\/=:]{16,}["']'''), b""),
}
CREDENTIAL_NAMES = {".env", "auth.json", "credentials", "credentials.json", "token", "tokens", "token.json", "tokens.json", "keychains"}
RUN_FILES = ("run.json", "predictions.jsonl", "rejected.jsonl")
TEXT = {".py", ".sh", ".r", ".txt", ".csv", ".tsv", ".json", ".jsonl", ".md",
        ".ipynb", ".yaml", ".yml", ".html", ".xml", ".cif", ".pdb", ".sdf", ".smiles", ".arff", ".ts"}


def allowed_path(path):
    return all(p.lower() not in CREDENTIAL_NAMES and not p.lower().startswith((".env.", "id_rsa", "id_ed25519")) and not p.lower().endswith((".keychain", ".keychain-db", ".pem", ".key")) for p in path.parts)


def scrub(raw):
    counts = {}
    for kind, (pattern, replacement) in RULES.items():
        def substitute(match):
            value = match[0]
            if kind == "credential pattern" and value.startswith((b"AKIA", b"ASIA")) and value.isalpha():
                return value
            if kind == "credential assignment":
                value_match = re.search(rb'''(["'])[^"']+\1$''', value)
                return value[:value_match.start() + 1] + b"[redacted-credential]" + value[-1:]
            return replacement

        changed = [0]

        def counted(match):
            value = substitute(match)
            changed[0] += value != match[0]
            return value

        raw = pattern.sub(counted, raw)
        if changed[0]:
            counts[kind] = changed[0]
    return raw, counts


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.new")
    with temporary.open("xb") as stream:
        stream.write(raw)
    temporary.replace(path)


def write_tsv(path, columns, rows):
    import io
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    write(path, buffer.getvalue().encode())


def record_scrubs(root, additions):
    path = root / "SCRUB.tsv"
    rows = {}
    if path.exists():
        with path.open() as stream:
            rows = {(r["path"], r["replacement"]): int(r["count"])
                    for r in csv.DictReader(stream, delimiter="\t")}
    rows.update(additions)
    write_tsv(path, ("path", "replacement", "count"), ((*key, val) for key, val in sorted(rows.items())))


def write_manifest(root):
    rows = [(p.relative_to(root).as_posix(), p.stat().st_size, digest(p))
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "MANIFEST.tsv"
            and "__pycache__" not in p.parts]
    write_tsv(root / "MANIFEST.tsv", ("path", "bytes", "sha256"), rows)
    return len(rows), sum(row[1] for row in rows)


def add_runs(root, source):
    counts, replacements, missing = Counter(), {}, []
    inventory_path = root / "RUNS.tsv"
    inventory = {}
    if inventory_path.is_file():
        with inventory_path.open() as stream:
            inventory = {row["path"]: (row["answer_rows"], row["source_predictions_sha256"],
                                       row["released_predictions_sha256"])
                         for row in csv.DictReader(stream, delimiter="\t")}

    status = {}
    with (root / "LICENCES.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            status[row["conversion"]] = row["redistributable"]
    for category, pattern, test_name in (
        ("extended_500", "*/runs/*/run.json", lambda p: p.parents[2].name),
        ("reviewer_probes_2026-11-30/effort", "*/*/run.json", lambda p: p.parents[1].name),
    ):
        for meta in sorted((source / category).glob(pattern)):
            entry = read(meta)
            if entry.get("state") != "completed":
                counts["incomplete"] += 1
                continue
            relative = Path("experiment/exp1") / meta.parent.relative_to(source)
            status_key = (f"extended_500/{test_name(meta)}" if category == "extended_500"
                          else f"effort/{test_name(meta)}")
            if status_key not in status:
                missing.append((relative.as_posix(), "missing licence row"))
                continue
            prefix = (Path("withheld") if status[status_key] != "yes" else Path())
            dest = prefix / relative
            pred = meta.with_name("predictions.jsonl")
            if not pred.is_file():
                missing.append((relative.as_posix(), "missing predictions.jsonl"))
                continue
            raw = pred.read_bytes()
            frozen_digest = hashlib.sha256(raw).hexdigest()
            if entry.get("predictions_sha256", frozen_digest) != frozen_digest:
                missing.append((relative.as_posix(), "prediction digest mismatch"))
                continue
            prediction_payload, _ = scrub(raw)
            release_digest = hashlib.sha256(prediction_payload).hexdigest()
            for name in RUN_FILES:
                item = meta.with_name(name)
                if not item.is_file():
                    continue
                out = dest / name
                payload, changes = scrub(raw if name == pred.name else item.read_bytes())
                if name == "run.json" and release_digest != frozen_digest:
                    metadata = json.loads(payload)
                    metadata["frozen_predictions_sha256"] = frozen_digest
                    metadata["predictions_sha256"] = release_digest
                    payload = (json.dumps(metadata, ensure_ascii=True, indent=1) + "\n").encode()
                if not (root / out).exists():
                    write(root / out, payload)
                    for key, count in changes.items():
                        replacements[out.as_posix(), key] = count
                elif (root / out).read_bytes() != payload:
                    if name != "run.json" or read(root / out) != json.loads(payload):
                        raise ValueError(f"Archived completed run changed: {out}")
            counts["runs"] += 1
            answers = sum(bool(line.strip()) for line in raw.splitlines())
            counts["answers"] += answers
            inventory[dest.as_posix()] = (answers, frozen_digest, release_digest)
    record_scrubs(root, replacements)
    write_tsv(inventory_path, ("path", "answer_rows", "source_predictions_sha256", "released_predictions_sha256"),
              ((name, *values) for name, values in sorted(inventory.items())))
    return counts, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=os.environ.get("RAWSCI_RUN_SOURCE"), required="RAWSCI_RUN_SOURCE" not in os.environ,
                        help="frozen exp1 directory")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    counts, missing = add_runs(args.root.resolve(), args.source.resolve())
    count, size = write_manifest(args.root.resolve())
    print(json.dumps(dict(counts, files=count, bytes=size, missing=missing), indent=2))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
