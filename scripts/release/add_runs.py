#!/usr/bin/env python3
"""Copy completed archived runs and update the release inventory."""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RULES = {
    "email": (re.compile(rb"(?i)(?<![\w.%+\-])[a-z0-9._%+\-]{1,64}(?:@|%40|&#64;)[a-z0-9.\-]{1,160}\.[a-z]{2,24}(?![a-z0-9_\-])"), b"[redacted-email]"),
    "work directory": (re.compile(rb"/" rb"Users/[^/\s]+/Documents/Manual Library/Dendron/\.cache/raw-data-bench-2026-11-22/rawbench-work/exp1"), b"experiment/exp1"),
    "project directory": (re.compile(rb"/" rb"Users/[^/\s]+/Desktop/Projects/Manuscripts/2026_raw_data_bench"), b"."),
    "home directory": (re.compile(rb"(?<![a-zA-Z0-9./_\-])/(?:Users|home)/[^/\s\"'\\<>:,;]+"), b"~"),
    "temporary directory": (re.compile(rb"/(?:private/)?var/folders/[^/\s]+/[^/\s]+/T"), b"./tmp"),
    "credential pattern": (re.compile(rb"(?<![\w\-])(?:sk-(?:proj-|ant-|svcacct-)?[A-Za-z0-9_\-]{20,}|AIza[A-Za-z0-9_\-]{35}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{25,}|xox[baprs]-[A-Za-z0-9\-]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})(?![\w\-])"), b"[redacted-credential]"),
    "credential assignment": (re.compile(rb'''(?i)(?<=["'])(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|authorization)["']\s*:\s*["'](?:Bearer )?[a-z0-9_.\-+\/=:]{16,}["']'''), b""),
}
CREDENTIAL_NAMES = {".env", "auth.json", "credentials", "credentials.json", "token", "tokens", "token.json", "tokens.json", "keychains"}
RUN_FILES = ("run.json", "predictions.jsonl", "rejected.jsonl")
EXTENDED_MODELS = {"gpt-6.2-sol", "gpt-6.2-astra", "gemini-4-neon", "gemini-4-hydrogen"}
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


def omit_restricted_answers(predictions, rejected):
    flagged = {(row["view"], row["item_id"]) for line in rejected.splitlines() if line.strip()
               if (row := json.loads(line)).get("evidence", {}).get("fallback_category") == "bio"}
    if not flagged:
        return predictions, 0

    output = []
    omitted = 0
    for line in predictions.splitlines(keepends=True):
        row = json.loads(line)
        if (row.get("view"), row.get("item_id")) in flagged:
            for field in ("prediction", "raw_response", "response", "raw_output", "error"):
                if field in row:
                    row[field] = None
            row["release_omission"] = "Fallback answer text withheld"
            line = json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode() + b"\n"
            omitted += 1
        output.append(line)
    return b"".join(output), omitted


def add_runs(root, source, replace=()):
    counts, replacements, missing = Counter(), {}, []
    inventory_path = root / "RUNS.tsv"
    inventory = {}
    if inventory_path.is_file():
        with inventory_path.open() as stream:
            inventory = {row["path"]: (row["answer_rows"], row["source_predictions_sha256"],
                                       row["released_predictions_sha256"])
                         for row in csv.DictReader(stream, delimiter="\t")}

    omission_path = root / "ANSWER_OMISSIONS.tsv"
    omissions = {}
    if omission_path.is_file():
        with omission_path.open() as stream:
            omissions = {row["path"]: (row["rows"], row["released_sha256"])
                         for row in csv.DictReader(stream, delimiter="\t")}

    status = {}
    with (root / "LICENCES.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            status[row["conversion"]] = row["redistributable"]

    extended = source / "extended_500"
    if not extended.is_dir():
        return counts, [(str(extended), "missing extension folder")]
    for meta in sorted(extended.glob("*/runs/*/run.json")):
        if meta.parent.name not in EXTENDED_MODELS:
            continue
        entry = read(meta)
        if entry.get("state") != "completed":
            counts["incomplete"] += 1
            continue
        relative = Path("experiment/exp1") / meta.parent.relative_to(source)
        decision = status.get(f"extended_500/{meta.parents[2].name}")
        if decision not in {"yes", "no", "unclear"}:
            missing.append((str(meta), "missing or invalid licence decision"))
            continue
        dest = relative if decision == "yes" else Path("withheld") / relative
        pred = meta.with_name("predictions.jsonl")
        if not pred.is_file():
            missing.append((str(pred), "missing predictions.jsonl"))
            continue
        raw = pred.read_bytes()
        frozen_digest = hashlib.sha256(raw).hexdigest()
        if entry.get("predictions_sha256") != frozen_digest:
            missing.append((str(pred), "prediction digest mismatch"))
            continue

        dest_name = dest.as_posix()
        previous = inventory.get(dest_name)
        if previous and frozen_digest != previous[1] and dest_name not in replace:
            raise ValueError(f"Archived completed run changed: {dest}")
        rejected_path = meta.with_name("rejected.jsonl")
        rejected = rejected_path.read_bytes() if rejected_path.is_file() else b""
        predictions, scrub_counts = scrub(raw)
        predictions, omitted = omit_restricted_answers(predictions, rejected)
        release_digest = hashlib.sha256(predictions).hexdigest()

        for name in RUN_FILES:
            item = meta.with_name(name)
            out = dest / name
            target = root / out
            if not item.is_file():
                if target.exists() and dest_name in replace:
                    subprocess.run(["/bin/rm", "-f", target], check=True)
                continue
            if name == pred.name:
                payload, changes = predictions, scrub_counts
            else:
                payload, changes = scrub(item.read_bytes())
            if name == "run.json" and release_digest != frozen_digest:
                metadata = json.loads(payload)
                metadata["frozen_predictions_sha256"] = frozen_digest
                metadata["predictions_sha256"] = release_digest
                payload = (json.dumps(metadata, ensure_ascii=True, indent=1) + "\n").encode()
            if not target.exists() or dest_name in replace:
                if not target.exists() or target.read_bytes() != payload:
                    write(target, payload)
                    for key, count in changes.items():
                        replacements[out.as_posix(), key] = count
            elif target.read_bytes() != payload:
                if name != "run.json" or read(target) != json.loads(payload):
                    raise ValueError(f"Archived completed run changed: {out}")

        counts["runs"] += 1
        answers = sum(bool(line.strip()) for line in raw.splitlines())
        counts["answers"] += answers
        inventory[dest_name] = (answers, frozen_digest, release_digest)
        predictions_name = (dest / pred.name).as_posix()
        if omitted:
            omissions[predictions_name] = (omitted, release_digest)
        else:
            omissions.pop(predictions_name, None)
    record_scrubs(root, replacements)
    write_tsv(inventory_path, ("path", "answer_rows", "source_predictions_sha256", "released_predictions_sha256"),
              ((name, *values) for name, values in sorted(inventory.items())))
    if omissions or omission_path.exists():
        write_tsv(omission_path, ("path", "rows", "released_sha256"),
                  ((name, *values) for name, values in sorted(omissions.items())))
    return counts, missing

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=os.environ.get("RAWSCI_RUN_SOURCE"), required="RAWSCI_RUN_SOURCE" not in os.environ,
                        help="frozen exp1 directory")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--replace-run", action="append", default=[], metavar="RELEASE_RELATIVE_PATH",
                        help="refresh an explicitly selected existing extended run")
    args = parser.parse_args()
    counts, missing = add_runs(args.root.resolve(), args.source.resolve(), args.replace_run)
    count, size = write_manifest(args.root.resolve())
    print(json.dumps(dict(counts, files=count, bytes=size, missing=missing), indent=2))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
