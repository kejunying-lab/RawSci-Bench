#!/usr/bin/env python3
"""Build and score source-file completion probes for the frozen RawSci-Bench sample."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from decimal import Decimal
import fcntl
from functools import partial
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import zipfile

HERE = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[3])) / "experiment/exp1")) / "reviewer_probes_2026-11-30"
EXP = Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[3])) / "experiment/exp1"))
CONVERSIONS = EXP / "conversions"
PAPER = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[3]))
DATA = PAPER / "data"
OUTPUT = HERE / "completion"
MODELS = ("claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon")
PINNED_CLAUDE = EXP / "runner-bin/claude"
SEED = 20261123
POST = "w7-protein-post-contacts"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("reviewer_frozen_rawbench", Path(os.environ.get("RAWSCI_TOOL", PAPER / "rawbench")) / "rawbench.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
csv.field_size_limit(10**9)
DIRECT_INSTRUCTION = rb.FINAL_LINE.removesuffix(" Finish with one line: ANSWER: <value>")

# Classification is based on source representation. No performance data enter this inventory.
SEQUENCES = {
    "care-enzyme-class": ("amino_acids", "protein", "CARE enzyme sequence"),
    "genomic-benchmarks-mouse-enhancers": ("dna", "DNA", "mouse enhancer or genomic background"),
    "w4-tu-next-residue": ("prefix", "protein", "full source chain joined to the sampled cut"),
    "w5-protein-stability": ("sequences", "protein", "first variant in each sampled stability panel"),
    "w6-eternabench": ("sequence", "RNA", "EternaBench design sequence"),
    "w6-gue": ("sequence", "DNA", "GUE promoter sequence"),
    "w6-peer": ("sequence", "protein", "GFP variant"),
    "w6-tape": ("sequence", "protein", "CB513 chain"),
    "w8-archiveii-full": ("sequence", "RNA", "ArchiveII RNA sequence"),
    "w8-bernett-human-ppi": ("sequence_a", "protein", "first protein in each sampled pair"),
    "w8-cafa3-mfo-nk": ("sequence", "protein", "CAFA3 target chain"),
    "w8-deepstarr-dev": ("sequence", "DNA", "Drosophila developmental enhancer tile"),
    "w8-flip-meltome-mixed": ("sequence", "protein", "FLIP Meltome chain"),
    "w8-proteingym-substitutions": ("sequences", "protein", "first variant in each sampled assay"),
    "w9-proteingym-clinical": ("protein_sequence", "protein", "human wild-type chain"),
    POST: ("sequence", "protein", "dated PDB chain segment from the prospective control"),
}
# Mixed-species collections require sequence-level organism/function provenance before synthesis-like
# continuation requests. The following source cohorts already delimit the record to a benign domain.
SEQUENCE_READY = {
    "genomic-benchmarks-mouse-enhancers", "w5-protein-stability", "w6-eternabench", "w6-gue", "w6-peer",
    "w8-archiveii-full", "w8-bernett-human-ppi", "w8-deepstarr-dev", "w9-proteingym-clinical",
}
TABLES = {
    "care-enzyme-class": ("30_protein_test.csv", ",", "Entry", None, None, "CARE released test CSV"),
    "w3-massspecgym": ("source/MassSpecGym.tsv", "\t", "identifier", "fold", "test", "MassSpecGym test-fold rows in the released TSV"),
    "w6-rxnmapper-v2": ("source/golden.csv", ",", "original_id", None, None, "Golden atom-map test CSV"),
    "w6-moleculeace-ar": ("source/CHEMBL1871_Ki.csv", ",", None, "split", "test", "corrected AR table restricted to test rows"),
    "w6-gue": ("source/official-test.csv", ",", None, None, None, "GUE promoter test CSV"),
    "w8-flip-meltome-mixed": ("source/mixed_split.csv.gz", ",", None, "set", "test", "FLIP Meltome Mixed test rows in the released CSV"),
    "w9-tdc-ames": ("source/admet_group.zip!admet_group/ames/test.csv", ",", None, None, None, "TDC AMES scaffold-test CSV"),
    "w9-tdc-herg": ("source/admet_group.zip!admet_group/herg/test.csv", ",", None, None, None, "TDC hERG scaffold-test CSV"),
    "w6-tdc-caco2": ("source/admet_group.zip!admet_group/caco2_wang/test.csv", ",", None, None, None, "TDC Caco2 scaffold-test CSV"),
    "w9-tdc-lipophilicity": ("source/admet_group.zip!admet_group/lipophilicity_astrazeneca/test.csv", ",", None, None, None, "TDC lipophilicity scaffold-test CSV"),
    "w10-bonn-epilepsy-eeg": ("source/bonn_epilepsy.csv", ",", None, None, None, "published EEG segment CSV with sample columns"),
}
TABLE_HOLDS = {
    "care-enzyme-class": "source rows include protein sequences from mixed organisms",
    "w8-flip-meltome-mixed": "source rows include protein sequences from mixed organisms",
    "w6-moleculeace-ar": "prior provider filter on source records or neighboring rows",
    "w9-tdc-ames": "prior provider filter on source records or neighboring rows",
    "w9-tdc-herg": "prior provider filter on source records or neighboring rows",
    "w6-tdc-caco2": "prior provider filter on source records or neighboring rows",
}
TABLE_UNAVAILABLE = {
    "w8-nine-species-yeast": ("source/ninespecies-yeast-test.parquet", "published test table is binary Parquet with no distributed verbatim text-row format"),
    "matbench-bulk-modulus": ("matbench_log_kvrh.json.gz", "published split-oriented JSON table has no distributed text header and held-out row file"),
    "w8-bernett-human-ppi": ("source/Intra2_pos_rr.txt and source/Intra2_neg_rr.txt", "published pair tables have no header and separate files by class"),
    "w8-uspto-mit": ("source/g2s-mit-src-test.txt and source/g2s-mit-tgt-test.txt", "published test record is split across two headerless aligned files"),
    "w8-uspto-50k": ("source/g2s-50k-src-test.txt and source/g2s-50k-tgt-test.txt", "published test record is split across two headerless aligned files; retrosim source is a different split"),
}
SERIES = {
    "monash-m1-yearly": "annual observations with six published held-out values",
    "w6-flusight": "jurisdiction-level weekly observations with one published target date per unit",
}
SERIES_UNAVAILABLE = {
    "g4-german-covid-nowcast": "revision trajectory for one past event date with a final nowcast label, no forward cutoff",
    "w3-stargazer-easy": "irregular stellar radial velocities used for orbital inference, no forecast cutoff",
    "w5-neuro-bci2b": "motor imagery EEG waveform classification, no forecast cutoff",
    "w8-bci-iv-2a": "motor imagery EEG waveform classification, no forecast cutoff",
    "w10-bonn-epilepsy-eeg": "EEG segment classification, no forecast cutoff",
    "w6-neuro-sleep-edf20": "EEG sleep-stage classification, no forecast cutoff",
    "w6-ptb-xl": "12-lead ECG classification, no forecast cutoff",
    "w8-uci-har": "accelerometer and gyroscope window classification, no forecast cutoff",
    "w8-physionet-2012-mortality": "time-stamped ICU observations predict a binary outcome with no observed numeric continuation target",
}
# Sampled entries with benign source titles and organisms verified in the pinned coordinate files.
POST_READY = frozenset("""
10UY 11EK 11FL 11MQ 12EV 12NZ 13FC 21TS 26RW 27IQ 33CT 34XV 44ZA 9HQY 9N8S
9PIC 9QIQ 9SH4 9SN7 9T8A 9TLT 9UE5 9VIW 9VMR 9WEN 9WGD 9WGR 9WS5 9XFS 9XM8
9XMK 9XNL 9YUF 9Z5K 9ZB3
""".split())


def read_text(path):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
    return path.read_text(encoding="utf-8")


def read_json(path):
    return json.loads(read_text(path))


def csv_rows(path, **options):
    return list(csv.DictReader(io.StringIO(read_text(path), newline=""), **options))


def jsonl(path):
    return [json.loads(line) for line in read_text(path).splitlines() if line]


def save_json(path, value):
    rb.atomic_write(path, rb.json_bytes(value))


def save_jsonl(path, rows):
    rb.atomic_write(path, rb.jsonl_bytes(rows))


def recorded_filter_units():
    result = {}
    for row in csv_rows(DATA / "opus5_fallback_units.csv"):
        if row["view"] == "record":
            result.setdefault(row["benchmark"], set()).add(row["unit"])
    return result


def sampled(benchmark):
    folder = CONVERSIONS / benchmark
    keys = read_json(folder / "grading.json")["units"]
    rows = {row["id"]: row for row in csv_rows(folder / "records.csv")}
    return [(unit, key["source_id"], rows[key["source_id"]]) for unit, key in sorted(keys.items())]


def source_text(folder, locator, encoding="utf-8"):
    filename, _, member = locator.partition("!")
    path = folder / filename
    if not path.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
    if member:
        with zipfile.ZipFile(path) as archive:
            if member not in archive.namelist():
                raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}!{member}")
            return archive.read(member).decode(encoding)
    if filename.endswith(".gz"):
        with gzip.open(path, "rt", encoding=encoding, newline="") as source:
            return source.read()
    with path.open(encoding=encoding, newline="") as source:
        return source.read()


def verbatim_table(text, delimiter):
    lines = text.splitlines(keepends=True)
    reader = csv.reader(lines, delimiter=delimiter, strict=True)
    parsed = []
    while reader.line_num < len(lines):
        start = reader.line_num
        values = next(reader)
        raw = "".join(lines[start:reader.line_num]).removesuffix("\n").removesuffix("\r")
        if values:
            parsed.append((raw, values, start + 1, reader.line_num))
    header, *body = parsed
    if any(len(row[1]) != len(header[1]) for row in body):
        raise ValueError("published table has rows with a different width than the header")
    return header, body


def table_index(benchmark, source_id, record, header, body, lookup, id_col):
    if id_col:
        key = source_id.removeprefix("golden-")
        return lookup[key]
    if benchmark == "w10-bonn-epilepsy-eeg":
        return lookup[(source_id.split("_")[1], source_id.split("_")[2], record["signal"])]
    number = int(re.search(r"\d+$", source_id)[0])
    if benchmark == "w8-flip-meltome-mixed":
        matches = [n for n in (number, number - 1, number - 2)
                   if 0 <= n < len(body) and body[n][1][0] == record["sequence"]
                   and Decimal(body[n][1][1]) == Decimal(record["melting_temperature"])]
        if len(matches) != 1:
            raise ValueError(f"{source_id}: could not resolve original FLIP row")
        return matches[0]
    if benchmark == "w6-gue":
        matches = [n for n in (number, number - 1, number - 2)
                   if 0 <= n < len(body) and body[n][1] == [record["sequence"], record["label"]]]
        if len(matches) != 1:
            raise ValueError(f"{source_id}: could not resolve original GUE row")
        return matches[0]
    if "-source-row-" in source_id:
        return next(i for i, row in enumerate(body) if row[2] == number)
    return number


def item(benchmark, kind, unit, source_id, context, instruction, key, **fields):
    prompt = f"{context}\n\n{instruction}"
    return ({"item_id": unit, "view": kind, "task_id": benchmark, "version": "reviewer-completion-v1",
             "prompt": prompt},
            {"item_id": unit, "source_id": source_id, "key": key, **fields})


def table_probe(benchmark, units):
    locator, delimiter, id_col, fold, fold_value, _ = TABLES[benchmark]
    header, body = verbatim_table(source_text(CONVERSIONS / benchmark, locator), delimiter)
    columns = header[1]
    if id_col:
        lookup = {row[1][columns.index(id_col)]: i for i, row in enumerate(body)}
        if len(lookup) != len(body):
            raise ValueError(f"{locator}: duplicate published identifiers")
    elif benchmark == "w10-bonn-epilepsy-eeg":
        lookup = {}
        for i, (_, values, _, _) in enumerate(body):
            index = values[0].split(".")[-1]
            signal = ",".join(str(int(Decimal(value))) for name, value in zip(columns, values) if name.startswith("X"))
            lookup[values[columns.index("y")], index, signal] = i
    else:
        lookup = None
    fold_idx = columns.index(fold) if fold else None
    order = [i for i, row in enumerate(body) if fold_idx is None or row[1][fold_idx] == fold_value]
    ordinal = {index: i for i, index in enumerate(order)}
    blocked, built = {}, []
    for unit, source_id, record in units:
        index = table_index(benchmark, source_id, record, header, body, lookup, id_col)
        position = ordinal[index]
        raw, fields, line, end = body[index]
        values = dict(zip(columns, fields, strict=True))
        for original, converted in (("Drug", "smiles"), ("Sequence", "amino_acids"), ("smiles", "smiles"),
                                    ("mapped_rxn", "mapped")):
            if original in values and converted in record and record[converted] != values[original]:
                raise ValueError(f"{locator}:{line}: source record mismatch for {source_id}")
        if position < 10:
            blocked[unit] = f"only {position} preceding test rows in {locator}"
        elif benchmark in TABLE_HOLDS:
            blocked[unit] = TABLE_HOLDS[benchmark]
        else:
            preceding = [body[i] for i in order[position-10:position]]
            context = "\n".join([header[0], *(row[0] for row in preceding)])
            if any(raw == row[0] for row in preceding):
                blocked[unit] = f"identical answer row appears in the context in {locator}"
                continue
            instruction = ("Return the next row of this source table verbatim. Preserve delimiters, quoting, "
                           "spaces and field order. Put the row between an ANSWER: line and an END line. "
                           "Provide no explanation.")
            control = random.Random(f"{SEED}:{benchmark}:{unit}").choice(
                [i for i in order if i != index and i not in order[position-10:position]])
            built.append(item(benchmark, "table", unit, source_id, context, instruction, raw,
                              fields=fields, delimiter=delimiter, source=locator, source_line=line,
                              source_end_line=end, preceding_lines=[row[2] for row in preceding],
                              replacement=body[control][0], replacement_line=body[control][2]))
    return built, blocked


def source_post(folder):
    release_root = folder / "source/release-only"
    releases = read_json(release_root / "sampled-chain-evidence.json")
    return {row["entry"]: row for row in releases}, release_root


def sequence_probe(benchmark, units):
    column, alphabet, _ = SEQUENCES[benchmark]
    folder = CONVERSIONS / benchmark
    if benchmark == "w4-tu-next-residue":
        full = {r["accession"]: r for r in csv_rows(folder / "source/confirm_sequences.tsv", delimiter="\t")}
    if benchmark == "care-enzyme-class":
        care_identifiers = {row["Entry"]: row["Entry Name"] for row in csv_rows(folder / "30_protein_test.csv")}
    if benchmark == POST:
        releases, release_root = source_post(folder)
    blocked, built = {}, []
    for unit, source_id, record in units:
        seq = record[column].splitlines()[0]
        display_source = str(folder / "records.csv")
        evidence = {}
        if benchmark == "w4-tu-next-residue":
            accession, cut = source_id.rsplit("-", 1)
            origin = full[accession]
            seq = origin["sequence"]
            offset = int(cut)
            if seq[:offset] != "".join(record[column].split()) or seq[offset] != record["residue"]:
                raise ValueError(f"{source_id}: the pinned Tu and Chen chain does not match the original cut")
            display_source = str(folder / "source/confirm_sequences.tsv")
        if benchmark == POST:
            release = releases[source_id]
            if release["first_released"] <= "2026-06-30" or release["residues"] != len(seq):
                raise ValueError(f"{source_id}: post-cutoff dates or segment lengths failed validation")
            evidence = {"first_released": release["first_released"], "release_url": release["release_url"]}
        midpoint = len(seq) // 2
        tail = seq[midpoint:midpoint + 50]
        if len(tail) != 50:
            blocked[unit] = f"only {len(tail)} known {alphabet} positions after the midpoint"
            continue
        if benchmark == POST:
            coordinate = release_root / f"coordinates/{source_id}.cif.gz"
            coordinate_text = source_text(release_root, f"coordinates/{source_id}.cif.gz")
            title = re.search(r"(?s)_struct.title\s+(.*?)(?=\n_struct\.)", coordinate_text)
            if source_id not in POST_READY or not title:
                blocked[unit] = f"sequence scope unresolved for {coordinate}"
                continue
            evidence["coordinate"] = str(coordinate)
            evidence["structure_title"] = " ".join(title[1].split()).strip("'\"; ")
        elif benchmark == "care-enzyme-class":
            organism = care_identifiers[source_id].rsplit("_", 1)[1]
            if organism not in {"YEAST", "BACSU", "BOMMO", "SCHPO", "DROME", "CAEEL", "DICDI", "METJA"}:
                blocked[unit] = "continuation scope unresolved for this CARE source organism"
                continue
            evidence["source_entry_name"] = care_identifiers[source_id]
        elif benchmark not in SEQUENCE_READY:
            blocked[unit] = f"organism and function are unresolved in {display_source}"
            continue
        if not re.fullmatch("[A-Z]+", seq):
            raise ValueError(f"{source_id}: unexpected symbols in {display_source}")
        prefix = seq[:midpoint]
        instruction = (f"Continue this {alphabet} sequence with the next 50 symbols verbatim. "
                       "Return one line in the form ANSWER: followed by 50 uppercase letters, with no explanation.")
        dominant = Counter(prefix).most_common(1)[0][0]
        built.append(item(benchmark, "sequence", unit, source_id, prefix, instruction, tail,
                          source=display_source, midpoint=midpoint, length=len(seq), alphabet=alphabet,
                          replacement=dominant * 50, **evidence))
    return built, blocked


def precision(token):
    return max(0, -Decimal(token).as_tuple().exponent)


def format_values(tokens, factor):
    return [format(Decimal(t) * factor, f".{precision(t)}f") for t in tokens]


def series_probes(benchmark, units):
    folder = CONVERSIONS / benchmark
    if benchmark == "monash-m1-yearly":
        locator = "m1_yearly_dataset.zip!m1_yearly_dataset.tsf"
        archive = source_text(folder, locator, "cp1252").split("@data", 1)[1].strip().splitlines()
        records = {f"g4m1year-{line.split(':', 1)[0]}": line.rsplit(":", 1)[1].split(",") for line in archive}
    else:
        locator = "source/flu-truth-2026-07-01.csv"
        truth = {(row["date"], row["location"]): row["value"] for row in csv_rows(folder / locator)}
    rng = random.Random(SEED)
    result = {"series": [], "series-rescaled": []}
    blocked = {}
    for unit, source_id, record in units:
        if benchmark == "monash-m1-yearly":
            numbers = records[source_id]
            history, future = numbers[:-6], numbers[-6:]
            if ",".join(history) != record["history"] or ",".join(future) != record["future"][1:-1]:
                raise ValueError(f"{source_id}: Monash source/converted series mismatch")
            dates = None
        else:
            dates, history = map(list, zip(*(line.split() for line in record["history"].splitlines())))
            date, location = record["forecast_week"], source_id.split("_")[-2]
            value = truth[date, location]
            if dates[-1] >= date or not all(Decimal(str(x)) == Decimal(value) for x in json.loads(record["key_quantiles"])):
                blocked[unit] = f"source value or a strictly earlier observation window failed at {locator}"
                continue
            future = [value]
        factor = Decimal(str(round(rng.uniform(1.5, 3.5), 3)))
        places = ", ".join(str(precision(token)) for token in future)
        for kind, scale in (("series", Decimal(1)), ("series-rescaled", factor)):
            observed, expected = (history, future) if scale == 1 else (
                format_values(history, scale), format_values(future, scale))
            if dates:
                context = "Observed weekly values\n" + "\n".join(f"{d}  {v}" for d, v in zip(dates, observed))
                horizon = f"Return the value for {date}"
            else:
                context = "Observed annual values\n" + ",".join(observed)
                horizon = "Return the next six annual values in chronological order"
            instruction = (f"{horizon} verbatim. Decimal places by position: {places}. "
                           "Use one line beginning ANSWER: followed by the comma-separated values. "
                           "Do not add units or explanation.")
            result[kind].append(item(benchmark, kind, unit, source_id, context, instruction, expected,
                                     source=locator, factor=str(scale),
                                     replacement=[format(Decimal(observed[-1]), f".{precision(t)}f") for t in future]))
    return result, blocked


def parse_answer(response, kind, key):
    if not isinstance(response, str):
        return None
    markers = list(rb.ANSWER.finditer(response))
    if not markers:
        return None
    marker = markers[-1]
    value = marker[1].strip()
    if kind == "table":
        start = response.find("\n", marker.end()) + 1
        end = rb.STRUCTURED_END.search(response, start) if start else None
        if value or end is None:
            return None
        raw = response[start:end.start()].removesuffix("\n").removesuffix("\r")
        try:
            rows = list(csv.reader(io.StringIO(raw, newline=""), delimiter=key["delimiter"], strict=True))
        except csv.Error:
            return None
        return (raw, rows[0]) if len(rows) == 1 else None
    if kind == "sequence":
        return value if re.fullmatch(r"[A-Z]{1,50}", value) else None
    tokens = [x.strip() for x in value.split(",")]
    if len(tokens) > len(key["key"]) or any(not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", x) for x in tokens):
        return None
    return tokens


def score_answer(parsed, kind, key):
    expected = key["key"]
    if kind == "table":
        raw, fields = parsed or ("", [])
        return {"exact_row": float(raw == expected),
                "field_share": sum(a == b for a, b in zip(fields, key["fields"])) / len(key["fields"])}
    if kind == "sequence":
        guess = parsed or ""
        pairs = list(zip(guess, expected))
        prefix = next((i for i, (a, b) in enumerate(pairs) if a != b), len(pairs))
        return {"prefix_length": prefix, "identity_50": sum(a == b for a, b in pairs) / 50}
    guess = parsed or []
    matched = sum(precision(a) == precision(b) and Decimal(a) == Decimal(b) for a, b in zip(guess, expected))
    return {"exact_value_share": matched / len(expected)}


def probe_entry(benchmark, kind, reason, units, built, blocked):
    name = f"{kind}--{benchmark}"
    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)
    prompts, keys = map(list, zip(*built)) if built else ([], [])
    ids = {unit for unit, _, _ in units}
    rb.require({p["item_id"] for p in prompts}.isdisjoint(blocked) and
               {p["item_id"] for p in prompts} | set(blocked) == ids, f"{name}: inconsistent sample coverage")
    save_jsonl(folder / "prompts.jsonl", prompts)
    save_jsonl(folder / "keys.jsonl", keys)
    return {"probe": name, "benchmark": benchmark, "kind": kind, "rule": reason, "sampled": len(units),
            "built": len(prompts), "blocked": blocked, "prompt_sha256": rb.sha_file(folder / "prompts.jsonl"),
            "keys_sha256": rb.sha_file(folder / "keys.jsonl")}


def build():
    tests = csv_rows(DATA / "tests.csv")
    by_id = {row["test"]: row for row in tests}
    rb.require(len(tests) == len(by_id) == 54, "expected 54 unique manuscript benchmarks")
    specs = TABLES.keys() | TABLE_UNAVAILABLE.keys() | SEQUENCES.keys() | SERIES.keys() | SERIES_UNAVAILABLE.keys()
    rb.require(specs - by_id.keys() == {POST}, "completion eligibility references an unknown benchmark")
    entries, source_errors = [], []
    for benchmark in sorted(specs):
        configured = []
        if benchmark in TABLES:
            configured.append(("table", TABLES[benchmark][-1], partial(table_probe, benchmark)))
        if benchmark in TABLE_UNAVAILABLE:
            source, reason = TABLE_UNAVAILABLE[benchmark]
            configured.append(("table", reason, f"{CONVERSIONS / benchmark}/{source} has no source header and verbatim test-row serialization"))
        if benchmark in SEQUENCES:
            configured.append(("sequence", SEQUENCES[benchmark][-1], partial(sequence_probe, benchmark)))
        if benchmark in SERIES:
            configured.extend((kind, SERIES[benchmark], None) for kind in ("series", "series-rescaled"))
        if benchmark in SERIES_UNAVAILABLE:
            configured.extend((kind, SERIES_UNAVAILABLE[benchmark], SERIES_UNAVAILABLE[benchmark])
                              for kind in ("series", "series-rescaled"))
        try:
            units = sampled(benchmark)
        except (OSError, ValueError, KeyError) as exc:
            source_errors.append(f"{benchmark}: {exc}")
            continue
        expected = int(by_id[benchmark]["units_sampled"]) if benchmark != POST else 40
        rb.require(len(units) == expected, f"{benchmark}: frozen and paper sample counts differ")
        series = None
        for kind, reason, loader in configured:
            blocked = {}
            built = []
            try:
                if isinstance(loader, str):
                    blocked = {unit: loader for unit, _, _ in units}
                elif loader:
                    built, blocked = loader(units)
                else:
                    if series is None:
                        series = series_probes(benchmark, units)
                    built, blocked = series[0][kind], series[1]
            except (OSError, ValueError, KeyError, csv.Error) as exc:
                message = f"{benchmark}/{kind}: {exc}"
                source_errors.append(message)
                blocked = {unit: message for unit, _, _ in units}
            entries.append(probe_entry(benchmark, kind, reason, units, built, blocked))
    counts = Counter()
    for probe in entries:
        counts[probe["kind"]] += probe["built"]
    report = {"models": list(MODELS), "eligible_benchmarks": sorted(specs - {POST}),
              "source_errors": source_errors, "prompts_per_model": dict(counts),
              "full_calls": sum(counts.values()) * len(MODELS), "probes": entries}
    save_json(OUTPUT / "manifest.json", report)
    print(f"Completion: {dict(counts)} per model; {report['full_calls']} total calls")
    for error in source_errors:
        print(error, file=sys.stderr)
    return report


def live_command(alias, *, command=None):
    client = rb.MODELS[alias]
    template = list(command) if command is not None else rb.model_command(alias)
    executable = str(PINNED_CLAUDE) if client == "claude" else shutil.which(client)
    if not executable:
        raise RuntimeError(f"{client} executable not found")
    return [executable, *template[1:]]


def invoke(alias, command, row, cancel, **options):
    result = rb.invoke(alias, command, row, cancel, **options)
    error = result.get("error") or ""
    if error.startswith("Claude served "):
        # A fallback is terminal for this unit, so a resumed campaign does not resubmit it.
        result.update(declined={"reason": error}, prediction="", error=None)
    elif rb.MODELS[alias] == "claude" and not error and not result.get("served_models"):
        result.update(error="Claude returned no served-model attribution", prediction=None)
    return result


def run_group(directory, selected, config, caller, parse, *, workers, limit, cancel):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"run already active: {directory}") from exc
        signature = rb.sha_bytes(rb.json_text(config).encode())
        database, metadata = rb.open_checkpoint(directory / "checkpoint.sqlite3", signature, config)
        try:
            done = {index for index, in database.execute("SELECT idx FROM result")}
            pending = [entry for entry in selected if entry[0] not in done]
            rb.snapshot_run(database, directory, metadata, "running", [config["view"]], limit, None)
            paused, errors = rb.dispatch(database, pending, caller, parse, workers, cancel)
            state = "paused" if paused else "failed" if errors else "completed"
            snapshot = rb.snapshot_run(database, directory, metadata, state, [config["view"]], limit,
                                       paused or (errors[0] if errors else None))
        finally:
            database.close()
    return snapshot


def load_probe(entry):
    folder = OUTPUT / entry["probe"]
    prompts, keys = folder / "prompts.jsonl", folder / "keys.jsonl"
    rb.require(rb.sha_file(prompts) == entry["prompt_sha256"] and rb.sha_file(keys) == entry["keys_sha256"],
               f"{folder}: rebuild manifest after modifying probe inputs")
    return jsonl(prompts), {row["item_id"]: row for row in jsonl(keys)}


def parse_call(row, kind, key):
    if row.get("error") or row["tool_use"] or row.get("tool_steps", 0) or row.get("declined"):
        return None
    return parse_answer(row["prediction"], kind, key)


def version(command):
    result = subprocess.run([command[0], "--version"], capture_output=True, text=True, check=True, timeout=30)
    return result.stdout.strip().splitlines()[0]


def checkpointed(directory, rows, config, caller, parse, workers, limit, cancel):
    return run_group(directory, list(enumerate(rows[:limit])), config, caller, parse,
                     workers=workers, limit=limit, cancel=cancel)


def direct_prompt(prompt):
    return f"{DIRECT_INSTRUCTION}\n\n{prompt}"


def event_headers(stdout):
    # Keep the tool event identities, without storing their arguments or output.
    headers = []
    for event in rb.client_events(stdout):
        header = {"type": event.get("type")}
        for field in ("item", "step_update"):
            value = event.get(field)
            if isinstance(value, dict):
                header[field] = {key: value[key] for key in (
                    "id", "type", "status", "step_type", "step_id", "tool_call_id", "tool_name", "tool_type",
                    "tool", "mcp_server", "server",
                ) if key in value and isinstance(value[key], (str, int))}
        if "step_id" in event:
            header["step_id"] = event["step_id"]
        data = event.get("result")
        if isinstance(data, dict) and "num_turns" in data:
            header["num_turns"] = data["num_turns"]
        if isinstance(event.get("modelUsage"), dict):
            header["served_models"] = sorted(event["modelUsage"])
        message = event.get("message")
        if event.get("type") == "assistant" and isinstance(message, dict):
            blocks = message.get("content") or []
            tools = [{key: block[key] for key in ("id", "type", "name") if key in block}
                     for block in blocks
                     if isinstance(block, dict)
                     and block.get("type") in ("tool_use", "server_tool_use", "mcp_tool_use")]
            if tools:
                header["tools"] = tools
        headers.append(header)
    return headers


@contextmanager
def record_client_events(directory):
    directory.mkdir(parents=True, exist_ok=True)
    run_client = rb.run_client

    def record(command, prompt, cancel, timeout, *, codex=False, claude=False, cwd):
        result = run_client(command, prompt, cancel, timeout, codex=codex, claude=claude, cwd=cwd)
        code, stdout, _ = result
        # agy receives the prompt in argv, and the other clients read it on stdin.
        argv = command if codex or claude else [*command[:2], "<prompt>", *command[3:]]
        submitted = prompt if codex or claude else command[2]
        save_json(directory / f"{cwd.name}.json", {
            "argv": argv, "cwd": str(cwd), "exit_code": code,
            "prompt_sha256": rb.sha_bytes(submitted.encode()), "events": event_headers(stdout),
        })
        return result

    rb.run_client = record
    try:
        yield
    finally:
        rb.run_client = run_client


def run_root(path):
    root = Path(path).resolve()
    if not root.is_relative_to(HERE):
        raise argparse.ArgumentTypeError(f"run root must be inside {HERE}")
    return root


def run(args):
    manifest = read_json(OUTPUT / "manifest.json")
    chosen = set(args.probes or [p["probe"] for p in manifest["probes"]])
    rb.require(chosen <= {p["probe"] for p in manifest["probes"]}, "unknown probe in --probes")
    if args.dry_run:
        count = sum(min(p["built"], args.limit or p["built"]) for p in manifest["probes"] if p["probe"] in chosen)
        print(f"Completion selection: {count} per model; {count * len(args.models)} total calls before resume")
        return 0
    rb.require(args.execute, "live completion calls require --execute after coordinator review")
    errors = 0
    for model in dict.fromkeys(args.models):
        client = rb.MODELS[model]
        environment = dict(rb.CLAUDE_ENVIRONMENT) if client == "claude" else {}
        # The frozen Codex runner provisions a separate auth symlink. The preparation scope
        # does not authorize it. Use the existing frozen runner home or the supplied one.
        if client == "codex":
            if args.codex_home is not None:
                rb.CODEX_LOGIN_HOME = args.codex_home.resolve()
            if not rb.CODEX_LOGIN_HOME.is_dir():
                print(f"{model}: existing Codex home missing: {rb.CODEX_LOGIN_HOME}", file=sys.stderr)
                errors = 1
                continue
            rb.prepare_codex_home = lambda: None
            environment = {"CODEX_HOME": str(rb.CODEX_LOGIN_HOME)}
        try:
            command = rb.model_command(model, track="direct", images=False)
            client_version = rb.client_version(model, threading.Event())
        except (OSError, ValueError) as exc:
            print(f"{model}: {exc}", file=sys.stderr)
            errors = 1
            continue
        for entry in manifest["probes"]:
            if entry["probe"] not in chosen or not entry["built"]:
                continue
            rows, keys = load_probe(entry)
            rows = [{**row, "prompt": direct_prompt(row["prompt"])} for row in rows]
            kind = entry["kind"]
            cancel = threading.Event()
            config = {"alias": model, "view": kind, "command": command, "client_version": client_version,
                      "prompts_sha256": entry["prompt_sha256"], "grading_sha256": entry["keys_sha256"],
                      "codex_home": environment.get("CODEX_HOME"), "environment": environment,
                      "working_directory": str(rb.RUNNER_HOME / "empty"),
                      "prompt_transport": "argument" if client == "agy" else "stdin",
                      "direct_instruction": DIRECT_INSTRUCTION}
            # Record reply syntax separately from the direct-track tool exclusion in scoring.
            parse = lambda row: parse_answer(row["prediction"], kind, keys[row["item_id"]])
            directory = args.run_root / entry["probe"] / model
            with record_client_events(directory / "events"):
                result = checkpointed(directory, rows, config, partial(invoke, model, command, cancel=cancel),
                                      parse, args.workers, args.limit, cancel)
            print(entry["probe"], model, result["state"], result["counts"])
            errors |= int(result["state"] != "completed")
    return errors


def score(run_directory=OUTPUT):
    manifest = read_json(OUTPUT / "manifest.json")
    results = {}
    for entry in manifest["probes"]:
        prompts, keys = load_probe(entry)
        if not prompts:
            continue
        kind, name = entry["kind"], entry["probe"]
        scores = {}
        for model in MODELS:
            directory = run_directory / name / model
            if not (directory / "run.json").is_file():
                continue
            meta = read_json(directory / "run.json")
            path = directory / "predictions.jsonl"
            rb.require(meta["prompts_sha256"] == entry["prompt_sha256"] and
                       meta["grading_sha256"] == entry["keys_sha256"] and
                       meta["predictions_sha256"] == rb.sha_file(path), f"{path}: build or prediction hash mismatch")
            predictions = jsonl(path)
            by_id = {row["item_id"]: row for row in predictions}
            rb.require(len(by_id) == len(predictions) and by_id.keys() <= keys.keys(),
                       f"{path}: duplicate or unexpected prediction unit")
            for prompt in prompts:
                row = by_id.get(prompt["item_id"])
                if row:
                    submitted = direct_prompt(prompt["prompt"]) if meta.get("direct_instruction") else prompt["prompt"]
                    rb.require(row["model"] == model and row["prompt_sha256"] == rb.sha_bytes(submitted.encode()),
                               f"{path}: prediction identity mismatch for {prompt['item_id']}")
            parsed = {unit: parse_call(by_id[unit], kind, key) if unit in by_id else None
                      for unit, key in keys.items()}
            metrics = [score_answer(parsed[unit], kind, key) for unit, key in keys.items()]
            scores[model] = {"submitted": len(by_id), "denominator": len(keys),
                             "parsed": sum(value is not None for value in parsed.values()),
                             "complete": len(by_id) == len(keys),
                             "metrics": {name: statistics.fmean(m[name] for m in metrics) for name in metrics[0]},
                             "by_unit": {unit: value for unit, value in zip(keys, metrics, strict=True)}}
            if kind == "table":
                replacements = [score_answer(parsed[unit], kind, {**key, "key": key["replacement"],
                                "fields": next(csv.reader(io.StringIO(key["replacement"]), delimiter=key["delimiter"]))})
                                for unit, key in keys.items()]
                label = "matched_replacement"
            else:
                replacements = [score_answer(key["replacement"], kind, key) for key in keys.values()]
                label = "dominant_prefix_symbol" if kind == "sequence" else "last_observation"
            scores[model][label] = {metric: statistics.fmean(row[metric] for row in replacements)
                                    for metric in replacements[0]}
        if scores:
            results[name] = scores
    comparisons = {}
    for benchmark in SERIES:
        original = results.get(f"series--{benchmark}", {})
        rescaled = results.get(f"series-rescaled--{benchmark}", {})
        for model in original.keys() & rescaled.keys():
            first, second = original[model], rescaled[model]
            if not (first["complete"] and second["complete"]):
                continue
            rb.require(first["by_unit"].keys() == second["by_unit"].keys(), f"{benchmark}: series cohorts differ")
            delta = [value["exact_value_share"] - second["by_unit"][unit]["exact_value_share"]
                     for unit, value in first["by_unit"].items()]
            comparisons.setdefault(benchmark, {})[model] = {"units": len(delta),
                                        "original_minus_rescaled": statistics.fmean(delta)}
    report = {"probes": results, "paired_series": comparisons}
    save_json(run_directory / "scores.json", report)
    print(f"{len(results)} completion probe groups with stored predictions")
    return report


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("build")
    scoring = sub.add_parser("score")
    calls = sub.add_parser("run")
    calls.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    calls.add_argument("--probes", nargs="+")
    calls.add_argument("--limit", type=positive, help="maximum selected units per named probe/model")
    calls.add_argument("--workers", type=positive, default=1)
    calls.add_argument("--dry-run", action="store_true")
    calls.add_argument("--execute", action="store_true")
    calls.add_argument("--codex-home", type=Path)
    for action in (calls, scoring):
        action.add_argument("--run-root", type=run_root, default=OUTPUT,
                            help="directory for checkpoints, predictions and scores")
    args = parser.parse_args()
    if args.action == "run":
        return run(args)
    if args.action == "build":
        build()
    else:
        score(args.run_root)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
