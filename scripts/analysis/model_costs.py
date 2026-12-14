#!/usr/bin/env python3
"""Price the stored RawSci-Bench calls at the November 29, 2026 API list rates."""

import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import sqlite3
import statistics as stats
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from paper_suite import (ASTRA, FRONTIER, IMAGE_GEMINI, IMAGE_TESTS, PRIOR_FRONTIER,
                         ROUND, record_run_status, untested_reason)

MS = Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2]))
EXP = (Path(os.environ.get("RAWSCI_EXPERIMENT", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "experiment/exp1")))
_rawbench_spec = importlib.util.spec_from_file_location("rawbench", Path(os.environ.get("RAWSCI_TOOL", Path(os.environ.get("RAWSCI_ROOT", Path(__file__).resolve().parents[2])) / "rawbench")) / "rawbench.py")
rb = importlib.util.module_from_spec(_rawbench_spec)
_rawbench_spec.loader.exec_module(rb)
OUT = MS / "checks/review_2026-11-29/cost"
ACCESS_DATE = "2026-11-29"
EXPECTED = 13_844
CLAUDE_URL = "https://platform.claude.com/docs/en/about-claude/pricing"
CLAUDE_TTL = "https://code.claude.com/docs/en/prompt-caching.md#which-ttl-each-request-gets"
CLAUDE_FALLBACK_BILLING = "https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#billing-and-rate-limits"
SERVED = OUT.parent / "served_model"
OPENAI_URL = "https://developers.openai.com/api/docs/pricing.md"
ASTRA_RATES_URL = "https://developers.openai.com/api/docs/models/gpt-6.3-astra"
GOOGLE_URL = "https://aistudio.google.com/docs/pricing"
CLAUDE_THINKING = "https://platform.claude.com/docs/en/build-with-claude/extended-thinking"
CODEX_USAGE = "https://github.com/openai/codex/blob/main/codex-rs/exec/src/exec_events.rs"
OPENAI_CACHE = "https://developers.openai.com/api/docs/guides/prompt-caching"
OPENAI_REASONING = "https://developers.openai.com/api/docs/guides/reasoning"
GOOGLE_THINKING = "https://aistudio.google.com/docs/thinking#thinking-levels"
AGY_USAGE = "https://antigravity.google/docs/cli/headless/"
MODELS = FRONTIER
FALLBACK = "claude-opus-5"
COHORTS = ("with_record", "record_removed", "out_of_suite_control")
MAIN, REMOVED, CONTROLS = "conversions", "removed/conversions", "controls/conversions"
COMPONENTS = ("uncached_input", "cache_write", "cache_read", "output")
TOKEN_FIELDS = tuple(f"{key}_tokens" for key in COMPONENTS) + (
    "total_input_tokens", "reasoning_tokens",
)
CLAUDE_COUNTERS = {
    "uncached_input_tokens": "inputTokens",
    "cache_write_tokens": "cacheCreationInputTokens",
    "cache_read_tokens": "cacheReadInputTokens",
    "output_tokens": "outputTokens",
    "cache_write_5m_tokens": "cacheCreationEphemeral5mInputTokens",
    "cache_write_1h_tokens": "cacheCreationEphemeral1hInputTokens",
}
CLAUDE_MESSAGE_COUNTERS = {
    "uncached_input_tokens": "input_tokens",
    "cache_write_tokens": "cache_creation_input_tokens",
    "cache_read_tokens": "cache_read_input_tokens",
    "output_tokens": "output_tokens",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pricing():
    rows = []
    rates = {}

    def add(model, tier, component, value, url, quote, qualified_by="", unit="million_tokens"):
        rate = Decimal(value) if value is not None else None
        rows.append(dict(model=model, service="standard", tier=tier, component=component,
                         usd_per_unit=rate, unit=unit, source_url=url, source_quote=quote,
                         accessed="2026-12-14" if model == ASTRA else ACCESS_DATE, applicable_rule=qualified_by))
        rates[model, tier, component] = rate

    for model, values in zip((*MODELS[:2], FALLBACK), [
        ("8", "10", "0.20", "40", "16"),
        ("4", "5", "0.20", "20", "8"),
        ("5", "6.25", "0.50", "25", "10"),
    ]):
        for component, value in zip((*COMPONENTS, "cache_write_1h"), values):
            rule = {"cache_write": "Logged 5-minute writes", "cache_write_1h": "Logged 1-hour writes"}.get(component, "")
            if model == FALLBACK:
                rule = (f"{rule}. Fallback requests and the reference runs" if rule
                        else "Fallback requests and the reference runs")
            add(model, "all_context", component, value, CLAUDE_URL + "#model-pricing",
                f"${value} / MTok", rule)

    openai = {
        "gpt-6.2-astra": (("8.00", "10.00", "0.40", "40.00", "20.00"),
                           ("16.00", "20.00", "0.80", "60.00", "40.00")),
        "gpt-6.2-sol": (("2.00", "2.50", "0.10", "10.00", "5.00"),
                         ("4.00", "5.00", "0.20", "15.00", "10.00")),
        ASTRA: (("8.00", "10.00", "0.40", "40.00", "20.00"),
                ("16.00", "20.00", "0.80", "60.00", "40.00")),
    }
    for model, rate_sets in openai.items():
        for tier, values in zip(("short_context", "long_context"), rate_sets):
            rule = "Up to 272,000 total input tokens" if tier == "short_context" else "Over 272,000 total input tokens"
            for component, value in zip((*COMPONENTS, "cache_write_12h"), values):
                retention = {
                    "cache_write": ". 30-minute default rate",
                    "cache_write_12h": ". 12-hour sensitivity bound only",
                }.get(component, "")
                add(model, tier, component, value, ASTRA_RATES_URL if model == ASTRA else OPENAI_URL,
                    f"${value}", rule + retention)

    for model, values in zip(PRIOR_FRONTIER[4:], [("3.00", "0.15", "15.00"),
                                            ("1.50", "0.075", "7.50"),
                                            ("0.75", "0.075", "3.75")]):
        url = f"{GOOGLE_URL}#{model}"
        flash = model == "gemini-3.8-flash"
        for component, value in zip(("uncached_input", "cache_read", "output"), values):
            suffix = " through December 31, 2026." if flash else ""
            add(model, "all_context", component, value, url, f"${value}{suffix}",
                "Model rate applies at medium thinking.")
        add(model, "all_context", "cache_write", None, url,
            "Implicit caching only" if not flash else "Context caching price",
            "No separate per-write rate for implicit caching.")
        if flash:
            add(model, "all_context", "explicit_cache_storage", "0.50", url,
                "$0.50 / 1,000,000 tokens per hour (storage price)",
                "Through December 31, 2026. Time in explicit cache is outside the per-call token ledger.",
                "million_token_hours")
    return rows, rates


class Inputs:
    """Read each source once and retain the digest of the bytes used."""

    def __init__(self):
        self.sources = {}
        self.missing = {}
        self.issues = []

    def read(self, path, purpose):
        try:
            with path.open("rb") as handle:
                stat = os.fstat(handle.fileno())
                content = handle.read()
        except OSError as exc:
            self.missing[str(path)] = {"purpose": purpose, "error": exc.strerror}
            return None
        self.sources[str(path)] = {
            "sha256": sha(content), "bytes": len(content), "mtime_ns": stat.st_mtime_ns,
        }
        return content

    def jsonl(self, path, data):
        for number, line in enumerate(data.splitlines(), 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    yield number, row
                except ValueError as exc:
                    self.issues.append(f"{path}:{number}: {exc}")


def normalize(model, usage, *, prompt_transport=""):
    fields = dict.fromkeys(TOKEN_FIELDS)
    if not isinstance(usage, dict) or not usage:
        return fields, "missing"

    def count(key):
        value = usage.get(key)
        return value if type(value) is int and value >= 0 else None

    raw_input = count("input_tokens")
    output = count("output_tokens")
    raw_total = None
    if model.startswith("claude-"):
        uncached = raw_input
        write = count("cache_creation_input_tokens")
        read = count("cache_read_input_tokens")
        reasoning = None
    elif model.startswith("gpt-"):
        read = count("cached_input_tokens")
        write = count("cache_write_input_tokens")
        reasoning = count("reasoning_output_tokens")
        uncached = None if None in (raw_input, read, write) else raw_input - read - write
    else:
        uncached = raw_input
        write = 0  # No distinct billable write component for implicit caching.
        read = count("cache_read_tokens")
        reasoning = count("thinking_tokens")
        raw_total = count("total_tokens")

    parts = (uncached, write, read)
    total_input = (raw_input if model.startswith("gpt-") else
                   sum(parts) if None not in parts else None)
    # ACP's aggregate includes cache reads. agy print's aggregate omits them.
    reported_input = total_input if prompt_transport == "acp" else raw_input
    if (uncached is not None and uncached < 0 or
            reasoning is not None and output is not None and reasoning > output or
            None not in (raw_total, reported_input, output) and raw_total != reported_input + output):
        return fields, "inconsistent"
    fields.update(zip(TOKEN_FIELDS, (*parts, output, total_input, reasoning)))
    return fields, "partial" if None in (*parts, output) else "complete"


def price_call(model, fields, rates):
    tier = "all_context"
    if model.startswith("gpt-"):
        total = fields["total_input_tokens"]
        tier = None if total is None else "short_context" if total <= 272_000 else "long_context"
    components = {}
    for name in COMPONENTS:
        tokens = fields[f"{name}_tokens"]
        rate = rates.get((model, tier, name))
        components[f"{name}_cost_usd"] = (
            Decimal(0) if tokens == 0 else None if tokens is None or rate is None
            else tokens * rate / 1_000_000
        )
    return tier, components, sum(components.values()) if None not in components.values() else None


def claude_costs(model, fields, rates, *, recorded_ttl=True):
    tier, amounts, _ = price_call(model, fields, rates)
    if recorded_ttl:
        amounts["cache_write_cost_usd"] = sum(
            fields[f"{component}_tokens"] * rates[model, tier, rate_key] / 1_000_000
            for component, rate_key in (("cache_write_5m", "cache_write"), ("cache_write_1h", "cache_write_1h"))
        )
    return amounts


class ClaudeSessions:
    """Read independently matched Claude sessions and recover usage by model."""

    def __init__(self, inputs):
        self.inputs = inputs
        self.links = {}
        self.session_hashes = {}
        self.iteration_sessions = {}
        self.mismatches = set()
        self.load(SERVED)
        round_usage = ROUND / "served_model"
        if round_usage.is_dir():
            self.load(round_usage)

    def load(self, directory):
        links = self.inputs.read(directory / "claude_row_links.csv.gz", "Claude row-to-session links")
        sessions = self.inputs.read(directory / "claude_sessions.jsonl.gz", "Claude session inventory")
        mismatches = self.inputs.read(directory / "served_model_mismatch.csv", "Claude fallback row list")
        batch = {}
        if links:
            for link in csv.DictReader(io.StringIO(gzip.decompress(links).decode())):
                key = (link["run_folder"], int(link["prediction_line"]))
                if key in batch:
                    raise ValueError(f"Duplicate Claude link for {key}")
                batch[key] = link
            self.links.update(batch)
        if sessions:
            for line in gzip.decompress(sessions).splitlines():
                session = json.loads(line)
                self.session_hashes[session["session_file"]] = session.get("sha256")
                if any(part.get("type") == "fallback_message"
                       for message in session["assistant"]
                       for part in (message["usage"].get("iterations") or [])):
                    self.iteration_sessions[session["session_file"]] = session["assistant"]
        if mismatches:
            evidence = {(r["run_folder"], int(r["prediction_line"])) for r in
                        csv.DictReader(io.StringIO(mismatches.decode()))}
            linked = {key for key, link in batch.items() if link["mismatch"] == "True"}
            if links and evidence != linked:
                raise ValueError("Claude mismatch evidence and row links disagree")
            self.mismatches.difference_update(batch)
            self.mismatches.update(evidence)

    @staticmethod
    def summarize_iterations(messages, models):
        by_model = {model: Counter() for model in models}
        for message in messages:
            usage = message["usage"]
            iterations = usage.get("iterations") or []
            entries = iterations if any(p.get("type") == "fallback_message" for p in iterations) else [usage]
            for entry in entries:
                served = entry.get("model", message["model"])
                if served not in by_model:
                    continue
                ttl = entry.get("cache_creation") or {}
                counters = {name: entry.get(key) for name, key in CLAUDE_MESSAGE_COUNTERS.items()}
                counters.update(cache_write_1h_tokens=ttl.get("ephemeral_1h_input_tokens"),
                                cache_write_5m_tokens=ttl.get("ephemeral_5m_input_tokens"))
                if (any(type(n) is not int or n < 0 for n in counters.values()) or
                        counters["cache_write_5m_tokens"] + counters["cache_write_1h_tokens"] != counters["cache_write_tokens"]):
                    raise ValueError(f"Incomplete per-attempt counters for {served}")
                by_model[served].update(counters)
        if not all(by_model.values()):
            raise ValueError("Missing requested or fallback usage in per-attempt counters")
        return {model: dict(parts) for model, parts in by_model.items()}

    def usage(self, prediction, number, stored, model):
        key = (prediction.parent.relative_to(EXP).as_posix(), number)
        link = self.links.get(key)
        if not link or link["status"] != "matched":
            self.inputs.issues.append(f"{prediction}:{number}: no unique Claude session link")
            return {}, {}, {}, {}
        answer = (stored.get("prediction") or "").strip()
        identity = {"alias": model, "item_id": stored["item_id"], "view": stored["view"],
                    "completed_utc": stored["completed_utc"], "prompt_sha256": stored["prompt_sha256"],
                    "answer_sha256": sha(answer.encode()) if answer else ""}
        if any(link[k] != v for k, v in identity.items() if k != "answer_sha256" or answer):
            self.inputs.issues.append(f"{prediction}:{number}: Claude link differs from stored row identity")
            return link, {}, {}, {}
        session = Path(link["session_file"])
        if session.suffix != ".jsonl":
            raise ValueError(f"Expected a Claude runner JSONL session: {session}")
        raw = self.inputs.read(session, "matched Claude terminal usage")
        if raw is None:
            return link, {}, {}, {}
        expected_hash = self.session_hashes.get(str(session))
        if expected_hash and self.inputs.sources[str(session)]["sha256"] != expected_hash:
            self.inputs.issues.append(f"{session}: log digest differs from the independently matched version")
            return link, {}, {}, {}
        terminal = {}
        for line in raw.split(b"\n"):
            if b'"cost-state"' in line[:100]:
                event = json.loads(line)
                if event.get("type") == "cost-state":
                    terminal = event.get("modelUsage") or {}
        models = [model]
        if link["mismatch"] == "True":
            if link["final_model"] != FALLBACK or link["fallback_category"] != "bio":
                raise ValueError(f"Unknown Claude fallback in {session}")
            models.append(FALLBACK)
        terminal_parts = {}
        client_cost = {}
        for served in models:
            ledger = terminal.get(served, {})
            fields = {field: ledger.get(counter) for field, counter in CLAUDE_COUNTERS.items()}
            if (any(type(n) is not int or n < 0 for n in fields.values()) or
                    fields["cache_write_5m_tokens"] + fields["cache_write_1h_tokens"] != fields["cache_write_tokens"]):
                self.inputs.issues.append(f"{session}: incomplete or inconsistent terminal usage for {served}")
                return link, {}, {}, {}
            terminal_parts[served] = fields
            if "costUSD" in ledger:
                client_cost[served] = Decimal(str(ledger["costUSD"]))
        messages = self.iteration_sessions.get(str(session))
        parts = terminal_parts
        if messages:
            try:
                parts = self.summarize_iterations(messages, models)
            except ValueError as exc:
                self.inputs.issues.append(f"{session}: {exc}")
                return link, {}, {}, {}
            if len(models) != 2 or parts[FALLBACK] != terminal_parts[FALLBACK]:
                self.inputs.issues.append(f"{session}: per-attempt fallback counters conflict with the terminal record")
                return link, {}, {}, {}
        return link, parts, terminal_parts, client_cost


def price_stored_call(sessions, prediction, number, row, model, rates, *, prompt_transport=""):
    stored_fields, stored_status = normalize(model, row.get("usage"), prompt_transport=prompt_transport)
    fields, status = stored_fields, stored_status
    tier, amounts, cost = price_call(model, fields, rates)
    link, parts = {}, {}
    fallback_cost = requested_rate_cost = requested_rate_5m_cost = None
    usage_source = terminal_rate_cost = terminal_client_cost = None
    terminal_differences = {}
    ttl = dict.fromkeys(("cache_write_5m_tokens", "cache_write_1h_tokens"))
    if model.startswith("claude-"):
        link, parts, terminal, client_cost = sessions.usage(prediction, number, row, model)
        if parts:
            usage_source = "terminal_model_usage" if parts is terminal else "assistant_usage_iterations"
            totals = {key: sum(part[key] for part in parts.values()) for key in CLAUDE_COUNTERS}
            totals["total_input_tokens"] = sum(totals[f"{key}_tokens"] for key in COMPONENTS[:3])
            fields = {key: totals.get(key) for key in TOKEN_FIELDS}
            ttl = {key: totals[key] for key in ttl}
            amounts = dict.fromkeys(amounts, Decimal(0))
            for served, part in parts.items():
                priced = claude_costs(served, part, rates)
                parts[served] = {**part, **{k: str(v) for k, v in priced.items()}}
                for key, amount in priced.items():
                    amounts[key] += amount
                if served == FALLBACK:
                    fallback_cost = sum(priced.values())
            cost = sum(amounts.values())
            requested_rate_cost = sum(claude_costs(model, totals, rates).values())
            requested_rate_5m_cost = sum(claude_costs(model, totals, rates, recorded_ttl=False).values())
            terminal_amounts = {m: sum(claude_costs(m, part, rates).values()) for m, part in terminal.items()}
            terminal_rate_cost = sum(terminal_amounts.values())
            terminal_client_cost = sum(client_cost.values()) if client_cost.keys() == terminal.keys() else None
            for served, amount in terminal_amounts.items():
                if served in client_cost and abs(amount - client_cost[served]) > Decimal("1e-9"):
                    terminal_differences[served] = {"list_price_usd": str(amount),
                                                    "client_cost_usd": str(client_cost[served])}
            status = "complete"
        else:
            amounts = dict.fromkeys(amounts)
            cost, status = None, "missing_session_usage"
    return dict(usage_status=status, stored_usage_status=stored_status,
                stored_total_input_tokens=stored_fields["total_input_tokens"],
                raw_usage_json=json.dumps(row.get("usage"), sort_keys=True, separators=(",", ":")),
                claude_session_file=link.get("session_file"),
                served_model_final=link.get("final_model"),
                claude_fallback_call=link.get("mismatch") == "True",
                stored_and_priced_components_equal=(
                    all(fields[key] == stored_fields[key] for key in TOKEN_FIELDS) if parts else None),
                claude_usage_by_served_model_json=json.dumps(parts, separators=(",", ":")) if parts else None,
                claude_usage_source=usage_source,
                claude_terminal_list_price_usd=terminal_rate_cost,
                claude_terminal_client_cost_usd=terminal_client_cost,
                claude_terminal_price_differences_json=json.dumps(terminal_differences) if terminal_differences else None,
                claude_opus_5_cost_usd=fallback_cost,
                claude_all_at_requested_rate_usd=requested_rate_cost,
                claude_all_at_requested_rate_5m_usd=requested_rate_5m_cost,
                **fields, **ttl, price_tier=tier, **amounts, cost_usd=cost)


def classify(source, benchmark, view, suite):
    if source == MAIN and view == "record":
        return "with_record"
    if source != CONTROLS and benchmark in suite:
        return "record_removed"
    return "out_of_suite_control"


def read_calls(inputs, suite, rates):
    rows = []
    expected_units = {}
    sessions = ClaudeSessions(inputs)
    run_paths = {}
    for source in (MAIN, REMOVED, CONTROLS):
        root = EXP / source
        if source == MAIN:
            benchmarks = suite
        else:
            try:
                benchmarks = sorted(path.name for path in root.iterdir() if path.is_dir())
            except OSError as exc:
                inputs.missing[str(root)] = {"purpose": "control directory", "error": exc.strerror}
                continue
        for benchmark in benchmarks:
            directory = root / benchmark
            prompt_path = directory / "prompts.jsonl"
            prompt_data = inputs.read(prompt_path, "prompt lengths and denominators")
            prompts = {}
            for number, prompt in inputs.jsonl(prompt_path, prompt_data or b""):
                key = (prompt["view"], prompt["item_id"], prompt.get("version"))
                value = (len(prompt["prompt"]), sha(prompt["prompt"].encode()))
                if key in prompts and prompts[key] != value:
                    inputs.issues.append(f"{prompt_path}:{number}: conflicting prompt for {key}")
                    prompts[key] = (None, None)
                else:
                    prompts[key] = value
            if source == MAIN and prompt_data is not None:
                expected_units[benchmark] = {item for view, item, _ in prompts if view == "record"}
            for model in MODELS:
                if (source != MAIN and model == ASTRA
                        or source == MAIN and untested_reason(benchmark, model)):
                    continue
                prediction = directory / "runs" / model / "predictions.jsonl"
                transport = (record_run_status(benchmark, model)["prompt_transport"]
                             if source == MAIN and benchmark in IMAGE_TESTS and model in IMAGE_GEMINI else "")
                intended = "with_record coverage" if source == MAIN else "control coverage"
                data = inputs.read(prediction, intended)
                if data is not None or prediction.parent.is_dir():
                    run_paths[prediction] = (source, benchmark, model)
                score_rows = {}
                if data is not None and prediction.with_name("rejected.jsonl").is_file():
                    score_rows = {(r["view"], r["item_id"]): r for r in
                                  rb.read_predictions(prediction.parent, raw=data, include_excluded=True)}
                for number, row in inputs.jsonl(prediction, data or b""):
                    view, item = row["view"], row["item_id"]
                    score_row = score_rows.get((view, item), row)
                    cohort = classify(source, benchmark, view, suite)
                    prompt_chars, prompt_sha = prompts.get((view, item, row.get("version")), (None, None))
                    recorded_sha = row.get("prompt_sha256")
                    match = bool(recorded_sha and prompt_sha == recorded_sha)
                    rows.append(dict(
                        cohort=cohort, source=source, benchmark=benchmark, in_main_suite=benchmark in suite,
                        model=model, view=view, item_id=item, version=row.get("version"),
                        prediction_path=str(prediction.relative_to(EXP)), prediction_line=number,
                        prompt_path=str(prompt_path.relative_to(EXP)), prompt_sha256=recorded_sha,
                        prompt_status=("hash_verified" if match else
                                       "missing_prompt" if prompt_sha is None else "hash_mismatch"),
                        prompt_chars=prompt_chars if match else None,
                        completed_utc=row.get("completed_utc"), seconds=row.get("seconds"),
                        visible_chars=len(row.get("prediction") or ""),
                        error=row.get("error"), unparseable=score_row.get("unparseable"),
                        rejected=score_row.get("rejected", False),
                        excluded_by_rejection=score_row.get("excluded", False),
                        tool_use=row.get("tool_use"), tool_steps=row.get("tool_steps"),
                        **price_stored_call(sessions, prediction, number, row, model, rates,
                                            prompt_transport=transport),
                    ))
    return rows, expected_units, run_paths


def read_failed_attempts(inputs, run_paths, suite, rates):
    failures, reconciled, missing_checkpoints = [], [], []
    for prediction, (source, benchmark, model) in run_paths.items():
        run_path = prediction.with_name("run.json")
        checkpoint = prediction.with_name("predictions.jsonl.checkpoint.sqlite3")
        run_data = inputs.read(run_path, "failed-attempt run summary")
        run = json.loads(run_data) if run_data else {}
        db = inputs.read(checkpoint, "failed-attempt checkpoint")
        if db is None:
            missing_checkpoints.append(dict(path=str(checkpoint), run_path=str(run_path),
                                            model=model, source=source,
                                            reported_failed=run.get("counts", {}).get("failed")))
            continue
        wal = checkpoint.with_name(checkpoint.name + "-wal")
        journal = checkpoint.with_name(checkpoint.name + "-journal")
        uri = checkpoint.as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.execute("PRAGMA query_only = ON")
            attempts = connection.execute("SELECT number, idx, row_json FROM attempt ORDER BY number").fetchall()
            results = connection.execute("SELECT COUNT(*) FROM result").fetchone()[0]
        if (checkpoint.stat().st_mtime_ns != inputs.sources[str(checkpoint)]["mtime_ns"] or
                any(p.is_file() and p.stat().st_size for p in (wal, journal))):
            inputs.issues.append(f"{checkpoint}: checkpoint changed or has a non-empty sidecar")
            missing_checkpoints.append(dict(path=str(checkpoint), run_path=str(run_path),
                                            model=model, source=source,
                                            reported_failed=run.get("counts", {}).get("failed")))
            continue
        run_usage, failed_count = Counter(), 0
        for number, index, payload in attempts:
            row = json.loads(payload)
            usage = row.get("usage") or {}
            run_usage.update(rb.usage_counts(usage))
            if row.get("error") is None:
                continue
            failed_count += 1
            fields, status = normalize(model, usage, prompt_transport=run.get("prompt_transport", ""))
            _, _, cost = price_call(model, fields, rates)
            if model.startswith("claude-") and fields["cache_write_tokens"]:
                cost = None  # Attempt counters do not identify the write duration.
            error = row["error"]
            failures.append(dict(
                checkpoint=str(checkpoint.relative_to(EXP)),
                attempt=number, checkpoint_index=index, source=source,
                cohort=classify(source, benchmark, row["view"], suite),
                benchmark=benchmark, model=model, item_id=row["item_id"], view=row["view"],
                completed_utc=row.get("completed_utc"), seconds=row.get("seconds"), error=error,
                timeout=error.startswith("client timed out"), raw_usage=usage,
                usage_status=status, observed_list_price_usd=str(cost) if cost is not None else None,
            ))
        prediction_source = inputs.sources.get(str(prediction), {})
        checks = {
            "attempts": run.get("attempts") == len(attempts),
            "answered": run.get("counts", {}).get("answered") == results,
            "failed": run.get("counts", {}).get("failed") == failed_count,
            "usage": run.get("usage") == dict(run_usage),
            "predictions_sha256": bool(prediction_source and
                                       run.get("predictions_sha256") == prediction_source["sha256"]),
        }
        reconciled.append(dict(run_path=str(run_path.relative_to(EXP)), attempts=len(attempts),
                               failed=failed_count, checks=checks))
        if not all(checks.values()):
            inputs.issues.append(f"{run_path}: checkpoint reconciliation failed for "
                                 + ", ".join(k for k in checks if not checks[k]))
    return failures, reconciled, missing_checkpoints


def failure_stats(rows):
    usage = Counter()
    for row in rows:
        usage.update(rb.usage_counts(row["raw_usage"]))
    priced = [Decimal(r["observed_list_price_usd"]) for r in rows if r["observed_list_price_usd"] is not None]
    return dict(
        failed_attempts=len(rows), timed_out_attempts=sum(r["timeout"] for r in rows),
        failed_attempts_no_usage=sum(not r["raw_usage"] for r in rows),
        failed_attempts_recorded_zero=sum(bool(r["raw_usage"]) and not any(rb.usage_counts(r["raw_usage"]).values()) for r in rows),
        failed_attempts_positive_usage=sum(any(rb.usage_counts(r["raw_usage"]).values()) for r in rows),
        failed_attempts_usage_json=json.dumps(dict(usage), sort_keys=True, separators=(",", ":")),
        failed_attempts_observed_cost_usd=sum(priced) if priced else None,
    )


def percentile(ordered, q):
    if not ordered:
        return None
    index = Decimal(len(ordered) - 1) * Decimal(q)
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (index - lo) * (ordered[hi] - ordered[lo])


def values(rows, field):
    return [row[field] for row in rows if row[field] is not None]


def costs(rows):
    return values(rows, "cost_usd")


def median(numbers):
    return stats.median(numbers) if numbers else None


def cost_stats(rows):
    amounts = sorted(costs(rows))
    q1, q3 = percentile(amounts, ".25"), percentile(amounts, ".75")
    observed = sum(amounts) if amounts else None
    return dict(
        calls=len(rows), calls_with_cost=len(amounts),
        calls_without_complete_usage=sum(row["usage_status"] != "complete" for row in rows),
        calls_with_error=sum(bool(row["error"]) for row in rows),
        calls_unparseable=sum(bool(row["unparseable"]) for row in rows),
        calls_tool_flagged=sum(bool(row["tool_use"]) for row in rows),
        calls_opus_5_fallback=sum(row["claude_fallback_call"] for row in rows),
        median_cost_usd=median(amounts), mean_cost_usd=observed / len(amounts) if amounts else None,
        cost_q1_usd=q1, cost_q3_usd=q3, cost_iqr_usd=q3 - q1 if amounts else None,
        total_cost_usd=observed if amounts and len(amounts) == len(rows) else None,
        observed_cost_subtotal_usd=observed,
        median_seconds=median(values(rows, "seconds")),
    )


def token_stats(rows):
    fields = {}
    for key in TOKEN_FIELDS:
        tokens = values(rows, key)
        fields[f"n_{key}"] = len(tokens)
        fields[f"median_{key}"] = median(tokens)
        fields[f"mean_{key}"] = stats.fmean(tokens) if tokens else None
    return fields


def cohort_total(rows):
    amounts = costs(rows)
    return sum(amounts) if amounts and len(amounts) == len(rows) else None


def unique_items(rows):
    key = lambda row: (row["benchmark"], row["item_id"])
    counts = Counter(map(key, rows))
    return {key(row): row for row in rows if counts[key(row)] == 1 and row["cost_usd"] is not None}


def summaries(calls, failures):
    by_model = defaultdict(list)
    by_benchmark = defaultdict(list)
    for row in calls:
        cohort, model, benchmark = (row[k] for k in ("cohort", "model", "benchmark"))
        by_model[cohort, model].append(row)
        by_benchmark[cohort, model, benchmark].append(row)
    available = {model: unique_items(by_model["with_record", model]) for model in MODELS}
    shared = set.intersection(*(set(rows) for rows in available.values()))
    shared = {key for key in shared if len({available[m][key]["prompt_sha256"] for m in MODELS}) == 1
              and all(available[m][key]["prompt_status"] == "hash_verified" for m in MODELS)}
    shared_benchmark_n = Counter(b for b, _ in shared)
    failed_by_model = defaultdict(list)
    failed_by_benchmark = defaultdict(list)
    for row in failures:
        key = (row["cohort"], row["model"])
        failed_by_model[key].append(row)
        failed_by_benchmark[*key, row["benchmark"]].append(row)
    benchmark_rows = []
    model_rows = []
    for cohort in COHORTS:
        for model in MODELS:
            rows = by_model[cohort, model]
            benchmark_summaries = []
            for benchmark in sorted({row["benchmark"] for row in rows} |
                                    {row["benchmark"] for row in failed_by_model[cohort, model]}):
                subset = by_benchmark[cohort, model, benchmark]
                benchmark_summaries.append(dict(
                    cohort=cohort, model=model, benchmark=benchmark, in_main_suite=cohort != "out_of_suite_control",
                    sources=";".join(sorted({r["source"] for r in subset})),
                    **cost_stats(subset), **token_stats(subset),
                    **failure_stats(failed_by_benchmark[cohort, model, benchmark]),
                ))
            benchmark_rows.extend(benchmark_summaries)
            totals = [r["total_cost_usd"] for r in benchmark_summaries if r["total_cost_usd"] is not None]
            forty = [r["total_cost_usd"] for r in benchmark_summaries
                     if r["total_cost_usd"] is not None and r["calls"] == 40]
            matched_costs = [available[model][key]["cost_usd"] for key in sorted(shared)] if cohort == "with_record" else []
            matched_forty = defaultdict(Decimal)
            if cohort == "with_record":
                for key in sorted(shared):
                    if shared_benchmark_n[key[0]] == 40:
                        matched_forty[key[0]] += available[model][key]["cost_usd"]
            model_rows.append(dict(
                cohort=cohort, model=model, benchmarks=len(benchmark_summaries),
                benchmarks_with_complete_cost=len(totals), full_40_call_benchmarks_with_cost=len(forty),
                **cost_stats(rows), **token_stats(rows),
                **failure_stats(failed_by_model[cohort, model]),
                median_benchmark_total_usd=median(totals),
                median_full_40_call_benchmark_total_usd=median(forty),
                shared_all_seven_calls=len(matched_costs), shared_all_seven_median_cost_usd=median(matched_costs),
                shared_all_seven_total_usd=sum(matched_costs) if matched_costs else None,
                shared_all_seven_full_40_benchmarks=len(matched_forty),
                shared_all_seven_median_full_40_benchmark_usd=median(list(matched_forty.values())),
            ))
    return model_rows, benchmark_rows, by_model, available, shared


def regress(rows, *, no_tools=True):
    pairs = [(r["prompt_chars"], r["stored_total_input_tokens"]) for r in rows
             if (not no_tools or r["tool_steps"] == 0)
             and None not in (r["prompt_chars"], r["stored_total_input_tokens"])]
    if len(pairs) < 3:
        raise ValueError("fewer than three observations with prompt length and total input")
    x_mean, y_mean = map(stats.fmean, zip(*pairs))
    xx = math.fsum((x - x_mean)**2 for x, _ in pairs)
    yy = math.fsum((y - y_mean)**2 for _, y in pairs)
    if not xx or not yy:
        raise ValueError("no variation in prompt length or total input")
    slope = math.fsum((x - x_mean) * (y - y_mean) for x, y in pairs) / xx
    intercept = y_mean - slope * x_mean
    residuals = [(x, y - (intercept + slope * x)) for x, y in pairs]
    r2 = 1 - math.fsum(res**2 for _, res in residuals) / yy
    normal_0 = abs(math.fsum(res for _, res in residuals))
    normal_x = abs(math.fsum((x - x_mean) * res for x, res in residuals))
    if not (all(map(math.isfinite, (intercept, slope, r2))) and
            normal_0 <= 1e-10 * max(abs(y_mean) * len(pairs), 1) and
            normal_x <= 1e-10 * max(math.sqrt(xx * yy), 1)):
        raise ValueError("non-finite fit or OLS normal equations failed")
    return dict(calls=len(pairs), intercept=intercept, slope=slope, r2=r2,
                median_intercept_share=median([intercept / y for _, y in pairs if y > 0]),
                min_prompt_chars=min(x for x, _ in pairs), max_prompt_chars=max(x for x, _ in pairs),
                max_total_input_tokens=max(y for _, y in pairs),
                normal_equation_residual_sum=normal_0, normal_equation_centered_x_residual_sum=normal_x)


def budget_comparison(inputs, by_model):
    path = MS / "data/client_budgets.csv"
    data = inputs.read(path, "comparison with existing client budget table")
    if data is None:
        return {}
    baseline = {row["model"]: row for row in csv.DictReader(io.StringIO(data.decode()))}
    result = {}
    for model in MODELS:
        rows = by_model["with_record", model]
        raw = [json.loads(row["raw_usage_json"]) or {} for row in rows]
        seconds = values(rows, "seconds")
        old_cached = (
            values(rows, "cache_read_tokens") if model.startswith("claude-") else
            [u["cached_input_tokens"] for u in raw if u.get("cached_input_tokens")]
        )
        old_reasoning = [u["reasoning_output_tokens"] for u in raw if u.get("reasoning_output_tokens")]
        recalculated = {
            "record_calls": len(rows),
            "median_seconds": round(median(seconds), 1) if seconds else None,
            "max_seconds": round(max(seconds), 1) if seconds else None,
            "median_visible_chars": median(values(rows, "visible_chars")),
            "median_total_input_tokens": median(
                [u["input_tokens"] for u in raw if u.get("input_tokens")]
                if model.startswith("gemini-") else values(rows, "stored_total_input_tokens")
            ),
            "median_cached_tokens": median(old_cached),
            "median_output_tokens": median([u["output_tokens"] for u in raw if u.get("output_tokens")]),
            "median_reasoning_tokens": median(old_reasoning),
            "max_reasoning_tokens": max(old_reasoning, default=None),
        }
        comparison = {}
        for key, new in recalculated.items():
            old = baseline.get(model, {}).get(key)
            old = float(old) if old not in (None, "") else None
            comparison[key] = dict(existing=old, reconstructed=new, match=old == new)
        result[model] = comparison
    return result


def dollar(value, places=5):
    return "—" if value is None else f"${value:,.{places}f}"


def fmt(value, places=0):
    return "—" if value is None else f"{value:,.{places}f}"


def markdown_table(headings, rows):
    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([row(headings), row(["---"] * len(headings)), *(row(values) for values in rows)])


def cache_write_bounds(calls, rates):
    by_cohort = defaultdict(list)
    for row in calls:
        if row["model"].startswith("gpt-") and row["cost_usd"] is not None:
            by_cohort[row["cohort"], row["model"]].append(row)
    result = []
    for (cohort, model), rows in sorted(by_cohort.items()):
        extra = {}
        for label, component in (("30m", "cache_write"), ("12h", "cache_write_12h")):
            extra[label] = sum(
                row["uncached_input_tokens"]
                * (rates[model, row["price_tier"], component] - rates[model, row["price_tier"], "uncached_input"])
                / 1_000_000 for row in rows
            )
        result.append(dict(cohort=cohort, model=model, calls=len(rows), writes=sum(values(rows, "cache_write_tokens")),
                           observed=sum(costs(rows)), extra_30m=extra["30m"], extra_12h=extra["12h"]))
    return result


def failed_attempt_table(failures):
    table = []
    for model in MODELS:
        subset = [r for r in failures if r["model"] == model]
        summary = failure_stats(subset)
        usage = json.loads(summary["failed_attempts_usage_json"])
        fields, _ = normalize(model, usage)
        table.append([model, *(fmt(summary[f]) for f in (
            "failed_attempts", "timed_out_attempts", "failed_attempts_no_usage",
            "failed_attempts_recorded_zero", "failed_attempts_positive_usage",
        )), *(fmt(fields[f"{f}_tokens"]) for f in COMPONENTS),
                      fmt(fields["reasoning_tokens"]), dollar(summary["failed_attempts_observed_cost_usd"], 5)])
    return markdown_table(
        ("Model", "Failed", "Timed out", "No usage", "Zero usage", "Positive usage",
         "Uncached input", "Cache write", "Cache read", "Output", "Reasoning", "Observed USD"), table
    )


def report(calls, prices, model_rows, benchmark_rows, fits, by_model, shared, checks):
    record = [r for r in model_rows if r["cohort"] == "with_record"]
    removed = [r for r in model_rows if r["cohort"] == "record_removed"]
    controls = [r for r in benchmark_rows if r["cohort"] == "out_of_suite_control"]
    n_record = sum(r["calls"] for r in record)
    n_shared = len(shared)
    removed_by_source = Counter(r["source"] for r in calls if r["cohort"] == "record_removed")
    record_calls = by_model_rows(calls, "with_record")
    n_bench = len({r["benchmark"] for r in record_calls})
    n_shared_bench = len({b for b, _ in shared})
    suite_total = sum(costs(record_calls))
    outside = by_model_rows(calls, "out_of_suite_control")
    missing_usage = [r for r in calls if r["usage_status"] != "complete"]
    without_cost = [r for r in calls if r["cost_usd"] is None]
    short_samples = {r["benchmark"]: r["calls"] for r in benchmark_rows
                     if r["cohort"] == "with_record" and r["calls"] != 40}
    short_text = ", ".join(f"`{b}` ({n})" for b, n in sorted(short_samples.items()))
    price_index = {(r["model"], r["tier"], r["component"]): r for r in prices}
    price_rows = []
    for model in (*MODELS, FALLBACK):
        tiers = list(dict.fromkeys(r["tier"] for r in prices if r["model"] == model))
        for tier in tiers:
            parts = [price_index[model, tier, component] for component in COMPONENTS]
            one_hour = price_index.get((model, tier, "cache_write_1h"), {})
            label = f"{model} (fallback)" if model == FALLBACK else model
            price_rows.append([label, tier.replace("_", " "),
                               dollar(parts[0]["usd_per_unit"], 3), dollar(parts[1]["usd_per_unit"], 3),
                               dollar(one_hour.get("usd_per_unit"), 3),
                               *(dollar(r["usd_per_unit"], 3) for r in parts[2:]),
                               f"[Official pricing]({parts[0]['source_url']})"])
    summary = markdown_table(
        ("Model", "Benchmarks", "Calls", "Priced", "Opus 5 fallbacks", "Median USD",
         "Mean USD", "Q1–Q3 USD", "Median 40-call benchmark", "Total USD", "Median s"),
        [[r["model"], r["benchmarks"], fmt(r["calls"]), fmt(r["calls_with_cost"]),
          fmt(r["calls_opus_5_fallback"]),
          dollar(r["median_cost_usd"]), dollar(r["mean_cost_usd"]),
          f"{dollar(r['cost_q1_usd'])}–{dollar(r['cost_q3_usd'])}",
          dollar(r["median_full_40_call_benchmark_total_usd"], 4), dollar(r["total_cost_usd"], 2),
          fmt(r["median_seconds"], 1)] for r in record],
    )
    matched = markdown_table(
        ("Model", "Median USD", "Median 40-call benchmark", "Total USD"),
        [[r["model"], dollar(r["shared_all_seven_median_cost_usd"]),
          dollar(r["shared_all_seven_median_full_40_benchmark_usd"], 4),
          dollar(r["shared_all_seven_total_usd"], 2)] for r in record],
    )
    token_table = markdown_table(
        ("Model", "Uncached input", "Cache write", "Cache read", "Output", "Total input", "Reasoning"),
        [[r["model"], *(f"{fmt(r[f'median_{key}'], 1)} / {fmt(r[f'mean_{key}'], 1)}"
                        if r[f"n_{key}"] else "—" for key in TOKEN_FIELDS)] for r in record],
    )
    regression = markdown_table(
        ("Model", "Fitted calls", "Intercept tokens", "Tokens per character", "R²", "Median intercept share"),
        [[model, fmt(fit["calls"]), fmt(fit["intercept"], 2), fmt(fit["slope"], 6), fmt(fit["r2"], 4),
          f"{fit['median_intercept_share']:.2%}" if fit["median_intercept_share"] is not None else "—"]
         if "error" not in fit else [model, "—", "—", "—", "—", fit["error"]]
         for model, fit in fits.items()],
    )
    removed_table = markdown_table(
        ("Model", "Calls", "Priced", "Opus 5 fallbacks", "Median USD", "Total USD", "Paired calls",
         "Paired record total USD", "Paired control total USD"),
        [[r["model"], fmt(r["calls"]), fmt(r["calls_with_cost"]), fmt(r["calls_opus_5_fallback"]),
          dollar(r["median_cost_usd"]), dollar(r["total_cost_usd"], 2), fmt(r["paired_calls"]),
          dollar(r["paired_record_total_usd"], 2), dollar(r["paired_control_total_usd"], 2)] for r in removed],
    )
    control_table = markdown_table(
        ("Source", "Benchmark", "Model", "Calls", "Median USD", "Total USD"),
        [[r["sources"], r["benchmark"], r["model"], r["calls"],
          dollar(r["median_cost_usd"]), dollar(r["total_cost_usd"], 2)] for r in controls],
    )
    claude = [r for r in calls if r["claude_usage_by_served_model_json"]]
    fallback = [r for r in claude if r["claude_fallback_call"]]
    iteration_rows = [r for r in fallback if r["claude_usage_source"] == "assistant_usage_iterations"]
    terminal_delta = sum(r["cost_usd"] - r["claude_terminal_list_price_usd"] for r in iteration_rows)
    client_diff = [r for r in claude if r["claude_terminal_price_differences_json"]]
    client_delta = sum(r["claude_terminal_list_price_usd"] - r["claude_terminal_client_cost_usd"]
                       for r in client_diff)
    differences = Counter(r["claude_fallback_call"] for r in claude if not r["stored_and_priced_components_equal"])
    bounds = markdown_table(
        ("Condition", "Model", "Calls", "Client write tokens", "Observed USD", "30-minute extra USD",
         "30-minute ceiling USD", "12-hour extra USD", "12-hour ceiling USD"),
        [[r["cohort"], r["model"], fmt(r["calls"]), fmt(r["writes"]), dollar(r["observed"], 2),
          dollar(r["extra_30m"], 2), dollar(r["observed"] + r["extra_30m"], 2),
          dollar(r["extra_12h"], 2), dollar(r["observed"] + r["extra_12h"], 2)]
         for r in checks["gpt_cache_write_bounds"]],
    )
    tool_loops = [r for r in record_calls if (r["tool_steps"] or 0) > 0]
    tool_table = markdown_table(
        ("Model", "Benchmark", "Item", "Tool steps", "Input", "Cache read", "Output", "USD"),
        [[r["model"], r["benchmark"], r["item_id"], r["tool_steps"], fmt(r["total_input_tokens"]),
          fmt(r["cache_read_tokens"]), fmt(r["output_tokens"]), dollar(r["cost_usd"])] for r in tool_loops],
    )
    failures = checks["failed_attempts"]
    n_timeouts = sum(r["timeout"] for r in failures)
    n_no_usage = sum(not r["raw_usage"] for r in failures)
    n_zero_usage = sum(bool(r["raw_usage"]) and not any(r["raw_usage"].values()) for r in failures)
    n_positive = sum(any(r["raw_usage"].values()) for r in failures)
    observed_failures = sum(Decimal(r["observed_list_price_usd"]) for r in failures
                            if r["observed_list_price_usd"] is not None)
    run_checks = checks["checkpoint_reconciliation"]
    n_reconciled = sum(all(r["checks"].values()) for r in run_checks)
    run_missing = checks["runs_without_checkpoint_evidence"]
    missing_checkpoints_text = (
        f"Another {len(run_missing)} runs lack usable checkpoint evidence. Their paths and available "
        "run-summary counts are in the validation record." if run_missing else ""
    )
    intercepts = {model: fit.get("intercept") for model, fit in fits.items()}

    def intercept_range(models):
        coefficients = [intercepts[model] for model in models]
        if None in coefficients:
            return "unavailable"
        return f"{min(coefficients) / 1_000:.2f}–{max(coefficients) / 1_000:.2f} thousand"
    usage_examples = []
    for model in (MODELS[0], MODELS[2], MODELS[4]):
        example = next((r for r in by_model["with_record", model]
                        if (r["benchmark"], r["item_id"]) == ("w8-proteingym-substitutions", "u001")), None)
        if example:
            pretty = json.dumps(json.loads(example["raw_usage_json"]), sort_keys=True)
            usage_examples.append(f"- `{model}` at `{example['prediction_path']}:{example['prediction_line']}`\n"
                                  f"  `{pretty}`")
    covered = "All eight models have published model rates." if all(r["calls_with_cost"] for r in record) else (
        "See the per-call and price tables for unavailable costs."
    )
    usage_text = ("Every stored call has the usage counters required for token pricing." if not missing_usage else
                  f"{len(missing_usage):,} calls have missing or unusable usage. See the source rows below.")
    usage_issues = "\n".join(f"- `{EXP / r['prediction_path']}:{r['prediction_line']}` "
                            f"({r['item_id']}, {r['usage_status']})" for r in missing_usage)
    unpriced_text = (f"The observed suite subtotal is **{dollar(suite_total, 2)}** across calls with a price."
                     if any(r["cost_usd"] is None for r in record_calls) else
                     f"The with-record suite total is **{dollar(suite_total, 2)}**.")
    count_note = ("This matches the expected count." if n_record == EXPECTED else
                  f"The with-record count differs from the expected {EXPECTED:,} by {n_record - EXPECTED:+,}.")
    image_gaps = sorted({Path(p).parents[2].name for p, entry in checks["missing_inputs"].items()
                         if entry["purpose"] == "with_record coverage" and "/runs/gemini-" in p})
    other_missing = [p for p, entry in checks["missing_inputs"].items()
                     if entry["purpose"] not in {"control coverage", "with_record coverage"}
                     or entry["purpose"] == "with_record coverage" and "/runs/gemini-" not in p]
    missing_text = "\n".join(f"- `{p}`" for p in other_missing)
    budget_match = sum(c["match"] for fields in checks["client_budget_comparison"].values() for c in fields.values())
    budget_checks = sum(map(len, checks["client_budget_comparison"].values()))
    missing_cost_text = f"{len(without_cost):,} stored calls lack a cost." if without_cost else "Every stored call was priced."
    record_hash_failures = sum(r["prompt_status"] != "hash_verified" for r in record_calls)
    hash_text = (f"{record_hash_failures:,} with-record calls lack a verified prompt hash and are excluded from OLS."
                 if record_hash_failures else "All with-record prompt joins passed the hash check.")
    high_shares = [model for model, fit in fits.items()
                   if fit.get("median_intercept_share") is not None and fit["median_intercept_share"] > 1]
    fit_notes = []
    if high_shares:
        fit_notes.append(f"For {', '.join(high_shares)}, the fitted intercept exceeds the observed median input. "
                         "The resulting ratio above 100% reflects the limits of interpreting the intercept as a share.")
    return f"""# API list-price cost of RawSci-Bench answers

The stored predictions contain **{n_record:,} with-record calls** across
{n_bench} benchmarks. {count_note} {unpriced_text}
These dollar amounts apply
standard API rates to token usage recorded by the subscription clients.
The primary metric is exploratory median USD per with-record call.
The inclusion rule and fitting criteria are in the
[original plan](ANALYSIS_PLAN.md) and [revision plan](REVISION_PLAN.md).

## Per-call cost and latency

Full-run totals cover each model's observed benchmark set. The 40-call column
takes the median across benchmarks with
40 stored calls and complete pricing. The CSV also gives the median across all
fully priced benchmarks, including smaller samples. Quartiles use linear
interpolation.

{summary}

The four Claude and GPT models covered all 54 benchmarks. The three Gemini
models covered 45 text benchmarks each. The benchmarks with fewer than 40 calls
per participating model are {short_text}, matching the stored prompt sets.
The nine image benchmarks with no Gemini with-record predictions are
{", ".join(f"`{b}`" for b in image_gaps)}.

## Matched costs

Each model contributes the same {n_shared:,} hash-verified prompts from
{n_shared_bench} benchmarks. The benchmark median uses the
{record[0]['shared_all_seven_full_40_benchmarks']} benchmarks with 40 common
answers. This comparison holds the evaluated items fixed across models.

{matched}

## Standard API prices

Rates are USD per million billed tokens and were checked on November 29, 2026.
{covered} The [price CSV](model_prices.csv) gives the developer URLs, quoted
price cells, units, and applicable conditions. OpenAI's short tier runs through
272,000 input tokens, including cached input and cache writes. Anthropic
applies the same per-token rates across the context window for these Claude
models. Google lists medium as a thinking level of
each underlying model and publishes the same per-token rate across thinking
levels. Gemini 3.8 Flash uses rates valid through December 31, 2026.
[Google thinking levels]({GOOGLE_THINKING})

{markdown_table(("Model", "Context tier", "Input", "5- or 30-minute write", "1-hour write", "Cache read", "Output", "Source"), price_rows)}

From January 1, 2027, Gemini 3.8 Flash lists standard rates of $1.50 for
input, $0.15 for cached input, and $7.50 for output including thinking per
million tokens. Explicit cache storage is $1.00 per million token-hours.
[Google Flash pricing]({GOOGLE_URL}#gemini-3.8-flash)

Gemini Neon and Hydrogen support implicit caching only. Flash also lists
explicit cache storage per token-hour. The stored records contain a cache-read
counter and no cache-storage duration. The calculation prices the observed
token components. It excludes explicit storage and any per-tool charges.

## Claude cache duration and fallback costs

Claude Code requests a one-hour cache for main-conversation requests within
the included subscription usage, including non-interactive `-p` runs. The
matched runner logs report {sum(values(claude, 'cache_write_1h_tokens')):,}
one-hour and {sum(values(claude, 'cache_write_5m_tokens')):,} five-minute
write tokens across {len(claude):,} priced Claude calls within the eight-model
analysis. These are part of the 12,553 Claude rows linked in the wider
attribution check. Each cost uses the recorded split for the serving model.
[Claude Code cache duration]({CLAUDE_TTL}) ·
[row-to-session links](../served_model/claude_row_links.csv.gz) ·
[session evidence](../served_model/claude_sessions.jsonl.gz)

Claude Code switched to Opus 5 after a recorded refusal in {len(fallback):,}
stored calls. The cost of both models stays under the requested model in
the tables. For {len(iteration_rows):,} sessions the logs contain
per-attempt `usage.iterations` counters. Anthropic defines them as the
billing record for server-side fallback. The calculation uses those counters
along with any preceding assistant messages in the same call. This changes
the list-price subtotal by {terminal_delta:+.5f} USD relative to the terminal
per-model counters. The remaining {len(fallback) - len(iteration_rows):,}
fallbacks use terminal `cost-state.modelUsage` counters. The priced counters
differ from the stored aggregate in {differences[True]:,} fallback calls and
{differences[False]:,} single-model calls. Separate helper usage falls outside
the priced call. The call CSV gives the selected counter source, the component
costs, and the terminal-only list-price estimate.
[Anthropic per-attempt billing]({CLAUDE_FALLBACK_BILLING}) ·
[Served-model report](../served_model/REPORT.md) ·
[fallback row list](../served_model/served_model_mismatch.csv) ·
[Anthropic model pricing]({CLAUDE_URL}#model-pricing)

Claude Code's terminal dollar estimates in {len(client_diff):,} fallback
sessions are {dollar(client_delta, 5)} below the list price of the terminal
token counters. The terminal counters and assistant messages record
one-hour writes in those sessions. List-price costs use the logged token
counters and published rates.

## Codex cache-write sensitivity

The stored Codex usage reports zero cache-write tokens. The bounds below
reprice every reported uncached token as a cache write at the indicated
duration and hold the cache-read and output components fixed. The 12-hour
rate gives the higher ceiling across the two published durations.
[OpenAI standard rates]({OPENAI_URL})

{bounds}

## Client usage counters

For each call, multiply uncached input, cache writes, cache reads, and output
by their published rates and sum the four components. Claude costs use
the matched session counters. Codex and Antigravity costs use the stored
prediction counters. Source examples below give paths relative
to the [experiment directory](<{EXP.as_posix()}>).

- **Claude Code.** `input_tokens` is uncached input.
  `cache_creation_input_tokens` and `cache_read_input_tokens` are disjoint
  additions. `output_tokens` includes billed thinking. The saved prediction
  usage has no separate thinking counter.
  [Anthropic pricing]({CLAUDE_URL}) · [Anthropic thinking usage]({CLAUDE_THINKING})
- **Codex.** `input_tokens` includes `cached_input_tokens` and
  `cache_write_input_tokens`. Subtract both for uncached input.
  `reasoning_output_tokens` is the reasoning part of `output_tokens`.
  [Codex JSON schema]({CODEX_USAGE}) · [OpenAI cache accounting]({OPENAI_CACHE})
  · [OpenAI reasoning usage]({OPENAI_REASONING})
- **Antigravity CLI.** `input_tokens` is uncached input and
  `cache_read_tokens` is added for total input. `output_tokens` includes
  `thinking_tokens`. Each stored Gemini row satisfies
  `total_tokens = input_tokens + output_tokens`, including rows where cache
  reads exceed the raw input counter. The client total therefore omits
  cache-read tokens. The ledger has no separate implicit cache-write charge.
  [Google Antigravity JSON output]({AGY_USAGE})

{chr(10).join(usage_examples)}

The following cells give median / mean tokens per with-record call. Reported
zeros enter means and medians. A dash indicates a counter absent from the
stored schema.

{token_table}

The existing `data/client_budgets.csv` was produced by
`exp1/audit_supplements.py`. The inspected `analysis/build_tables.py` handles
the manuscript comparison tables. The legacy counter rules reproduce
{budget_match} of {budget_checks} checked cells across the eight models.
The cost ledger prices Claude from its matched session counters, retains the
GPT input definition, adds Gemini cache reads to Gemini total input, retains
reported zero reasoning counts, and includes the Gemini `thinking_tokens`
counter. These accounting changes explain why the new token summaries differ
from the old budget table.

## Input tokens and prompt length

Ordinary least squares regresses the stored total input counter on Unicode
character count of the hash-matched stored prompt. Each model uses its
with-record calls with `tool_steps == 0`. For Claude the stored total is the
sum of the uncached, write and read components before pricing.
The intercept share is the median of intercept divided by observed total input
over the fitted calls with positive total input.

{regression}

Fitted intercepts are {intercept_range(MODELS[:2])} input tokens per call
for Claude Code, {intercept_range(MODELS[2:4])} for Codex, and
{intercept_range(MODELS[4:])} for the Antigravity CLI. The intercept is the
fitted value at zero prompt characters. It can reflect
client context, caching patterns, input supplied outside the stored prompt
text, and differences in token density across tasks. For image calls the
character count includes text descriptions and excludes image pixels, while
usage includes the model's billed input. The intercept measures a regression
relationship and cannot identify the number of tokens in client-added text.
{" ".join(fit_notes)}

The {len(tool_loops)} Gemini 3.8 Flash calls below have cumulative usage from
multi-turn tool loops. They contribute {dollar(sum(costs(tool_loops)), 5)} to
the with-record token cost and are excluded from the fit. Total input
includes cache reads.
[Independent tool-loop check](verify_scratch/skeptic1_flash_cumtool/repro_out.json)

{tool_table}

## Record-removed costs

The in-suite record-removed condition combines
{removed_by_source[MAIN]:,} non-record calls from `conversions` and
{removed_by_source[REMOVED]:,} calls from `removed/conversions` for
{dollar(cohort_total(by_model_rows(calls, 'record_removed')), 2)} in total.
Rows with zero calls indicate unavailable run coverage.
Paired totals use the same model, benchmark, and item in the with-record
and control sets with pricing available for both. Client settings and cache
state can vary across calls.

{removed_table}

## Out-of-suite controls

The separate control runs contributed {len(outside):,} stored calls across
{len({r['benchmark'] for r in outside})} benchmarks for
{dollar(cohort_total(outside), 2)} at list price. The table covers the eight
models specified for this cost analysis.

{control_table}

## Failed attempts

The checkpoint databases record {len(failures):,} failed attempts, including
{n_timeouts:,} timeouts. Of those, {n_no_usage:,} have no usage counters,
{n_zero_usage:,} carry explicit zero counters, and {n_positive:,} have
positive recorded usage worth {dollar(observed_failures, 5)} at list price.
These amounts are separate from the stored-answer totals and medians. For
attempts without counters the available run and checkpoint records provide
no evidence of which were billed. The timeout path can end before the client
reports usage. The validation record lists each failed attempt by checkpoint
and attempt number and gives the error, counters, and observed list-price
amount when available.

{failed_attempt_table(failures)}

{n_reconciled} of {len(run_checks)} readable checkpoint runs reconciled with
the run summary for attempts, results, failures, usage, and prediction digest.
{missing_checkpoints_text}

## Coverage and verification

{usage_text} {missing_cost_text}
Calls with reported
errors, unparseable answers, or tool use remain in the accounting whenever
their usage supports it. The ledger contains
{sum(bool(r['error']) for r in calls):,} errors and
{sum(bool(r['unparseable']) for r in calls):,} unparseable responses.
{hash_text}

{usage_issues}

Missing prediction paths are recorded in [validation.json](validation.json)
with their requested cohort. The absent runs have no stored calls to price.

{missing_text}

[Change breakdown and rank checks](CHANGES.md) compare the corrected outputs
with the preserved [first version](v1/REPORT.md).

[Call costs](call_costs.csv.gz) include source paths and line numbers, client
usage, normalized tokens, price tiers, and component costs.
[Model summaries](model_costs.csv) and
[benchmark summaries](model_costs_by_benchmark.csv) retain denominator counts.
[Validation](validation.json) records input hashes and timestamps, arithmetic
checks, fit diagnostics, and output hashes.
"""


def by_model_rows(calls, cohort):
    return [row for row in calls if row["cohort"] == cohort]


def cost_metrics(rows, field="cost_usd"):
    amounts = values(rows, field)
    by_benchmark = defaultdict(list)
    for row in rows:
        by_benchmark[row["benchmark"]].append(row[field])
    full = [sum(group) for group in by_benchmark.values() if len(group) == 40 and None not in group]
    return median(amounts), median(full), sum(amounts) if amounts else None


def revision_comparison(inputs, calls, fits):
    path = OUT / "v1/call_costs.csv.gz"
    data = inputs.read(path, "preserved call ledger")
    old = {}
    if data:
        for row in csv.DictReader(io.StringIO(gzip.decompress(data).decode())):
            key = (row["prediction_path"], int(row["prediction_line"]))
            row["cost_usd"] = Decimal(row["cost_usd"]) if row["cost_usd"] else None
            row["cohort"] = ("with_record" if row["cohort"] == "with_record" else
                             "record_removed" if row["in_main_suite"] == "True" else "out_of_suite_control")
            old[key] = row
    live = {(r["prediction_path"], r["prediction_line"]): r for r in calls}
    for key in old.keys() & live.keys():
        for column in ("model", "benchmark", "item_id", "view", "prompt_sha256", "completed_utc", "raw_usage_json"):
            if old[key][column] != live[key][column]:
                raise ValueError(f"Preserved call identity or raw usage changed at {key}, field {column}")
    missing_rows = sorted(old.keys() - live.keys())
    if missing_rows:
        inputs.issues.append(f"{len(missing_rows):,} previously displayed calls are absent in the revised source rows")
    before = defaultdict(list)
    after = defaultdict(list)
    for rows, dest in ((old.values(), before), (calls, after)):
        for row in rows:
            dest[row["cohort"], row["model"]].append(row)

    staged_rows, removed_rows, outside_rows, comparisons = [], [], [], []
    for cohort in ("with_record", "record_removed", "out_of_suite_control"):
        for model in MODELS:
            prior, current = before[cohort, model], after[cohort, model]
            v1 = cost_metrics(prior)
            v2 = cost_metrics(current)
            comparisons.append(dict(cohort=cohort, model=model, v1_calls=len(prior), revised_calls=len(current),
                                    v1_metrics=v1, revised_metrics=v2))
            if model.startswith("claude-") and prior and all(
                    (r["prediction_path"], int(r["prediction_line"])) in live for r in prior):
                same_rows = [r for r in current if (r["prediction_path"], r["prediction_line"]) in old]
                stages = [
                    v1, cost_metrics(same_rows, "claude_all_at_requested_rate_5m_usd"),
                    cost_metrics(same_rows, "claude_all_at_requested_rate_usd"), cost_metrics(same_rows),
                ]
                deltas = [[new - previous if None not in (new, previous) else None
                           for new, previous in zip(stage, stages[i])]
                          for i, stage in enumerate(stages[1:])]
                staged_rows.append([cohort, model, *(f"{m:+.6f} / {b:+.6f} / {t:+.6f}"
                                                     if None not in (m, b, t) else "—"
                                                     for m, b, t in deltas)])
            if cohort == "record_removed":
                removed_rows.append([model, len(current), dollar(v1[0]), dollar(v2[0]),
                                     dollar(v1[1], 4), dollar(v2[1], 4),
                                     dollar(v1[2], 4), dollar(v2[2], 4)])
            if cohort == "out_of_suite_control" and (prior or current):
                outside_rows.append([model, len(prior), len(current), dollar(v1[0]), dollar(v2[0]),
                                     dollar(v1[1], 4), dollar(v2[1], 4),
                                     dollar(v1[2], 4), dollar(v2[2], 4)])

    def ranks(entries, index):
        amounts = [r[index] for r in entries.values() if r[index] is not None]
        return {model: 1 + sum(v < result[index] for v in amounts)
                for model, result in entries.items() if result[index] is not None}

    rank_rows = []
    rank_keys = ("median_answer", "median_40_answers", "total")
    for cohort in COHORTS:
        group = [r for r in comparisons if r["cohort"] == cohort]
        old_metrics = {r["model"]: r["v1_metrics"] for r in group}
        new_metrics = {r["model"]: r["revised_metrics"] for r in group}
        for i, metric in enumerate(rank_keys):
            old_ranks, new_ranks = ranks(old_metrics, i), ranks(new_metrics, i)
            for model in MODELS:
                rank_rows.append(dict(cohort=cohort, metric=metric, model=model,
                                      v1_rank=old_ranks.get(model), revised_rank=new_ranks.get(model)))
    benchmark_changes = []
    for cohort in COHORTS:
        old_bench, new_bench = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
        for source, dest in ((before, old_bench), (after, new_bench)):
            for model in MODELS:
                for row in source[cohort, model]:
                    dest[row["benchmark"]][model].append(row)
        for benchmark in sorted(old_bench.keys() | new_bench.keys()):
            old_totals = {m: (cohort_total(r),) for m, r in old_bench[benchmark].items()}
            new_totals = {m: (cohort_total(r),) for m, r in new_bench[benchmark].items()}
            old_ranks, new_ranks = ranks(old_totals, 0), ranks(new_totals, 0)
            for model in sorted(old_ranks.keys() | new_ranks.keys()):
                old_value, new_value = old_ranks.get(model), new_ranks.get(model)
                if old_value != new_value:
                    benchmark_changes.append(dict(cohort=cohort, benchmark=benchmark, model=model,
                                                  v1_rank=old_value, revised_rank=new_value,
                                                  v1_usd=old_totals.get(model, (None,))[0],
                                                  revised_usd=new_totals.get(model, (None,))[0]))
    table = markdown_table(
        ("Cohort", "Model", "Session counters at v1 rates", "Logged TTL", "Served-model rates"), staged_rows
    )
    control_table = markdown_table(
        ("Model", "Calls", "v1 median per call", "Revised median per call",
         "v1 median per 40 calls", "Revised median per 40 calls", "v1 total", "Revised total"), removed_rows
    )
    outside_table = markdown_table(
        ("Model", "v1 calls", "Revised calls", "v1 median per call", "Revised median per call",
         "v1 median per 40 calls", "Revised median per 40 calls", "v1 total", "Revised total"), outside_rows
    )
    model_rank_table = markdown_table(
        ("Model", "Median per answer rank", "Median per 40 answers rank", "Total rank"),
        [[model, *(f"{r['v1_rank']} → {r['revised_rank']}" for r in rank_rows
                    if r["cohort"] == "with_record" and r["model"] == model)] for model in MODELS],
    )
    try:
        flash_before = regress([r for r in calls if r["cohort"] == "with_record"
                                and r["model"] == "gemini-3.8-flash"], no_tools=False)
    except ValueError:
        flash_before = {}
    flash_after = fits["gemini-3.8-flash"]
    v1_with_record = sum(r["cost_usd"] for r in old.values() if r["cohort"] == "with_record" and r["cost_usd"] is not None)
    v2_with_record = sum(costs(by_model_rows(calls, "with_record")))
    count_new_controls = sum(live[key]["cohort"] == "out_of_suite_control" for key in live.keys() - old.keys())
    changed = Counter(r["cohort"] for r in benchmark_changes)
    report = f"""# Changes to the cost calculation

The with-record total moved from {dollar(v1_with_record, 4)} to
{dollar(v2_with_record, 4)} across the same {len(by_model_rows(calls, 'with_record')):,}
stored calls. The [first version](v1/REPORT.md) and its CSV files are preserved.

## Claude prices

Each cell gives the change in median per answer, median per 40-answer
benchmark, and total USD, in that order. The columns are sequential and
compare the same stored rows. Session-counter changes enter first, followed
by duration-specific write prices and the model-specific fallback prices.

{table}

1. The matched session logs supply the one-hour and five-minute counts.
   The logged TTL column gives the effect of correcting the write rate.
2. Session logs identify both models in each of the 325 Opus 5 fallback
   calls. The per-attempt usage is available in 79 sessions. The first
   column of deltas captures differences from the stored aggregate.
   The served-model column shows the effect of applying Opus 5 rates to
   its own usage. The first column also includes any counter discrepancies
   in single-model calls.

## Record-removed coverage

The v1 column pools both in-suite sources using the original prices.
The revision publishes a single pooled row per model and retains source
paths per call. It also lists {count_new_controls:,} additional calls
under the separate dedicated control root, outside the suite totals.

{control_table}

## Out-of-suite coverage

The before and after figures reflect the additional dedicated control runs.
The Claude rates also changed for the two controls already in v1.

{outside_table}

## Regression and pricing notes

3. Each regression uses only rows with zero tool steps. The Flash fit
   changes from {fmt(flash_before.get('calls'))} to {fmt(flash_after.get('calls'))}
   calls, from {fmt(flash_before.get('intercept'), 2)} to
   {fmt(flash_after.get('intercept'), 2)} intercept tokens, and from
   {fmt(flash_before.get('r2'), 4)} to {fmt(flash_after.get('r2'), 4)} in R².
   Its five tool loops remain in all cost summaries. Cost effect $0.
4. The table above gives the record-removed effect. The with-record
   denominator and costs are independent of the control grouping.
5. The Codex zero-write count is attributed to the client. The 30-minute
   and 12-hour ceilings in the report are sensitivity calculations.
   Cost effect $0.
6. The current Gemini 3.8 Flash rate ends December 31, 2026. The January
   rate is published in the report for reference. Cost effect $0.
7. The checkpoint analysis reports failed attempts and their observed
   list-price cost separately. They add $0 to stored-answer totals and
   medians. Billing is unknown for failures without usage.
8. The client figures describe fitted intercepts in tokens per call.
   Cost effect $0.

## Rank and display comparison

Ranks below are ascending in USD and describe the observed workload. All
eight models and all v1 calls remain displayed. The Claude changes above
explain the shifts in the with-record rankings.

{model_rank_table}

The validation record compares every displayed model across all three
metrics and lists every benchmark-level total rank or display change.
It contains {changed['with_record']} changed with-record benchmark-model
entries, {changed['record_removed']} in-suite record-removed entries, and
{changed['out_of_suite_control']} out-of-suite entries. With-record changes
come from the Claude repricing. The in-suite comparison uses the pooled
v1 calls. Out-of-suite additions come from the dedicated control root.
[Validation record](validation.json)
"""
    return report, dict(model_metrics=comparisons, model_ranks=rank_rows, benchmark_rank_or_display_changes=benchmark_changes,
                        v1_rows_matched=len(old.keys() & live.keys()), v1_rows_missing=missing_rows,
                        newly_displayed_calls=len(live.keys() - old.keys()))


def csv_bytes(rows):
    if not rows:
        return b""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def atomic_write(path, content):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main(*, paper_only=False):
    inputs = Inputs()
    if paper_only:
        from paper_suite import EXPERIMENT
        manifest = EXPERIMENT / "kept_v2_manifest.json"
    else:
        manifest = EXP / "kept_v2_manifest.json"
    manifest_data = inputs.read(manifest, "suite manifest")
    suite = json.loads(manifest_data)["main_36"] if manifest_data else []
    if len(suite) != len(set(suite)):
        raise ValueError(f"Duplicate benchmark ID in {manifest}")
    prices, rates = pricing()
    calls, expected_units, run_paths = read_calls(inputs, suite, rates)
    failures, checkpoint_checks, missing_checkpoints = read_failed_attempts(inputs, run_paths, suite, rates)
    model_rows, benchmark_rows, by_model, available, shared = summaries(calls, failures)
    for row in model_rows:
        model, cohort = row["model"], row["cohort"]
        if cohort != "record_removed":
            pairs = []
        else:
            controls = unique_items(by_model[cohort, model])
            pairs = [(available[model][key]["cost_usd"], controls[key]["cost_usd"])
                     for key in sorted(available[model].keys() & controls.keys())
                     if available[model][key]["prompt_status"] == "hash_verified"
                     and controls[key]["prompt_status"] == "hash_verified"]
        row.update(paired_calls=len(pairs),
                   paired_record_total_usd=sum(a for a, _ in pairs) if pairs else None,
                   paired_control_total_usd=sum(b for _, b in pairs) if pairs else None)
    if paper_only:
        for cohort in COHORTS:
            observed = sum(costs(by_model_rows(calls, cohort)))
            for rows in (model_rows, benchmark_rows):
                assert observed == sum(row["observed_cost_subtotal_usd"] for row in rows
                                       if row["cohort"] == cohort and row["observed_cost_subtotal_usd"] is not None)
        for name, rows in (("model_prices.csv", prices), ("model_costs.csv", model_rows),
                           ("model_costs_by_benchmark.csv", benchmark_rows)):
            atomic_write(MS / "data" / name, csv_bytes(rows))
        print(f"Priced {len(calls):,} archived calls across record and control conditions.")
        for path, entry in inputs.missing.items():
            if entry["purpose"] not in {"control coverage", "with_record coverage"}:
                print(f"Cannot proceed with {entry['purpose']} - required data file not found: {path}", file=sys.stderr)
        for issue in inputs.issues:
            print(issue, file=sys.stderr)
        return
    fits = {}
    for model in MODELS:
        try:
            fits[model] = regress(by_model["with_record", model])
        except ValueError as exc:
            fits[model] = {"error": str(exc)}

    keys = Counter((r["cohort"], r["benchmark"], r["model"], r["view"], r["item_id"]) for r in calls)
    per_cohort = Counter(r["cohort"] for r in calls)
    prompt_discrepancies = []
    priced_slices = defaultdict(set)
    for row in by_model_rows(calls, "with_record"):
        priced_slices[row["model"], row["benchmark"]].add(row["item_id"])
    for (model, benchmark), observed in sorted(priced_slices.items()):
        expected = expected_units.get(benchmark)
        if expected is not None and observed != expected:
            prompt_discrepancies.append(dict(model=model, benchmark=benchmark,
                                             missing=sorted(expected - observed), extra=sorted(observed - expected)))
    for row in calls:
        if row["cost_usd"] is not None:
            assert row["cost_usd"] == sum(row[f"{key}_cost_usd"] for key in COMPONENTS)
            assert row["total_input_tokens"] == sum(row[f"{key}_tokens"] for key in COMPONENTS[:3])
            if row["model"].startswith("claude-"):
                assert row["cache_write_tokens"] == row["cache_write_1h_tokens"] + row["cache_write_5m_tokens"]
    for cohort in COHORTS:
        observed = sum(costs(by_model_rows(calls, cohort)))
        assert observed == sum(row["observed_cost_subtotal_usd"] for row in model_rows
                               if row["cohort"] == cohort and row["observed_cost_subtotal_usd"] is not None)
        assert observed == sum(row["observed_cost_subtotal_usd"] for row in benchmark_rows
                               if row["cohort"] == cohort and row["observed_cost_subtotal_usd"] is not None)
    changes, comparison = revision_comparison(inputs, calls, fits)
    details = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment_root": str(EXP), "script_sha256": sha(Path(__file__).read_bytes()),
        "suite_benchmarks": len(suite), "expected_with_record_calls": EXPECTED,
        "observed_calls_by_cohort": dict(per_cohort), "shared_all_seven_calls": len(shared),
        "missing_inputs": inputs.missing,
        "issues": inputs.issues, "input_files": inputs.sources,
        "prompt_item_set_differences_for_available_runs": prompt_discrepancies,
        "prompt_status_counts": dict(Counter(row["prompt_status"] for row in calls)),
        "usage_status_counts": dict(Counter(row["usage_status"] for row in calls)),
        "price_tier_counts": dict(Counter(row["price_tier"] for row in calls)),
        "duplicate_call_keys": [{"key": key, "count": count} for key, count in keys.items() if count > 1],
        "check_component_and_aggregate_cost_sums": "passed",
        "client_budget_comparison": budget_comparison(inputs, by_model),
        "with_record_regression": fits,
        "gpt_cache_write_bounds": cache_write_bounds(calls, rates),
        "failed_attempts": failures,
        "checkpoint_reconciliation": checkpoint_checks,
        "runs_without_checkpoint_evidence": missing_checkpoints,
        "revision_comparison": comparison,
    }
    outputs = {
        "model_prices.csv": csv_bytes(prices),
        "call_costs.csv.gz": gzip.compress(csv_bytes(calls), mtime=0),
        "model_costs.csv": csv_bytes(model_rows),
        "model_costs_by_benchmark.csv": csv_bytes(benchmark_rows),
        "REPORT.md": report(calls, prices, model_rows, benchmark_rows, fits, by_model,
                            shared, details).encode(),
        "CHANGES.md": changes.encode(),
    }
    details["output_sha256"] = {name: sha(data) for name, data in outputs.items()}
    outputs["validation.json"] = (json.dumps(details, indent=2, ensure_ascii=False, default=str) + "\n").encode()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, contents in outputs.items():
        atomic_write(OUT / name, contents)
    print(f"{len(calls):,} calls written to {OUT}")
    for cohort in COHORTS:
        print(f"{cohort} {per_cohort[cohort]:,}")
    print(f"{len(inputs.missing)} absent input paths recorded in validation.json.")
    for path, entry in inputs.missing.items():
        if entry["purpose"] not in {"control coverage", "with_record coverage"}:
            print(f"Cannot proceed with {entry['purpose']} - required data file not found: {path}", file=sys.stderr)
    for issue in inputs.issues:
        print(issue, file=sys.stderr)


if __name__ == "__main__":
    try:
        import argparse
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--paper-only", action="store_true", help="Refresh the two paper cost tables without fitting.")
        main(paper_only=parser.parse_args().paper_only)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cost analysis failed: {exc}") from exc
