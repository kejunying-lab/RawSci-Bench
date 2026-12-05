"""Link the new Claude calls to their archived terminal usage."""

import gzip
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime, timezone

from paper_suite import FROZEN, PENDING, ROOT, ROUND, SENSITIVITY_ONLY


def main():
    source = ROOT / "checks/review_2026-11-29/served_model/audit_claude.py"
    spec = importlib.util.spec_from_file_location("round_claude_archive", source)
    audit = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = audit
    spec.loader.exec_module(audit)
    audit.HERE = ROUND / "served_model"
    audit.HERE.mkdir(exist_ok=True)
    rows = []
    for benchmark in PENDING:
        if benchmark in SENSITIVITY_ONLY:
            continue
        for model in ("claude-fable-5-2", "claude-opus-5-5"):
            directory = FROZEN / "conversions" / benchmark / "runs" / model
            path = directory / "predictions.jsonl"
            if not path.is_file():
                print(f"Cannot proceed - required data file not found: {path}")
                continue
            run = dict(run_folder=str(directory.relative_to(FROZEN)), alias=model,
                       cohort="conversions", benchmark=benchmark)
            rows.extend(dict(run, **row, prediction_line=line) for line, row in audit.json_lines(path.read_bytes()))
    earliest = min(audit.time(r["completed_utc"]) for r in rows if r["completed_utc"])
    sessions = [audit.parse_claude(path, kind) for path, kind in audit.claude_logs()
                if path.is_file() and path.stat().st_mtime >= earliest - audit.WINDOW]
    results, mismatches = audit.link_claude(rows, sessions)
    by_path = {s["session_file"]: s for s in sessions}
    audit.dump_csv("claude_row_links.csv.gz", results, compressed=True)
    audit.dump_csv("served_model_mismatch.csv", mismatches, fields=list(results[0]))
    used = {r["session_file"] for r in results if r["status"] == "matched"}
    with gzip.open(audit.HERE / "claude_sessions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for path in sorted(used):
            stream.write(json.dumps(by_path[path], ensure_ascii=True) + "\n")
    status = dict(Counter(r["status"] for r in results))
    summary = {"earliest_call_utc": datetime.fromtimestamp(earliest, timezone.utc).isoformat(),
               "link_status": status, "fallback_mismatches": len(mismatches),
               "unlinked": [{field: r[field] for field in ("run_folder", "prediction_line", "reason")}
                            for r in results if r["status"] != "matched"]}
    (audit.HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(status, "fallback mismatches", len(mismatches))


if __name__ == "__main__":
    main()
