"""File and card helpers for the Wave 4 H3 adapters."""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

SEED = 20261123


def read_csv(path, **kwargs):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, **kwargs))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(folder, name, url, sources, licence):
    entries = [
        dict(
            path="source/" + key, url=value,
            sha256=sha256(folder / "source" / key),
            bytes=(folder / "source" / key).stat().st_size,
        )
        for key, value in sources.items()
    ]
    now = datetime.now(timezone.utc)
    write_json(folder / "source-manifest.json", dict(
        verified_utc=now.isoformat(), licence=licence, files=entries,
        download_bytes=sum(entry["bytes"] for entry in entries),
    ))
    return dict(name=name, url=url, data_url=next(iter(sources.values())), licence=licence,
                access="public", retrieved=now.date().isoformat(), files=[
                    {key: e[key] for key in ("path", "sha256")} for e in entries
                ])


def card(folder, *, title, record_type, operation, unit, context, question,
         observations, target, metric, total, description, source, floor,
         specialist, comparability):
    value = dict(id=folder.name, title=title, version="1", domain="Molecules and materials",
                 record_type=record_type, question=operation, unit=unit, context=context,
                 question_text=question, observations=observations, target=target, metric=metric,
                 split=dict(kind="official", description=description, test_units_total=total,
                            sample=min(total, 40), seed=SEED), source=source, track="direct",
                 bars=dict(floor=floor, specialist=specialist, human=None), comparability=comparability)
    write_json(folder / "card.json", value)


def native(name, *, lower=False, aggregation="mean", columns=None):
    scorer = dict(argv=[".venv/bin/python", "-B", "scorer.py"], aggregation=aggregation)
    if columns:
        scorer["columns"] = columns
    return dict(id="native", name=name, direction="lower" if lower else "higher",
                best=0.0 if lower else 1.0, missing=0.0, scorer=scorer)


def observation(name, column):
    return dict(name=name, kind="text", column=column)


def specialist(name, score, locator, snippet, url, predictions=None):
    value = dict(name=name, score=score, locator=locator, snippet=snippet, url=url)
    if predictions is not None:
        value["predictions_column"] = predictions
    return value
