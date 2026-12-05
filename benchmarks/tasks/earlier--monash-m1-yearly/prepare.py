import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


FOLDER = Path(__file__).resolve().parent
ARCHIVE = FOLDER / "m1_yearly_dataset.zip"
HORIZON = 6


def prepare():
    rows, floor_errors = [], []
    with ZipFile(ARCHIVE) as archive:
        source = archive.read("m1_yearly_dataset.tsf").decode("cp1252")
    assert f"@horizon {HORIZON}" in source and "@missing false" in source
    data = source.split("@data", 1)[1].strip().splitlines()
    for index, line in enumerate(data, 1):
        series_id, timestamp, values = line.split(":")
        readings = values.split(",")
        history, future = readings[:-HORIZON], readings[-HORIZON:]
        training = [Decimal(reading) for reading in history]
        test = [Decimal(reading) for reading in future]
        assert len(test) == HORIZON and 9 <= len(training) <= 52
        scale = mean(abs(a - b) for a, b in zip(training, training[1:]))
        assert scale > 0
        floor_errors.append(mean(abs(reading - mean(training)) for reading in test) / scale)
        target = "[" + ",".join(future) + "]"
        assert len(json.loads(target)) == HORIZON
        # The archive flags the starting year of its 51st series as incomplete.
        first_year = "unavailable" if index == 51 else timestamp[:4]
        rows.append([f"g4m1year-{series_id}", first_year, ",".join(history), str(scale), target])
    assert len(rows) == 181 and len({row[0] for row in rows}) == len(rows)
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest() == "d503669ce264de5c7ef4226d6a5bb849"

    card = {
        "id": FOLDER.name,
        "title": "Six-year forecasts for annual time series",
        "version": "2",
        "domain": "Health records and society",
        "record_type": "time_series",
        "question": "forecast",
        "source": {
            "name": "Monash Time Series Forecasting Archive M1 Yearly",
            "url": "https://arxiv.org/html/2105.06643",
            "data_url": "https://zenodo.org/records/4656193/files/m1_yearly_dataset.zip",
            "licence": "CC BY 4.0",
            "access": "public",
            "retrieved": "2026-11-23",
            "files": [{"path": ARCHIVE.name, "sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()}],
        },
        "unit": "One annual time series",
        "context": "Each observation is one year apart. The values are ordered from oldest to most recent.",
        "question_text": "What will the next six annual values be, in order and on the same numerical scale?",
        "observations": [
            {"name": "First observation year", "kind": "value", "column": "first_year"},
            {"name": "Observed annual values", "kind": "text", "column": "history"},
        ],
        "target": {"column": "future", "type": "number_list", "length": HORIZON},
        "metric": {"id": "mase", "direction": "lower", "scale_column": "scale"},
        "split": {
            "description": (
                "The first M1 frequency in Table 2 is the separately scored yearly configuration. "
                "The archive's fixed-origin protocol holds out the final six values of each series. "
                "All earlier observations are supplied, and rawbench draws 40 series without replacement."
            ),
            "test_units_total": len(rows),
            "sample": 40,
            "seed": 20261123,
        },
        "bars": {
            "specialist": {
                "name": "ARIMA_PLUS",
                "score": 3.429,
                "locator": "Section 5.1.1, Table 1, M1 Yearly row, MASE column",
                "snippet": "M1 Yearly | yearly | 181 | 6 | 121751.68 | 139974.80 | 17.080 | 16.778 | 3.429",
                "url": "https://arxiv.org/html/2510.24452#S5.SS1.SSS1",
            },
            "floor": {
                "kind": "Training-set mean per series evaluated on the six held-out years",
                "score": float(mean(floor_errors)),
            },
            "human": None,
        },
        "comparability": (
            "Same annual test split and mean MASE. The published specialist and calculated floor "
            "use all 181 series. Each scale is the mean absolute one-year difference in the "
            "pre-holdout history as defined by the benchmark."
        ),
    }
    with (FOLDER / "records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "first_year", "history", "scale", "future"])
        writer.writerows(rows)
    (FOLDER / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} annual series, 6 held-out values each, {max(len(row[2]) for row in rows)} history characters at most")
    print(f"Training-set mean floor: {card['bars']['floor']['score']}")


if __name__ == "__main__":
    prepare()
