"""Materialize the verified matched prompt sidecars as runnable control folders."""

import os

from rebuild import CONVERSIONS, PANCREAS, WORK, copy_new, read_csv, read_json, write_csv, write_json


def build_control(name):
    parent = CONVERSIONS / name
    control = WORK / "controls" / f"{name}-matched"
    card = read_json(parent / "card.json")
    units = read_json(parent / "grading.json")["units"]
    pairs = read_json(parent / "replacement-pairs.json")["pairs"]
    columns, records = read_csv(parent / "records.csv")
    by_id = {row["id"]: row for row in records}
    donor_for = {units[p["item_id"]]["source_id"]: units[p["replacement_item_id"]]["source_id"] for p in pairs}
    assert len(donor_for) == len(units) and set(donor_for) == set(donor_for.values())
    observed = [x["column"] for x in card["observations"]]

    def replace(row):
        if row["id"] not in donor_for:
            return row
        donor = by_id[donor_for[row["id"]]]
        return {**row, **{column: donor[column] for column in observed}}

    card["id"] = control.name
    card["comparability"] += (
        " The matched control preserves original keys and substitutes the measured record "
        "of a different target class. Compare with the original task on the same sampled units."
    )
    control.mkdir(parents=True)
    for entry in card["source"]["files"]:
        target = control / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(parent / entry["path"], target)
        except OSError:
            copy_new(parent / entry["path"], target)
    copy_new(parent / "scorer.py", control / "scorer.py")
    (control / ".venv").symlink_to(parent / ".venv", target_is_directory=True)
    write_csv(control / "records.csv", columns, map(replace, records))
    write_json(control / "card.json", card)
    print(control)


if __name__ == "__main__":
    for conversion in (f"{PANCREAS}-allgenes", "w8-casmi-2016-cat1-resumed"):
        build_control(conversion)
