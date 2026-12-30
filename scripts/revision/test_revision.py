"""Local regression checks on the archived inputs, with no model calls."""

import argparse
import json
import sys
from pathlib import Path
import tempfile

from prepare import TASKS, MOUSE, EURO, LENGTH, check
import metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    opt = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "rawbench"))
    import evaluate as ev
    from eval_paper import tool

    rb = tool()
    check(metrics.effective_interval(1, 1, 0.91, 1) == (0.91, 1), "exact interval")
    check(metrics.effective_interval(0.5, 1, 0.51, 1) == (0.5, 1), "bootstrap interval")
    check(metrics.effective_interval(None, None, 0.51, 1) == (None, None), "missing interval")
    for name in TASKS:
        source = opt.experiment.resolve() / "conversions" / name
        current = opt.work.resolve() / "conversions" / name
        legacy = ev.load(source)
        conv = ev.upgrade(legacy.copy())
        check(conv["prompts"] != legacy["prompts"], name)
        check(conv == ev.upgrade(conv.copy()), name + " overlay not idempotent")
        for x in ["grading", "card", "checks"]:
            check(conv[x] == rb.load_json(current / (x + ".json")), name + "/" + x)
        check(rb.jsonl_bytes(conv["prompts"]) == (current / "prompts.jsonl").read_bytes(), name + " prompts")
        check(
            all(
                r["prompt"].startswith("Unit: ") and not r["item_id"] in r["prompt"] for r in conv["prompts"]
            ),
            name + " ordinal",
        )
        check(
            len({ev.revision.external_unit(r) for r in conv["prompts"]}) == len(conv["units"]),
            name + " unit aliases",
        )
        fallback, provenance = rb.rejection_floor(current, conv["card"], conv["units"])
        check(fallback.keys() == conv["units"].keys() and provenance, name + " rejection coverage")
        base = name.removesuffix("-k8")
        if base == MOUSE:
            check(set(fallback.values()) == {"0"}, name + " rejection label")
        if base == "chemllmbench-iupac":
            check(
                set(fallback.values()) == {"(1-benzyl-3-methylpiperidin-4-yl) 4-methylbenzenesulfonate"},
                name + " training-mode tie break",
            )
        if name in LENGTH:
            check(
                all(
                    str(r["sequence_length"]) in r["prompt"]
                    and r["sequence_length"] == len(conv["units"][r["item_id"]]["target"])
                    for r in conv["prompts"]
                ),
                name,
            )
            check(
                metrics.sequence_validity(conv["card"], conv["units"], {})["standing_eligible"] is False,
                "invalid sequence tie",
            )
        if name in (MOUSE, EURO):
            check(
                [x["target"] for x in conv["units"].values()]
                != [x["target"] for x in legacy["units"].values()],
                name,
            )
            with tempfile.TemporaryDirectory(dir=opt.work) as where:
                root = Path(where)
                path = root / "export.jsonl"
                ev.export_prompts(argparse.Namespace(conversion_dir=source, out=path, verify_sources=False))
                exported = list(map(json.loads, path.read_text().splitlines()))
                check(
                    len(exported) == 80 and all(r["unit"].startswith("r") for r in exported), "ordinal alias"
                )
                check(
                    all("scene-" not in k and Path(k).is_file() for r in exported for k in r["attachments"]),
                    "leaking image name",
                )
                # Input and output map via the opaque token. Use the published keys to test I/O only.
                response = root / "response.jsonl"
                response.write_text(
                    "".join(
                        json.dumps(
                            dict(
                                unit=out["unit"],
                                view=out["view"],
                                answer=conv["units"][spec["item_id"]]["target"],
                            )
                        )
                        + "\n"
                        for out, spec in zip(exported, conv["prompts"], strict=True)
                    )
                )
                records = ev.import_rows(response, {(r["view"], r["item_id"]): r for r in conv["prompts"]})
                check(
                    len(records) == 80
                    and all(r["prediction"] == conv["units"][i]["target"] for (_, i), r in records.items()),
                    name + " mapping",
                )
        print(name, "ok")
    for name in [
        "w9-tdc-herg",
        "w5-protein-stability",
        "w8-flip-meltome-mixed",
        "w8-proteingym-substitutions",
    ]:
        c = ev.load(opt.experiment.resolve() / "conversions" / name)
        check(ev.upgrade(c.copy()) == c, "changed unrelated prompts")
    refs = ev.revision.references(ev.R2)
    check(
        len(refs["w8-galaxy10-decals"]) == 55 and "w8-casmi-2016-cat1-resumed" not in refs, "specialist list"
    )
    print("passed")


if __name__ == "__main__":
    main()
