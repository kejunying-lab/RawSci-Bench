"""Extract the BCI Competition IV Dataset 2a evaluation windows."""

import argparse
from collections import Counter
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

BCI_LABELS = dict(zip("1234", ("left hand", "right hand", "feet", "tongue"), strict=True))
BCI_CHANNELS = ("Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)



def write_records(folder, rows):
    with (folder / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bci(folder):
    import numpy as np
    from scipy.io import loadmat

    filenames = [f"A{i:02}E.mat" for i in range(1, 10)]
    scale = 25 / 512
    rows, test_counts, train = [], {}, Counter()
    with ZipFile(folder / "source" / "true_labels.zip") as reference:
        for n in filenames:
            session = n.removesuffix(".mat")
            official = loadmat(BytesIO(reference.read(n)))["classlabel"].ravel()
            train.update(loadmat(BytesIO(reference.read(n.replace("E.", "T."))))["classlabel"].ravel().tolist())
            blocks = loadmat(folder / "source" / n, simplify_cells=True)["data"]
            trials = [block for block in blocks if np.size(block["y"])]
            require(len(trials) == 6 and np.array_equal(np.concatenate([a["y"] for a in trials]), official),
                    f"{session}: BBCI and BNCI trial labels disagree")
            ordinal = 0
            for run, block in enumerate(trials, 1):
                require(block["fs"] == 250 and block["X"].shape[1] == 25 and len(block["trial"]) == 48,
                        f"{session}: unexpected sample rate or run layout")
                require(list(block["classes"]) == list(BCI_LABELS.values()), "BCI class order differs")
                for start, label, artifact in zip(block["trial"], block["y"], block["artifacts"], strict=True):
                    ordinal += 1
                    first = int(start) - 1 + 375
                    values = block["X"][first:first + 1125, :22]
                    require(values.shape == (1125, 22) and np.isfinite(values).all(), f"{session}: incomplete trial {ordinal}")
                    counts = np.rint(values / scale).astype(np.int32)
                    require(np.array_equal(counts * scale, values), f"{session}: integer encoding changed values at trial {ordinal}")
                    signals = {name: ",".join(map(str, counts[:, column])) for column, name in enumerate(BCI_CHANNELS)}
                    rows.append({"id": f"{session}-trial-{ordinal:03d}", "class": str(label), "participant": session[:3],
                                 "run": run, "artifact": int(artifact), **signals})
            test_counts[session] = ordinal
    require(list(test_counts.values()) == [288] * 9 and set(train.values()) == {648}, "BCI session counts differ")
    write_records(folder, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the source files")
    args = parser.parse_args()
    try:
        bci(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
