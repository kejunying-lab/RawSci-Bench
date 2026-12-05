"""Serialize all nonzero values in each scGPT pancreas query cell."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def prepare(folder):
    path = folder / "source" / "demo_test.h5ad"
    with h5py.File(path) as source:
        genes = source["var/_index"].asstr()[:]
        ids = source["obs/_index"].asstr()[:]
        names = source["obs/Celltype/categories"].asstr()[:]
        codes = source["obs/Celltype/codes"][:]
        matrix = source["X"][:]
    if (matrix.shape != (4218, 3000) or matrix.dtype != np.float32
            or len(set(genes)) != len(genes) or len(set(ids)) != len(ids)
            or np.any(codes < 0) or np.any(codes >= len(names))):
        raise ValueError(f"{path}: unexpected cell IDs, labels, matrix shape, type, or gene panel")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError(f"{path}: unexpected values on the stored expression scale")
    labels = names[codes]
    with (folder / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "celltype", "profile"])
        for cell_id, label, values in zip(ids, labels, matrix, strict=True):
            order = sorted(np.flatnonzero(values), key=lambda index: (-values[index], genes[index]))
            profile = "\n".join(
                f'{genes[index]}\t{np.format_float_positional(values[index], unique=True, trim="-")}'
                for index in order
            )
            writer.writerow([cell_id, label, profile])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the source files")
    args = parser.parse_args()
    try:
        prepare(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
