"""Rebuild the scGPT ms query records."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

PROTOCOL = {
    "reference": "c_data.h5ad",
    "query": "filtered_ms_adata.h5ad",
    "mirror": "ms_processed.h5ad",
    "label_column": "Factor Value[inferred cell type - authors labels]",
}


def strings(node):
    if isinstance(node, h5py.Dataset):
        return node[:].astype(str)
    codes = node["codes"][:]
    if np.any(codes < 0):
        raise ValueError(f"Missing category in {node.name}")
    return node["categories"][:].astype(str)[codes]


def genes(file):
    var = file["var"]
    return strings(var["gene_name"] if "gene_name" in var else var[var.attrs["_index"]])


def expression(file, indices=slice(None)):
    node = file["X"]
    if isinstance(node, h5py.Dataset):
        return node[indices]
    return csr_matrix(
        (node["data"][:], node["indices"][:], node["indptr"][:]), shape=node.attrs["shape"]
    )[indices]


def partitions(source, protocol):
    paired = {}
    with h5py.File(source / protocol["mirror"], "r") as mirror:
        tags = strings(mirror["obs/partition"])
        for source_key, partition, suffix in (("reference", "train", "-0"), ("query", "test", "-1")):
            with h5py.File(source / protocol[source_key], "r") as original:
                rows = np.flatnonzero(tags == partition)
                source_ids = strings(original["obs/_index"])
                source_labels = strings(original["obs"][protocol["label_column"]])
                source_genes = genes(original)
                x = expression(original)
                y = expression(mirror, rows)
                x_equal = (x != y).nnz == 0 if isinstance(x, csr_matrix) else np.array_equal(x, y)
                if not (np.array_equal(strings(mirror["obs/_index"])[rows], np.char.add(source_ids, suffix))
                        and np.array_equal(strings(mirror["obs/celltype"])[rows], source_labels)
                        and np.array_equal(genes(mirror), source_genes)
                        and x_equal):
                    raise ValueError(f"Mismatch between {protocol[source_key]} and {protocol['mirror']}")
                paired[source_key] = (source_ids, source_labels, source_genes, x)
        if sum(len(value[0]) for value in paired.values()) != len(tags):
            raise ValueError("Extra cells in the processed release")
    return paired


def write_records(paired, folder):
    ids, labels, gene_names, x = paired["query"]
    order = np.argsort(gene_names)
    symbols = gene_names[order]
    with (folder / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id","celltype","profile"])
        for i, (source_id, label) in enumerate(zip(ids, labels)):
            vector = x[i].toarray().ravel() if isinstance(x, csr_matrix) else x[i]
            vector = np.asarray(vector, dtype=np.float32)[order]
            present = np.flatnonzero(vector)
            if not len(present) or not np.all(np.isfinite(vector)) or np.any(vector < 0):
                raise ValueError(f"Unexpected expression in {folder.name} query row {i}")
            values = vector[present].astype(str)
            if not np.array_equal(vector[present], np.asarray(values, dtype=np.float32)):
                raise ValueError(f"Float32 round trip failed at query row {i}")
            profile = "\n".join(f"{symbol}\t{value}" for symbol, value in zip(symbols[present], values))
            writer.writerow([source_id,label,profile])


def prepare(folder):
    write_records(partitions(folder / "source", PROTOCOL), folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the source files")
    args = parser.parse_args()
    try:
        prepare(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
