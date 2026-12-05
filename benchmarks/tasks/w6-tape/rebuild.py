"""Extract CB513 sequences and Q3 labels and count the training classes."""

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import pickle
import shutil
import tarfile
from tempfile import TemporaryDirectory

import lmdb
import numpy as np


LABELS = "HEC"
Q8_TO_Q3 = "HHHEECCC"


class DataReader(pickle.Unpickler):
    allowed = {
        ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module, name):
        return self.allowed[module, name]


def unpack(data):
    return DataReader(io.BytesIO(data)).load()


def rows(source, split, expected_count):
    database = source / f"secondary_structure_{split}.lmdb"
    with lmdb.open(str(database), readonly=True, lock=False) as env, env.begin() as txn:
        count = unpack(txn.get(b"num_examples"))
        if count != expected_count:
            raise ValueError(f"Expected {expected_count} records in {split}, found {count}")
        for index in range(count):
            entry = unpack(txn.get(str(index).encode()))
            sequence = entry["primary"]
            if not (len(sequence) == entry["protein_length"] == len(entry["ss3"])
                    == len(entry["ss8"]) == len(entry["valid_mask"])):
                raise ValueError(f"Misaligned sequence and labels for {split} record {index}")
            if not set(entry["ss3"]).issubset(range(3)) or not set(entry["ss8"]).issubset(range(8)):
                raise ValueError(f"Unknown structure code for {split} record {index}")
            key = "".join(LABELS[code] for code in entry["ss3"])
            if key != "".join(Q8_TO_Q3[code] for code in entry["ss8"]):
                raise ValueError(f"Inconsistent Q3 and Q8 labels for {split} record {index}")
            yield index, sequence, key, int(np.count_nonzero(entry["valid_mask"]))



def extract_databases(archive, destination):
    with tarfile.open(archive, "r:gz") as source:
        for split in ("train", "cb513"):
            name = f"secondary_structure_{split}.lmdb/data.mdb"
            member = source.getmember(f"secondary_structure/{name}")
            if not member.isfile():
                raise ValueError(f"{member.name}: expected a regular LMDB file")
            output = destination / name
            output.parent.mkdir()
            with source.extractfile(member) as original, output.open("xb") as stream:
                shutil.copyfileobj(original, stream)


def prepare(folder):
    archive = folder / "source" / "secondary_structure.tar.gz"
    with TemporaryDirectory(dir=folder) as scratch:
        extracted = Path(scratch)
        extract_databases(archive, extracted)
        training_counts = Counter()
        for _, _, key, _ in rows(extracted, "train", 8678):
            training_counts.update(key)
        majority = training_counts.most_common(1)[0][0]
        testing = list(rows(extracted, "cb513", 513))
    with (folder / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "sequence", "q3", "majority_answer"))
        writer.writerows((f"cb513-source-row-{index:03d}", sequence, key, majority * len(key))
                         for index, sequence, key, _ in testing)
    with (folder / "extraction-checks.json").open("x", encoding="utf-8") as stream:
        data = {
            "training_class_counts": dict(training_counts),
            "training_majority": majority,
            "test_sequences": len(testing),
            "test_residues": sum(len(row[2]) for row in testing),
            "separate_netsurfp_valid_mask_residues": sum(row[3] for row in testing),
            "longest_sequence": max(len(row[1]) for row in testing),
        }
        json.dump(data, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the source files")
    args = parser.parse_args()
    try:
        prepare(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
