"""Extract the BCI Competition IV Dataset 2b evaluation windows."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from struct import unpack_from
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

SUBJECTS = tuple(f"B{n:02d}" for n in range(1, 10))
CHANNELS = ("C3", "Cz", "C4")
N_SAMPLES = 1000

def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_gdf(content):
    """Read the GDF 1.99 layout in this release with explicit format checks."""
    header_size = unpack_from("<H", content, 184)[0] * 256
    size, period_num, period_den, n_channels = unpack_from("<qIIH", content, 236)
    require(content[:8] == b"GDF 1.99" and n_channels == 6 and size > 0
            and header_size == 256 * (1 + n_channels)
            and (period_num, period_den) == (1, 250), "Unexpected GDF header")
    channel_names = [content[256 + 16*i:272 + 16*i].decode("ascii").strip()
                     for i in range(n_channels)]
    require(channel_names[:3] == [f"EEG:{name}" for name in CHANNELS],
            f"Unexpected EEG channel order: {channel_names}")
    require(unpack_from("<6i", content, 256 + 216*n_channels) == (1,) * 6
            and unpack_from("<6i", content, 256 + 220*n_channels) == (3,) * 6,
            "Expected one signed 16-bit value per channel per GDF record")
    require(unpack_from("<3H", content, 256 + 102*n_channels) == (4275,) * 3,
            "Expected EEG units of microvolts")

    phys_min, phys_max, dig_min, dig_max = [
        np.asarray(unpack_from("<3d", content, 256 + start*n_channels))
        for start in (104, 112, 120, 128)
    ]
    require(np.array_equal(phys_min, -phys_max) and np.array_equal(dig_min, -dig_max)
            and np.all(dig_max > 0), "Calibration requires zero offset")
    slopes = phys_max / dig_max
    scale = Fraction(float(slopes[0])).limit_denominator(100000)
    require(np.all(slopes == float(scale)), "Expected a common exact calibration slope")

    signal = np.frombuffer(content, "<i2", size * n_channels, header_size)
    signal = signal.reshape(size, n_channels)[:, :3]
    table = header_size + size * n_channels * 2
    n_events = int.from_bytes(content[table + 1:table + 4], "little")
    require(content[table] == 3 and unpack_from("<f", content, table + 4)[0] == 250
            and len(content) == table + 8 + n_events * 12, "Unexpected GDF event table")
    positions = np.frombuffer(content, "<u4", n_events, table + 8).astype(np.int64) - 1
    codes = np.frombuffer(content, "<u2", n_events, table + 8 + n_events * 4)
    return signal, scale, dig_max, positions, codes


def session(gdf_zip, label_zip, stem):
    signal, scale, dig_max, positions, codes = read_gdf(gdf_zip.read(stem + ".gdf"))
    starts = positions[codes == 768]
    rejected = positions[codes == 1023]
    cue_mask = codes == 783 if stem.endswith("E") else np.isin(codes, (769, 770))
    cues = positions[cue_mask]
    cue_codes = codes[cue_mask]
    key = loadmat(BytesIO(label_zip.read(stem + ".mat")))["classlabel"].ravel()
    require(len(starts) == len(cues) == len(key) and np.all(np.diff(cues) > 0)
            and np.all(cues - starts == 750) and np.isin(key, [1, 2]).all()
            and set(rejected).issubset(starts) and len(set(rejected)) == len(rejected),
            f"{stem}: mismatched trial starts, cue times, keys or artifact markers")
    if stem.endswith("T"):
        require(np.array_equal(cue_codes - 768, key),
                f"{stem}: training cue code disagrees with released key")
    return signal, scale, dig_max, starts, rejected, cues, key


def compare_mat(benchmark, number, signal, scale, starts, rejected, cues, keys):
    require(benchmark["fs"] == 250 and list(benchmark["classes"]) == ["left hand", "right hand"]
            and np.array_equal(benchmark["trial"] - 1, starts)
            and np.array_equal(benchmark["y"], keys)
            and np.array_equal(benchmark["artifacts"].astype(bool), np.isin(starts, rejected)),
            f"B01 session {number}: trial metadata differ in the BNCI MAT copy")
    for start in cues:
        stop = start + N_SAMPLES
        np.testing.assert_allclose(signal[start:stop] * float(scale),
                                   benchmark["X"][start:stop, :3], rtol=0, atol=1e-11)


def prepare(folder):
    source = folder / "source"
    mat = loadmat(source / "B01E.mat", simplify_cells=True)["data"]
    training = Counter()
    records = []
    sessions = {}
    with ZipFile(source / "BCICIV_2b_gdf.zip") as gdf, ZipFile(source / "true_labels.zip") as labels:
        for participant in SUBJECTS:
            for number in range(1, 6):
                stem = f"{participant}{number:02d}{'E' if number > 3 else 'T'}"
                try:
                    signal, scale, dig_max, starts, rejected, cues, keys = session(gdf, labels, stem)
                except (ValueError, KeyError) as error:
                    raise ValueError(f"{stem}: {error}") from error
                sessions[stem] = {"total": len(keys), "marked": len(rejected),
                                  "left": int(np.sum(keys == 1)), "right": int(np.sum(keys == 2))}
                if number <= 3:
                    training.update(map(int, keys))
                    continue
                require(len(keys) == (120 if stem == "B0204E" else 160)
                        and sessions[stem]["left"] == sessions[stem]["right"],
                        f"{stem}: unexpected fixed-split trial counts")
                if participant == "B01":
                    compare_mat(mat[number - 4], number, signal, scale, starts, rejected, cues, keys)
                for i, (cue, key, start) in enumerate(zip(cues, keys, starts, strict=True), 1):
                    window = signal[cue:cue + N_SAMPLES]
                    record_id = f"{stem}-trial-{i:03d}"
                    require(window.shape == (N_SAMPLES, 3)
                            and not np.any(np.all(window == -32768, axis=1)),
                            f"{record_id}: truncated data or inter-run gap")
                    outside = window[np.abs(window.astype(np.int32)) > dig_max]
                    if outside.size:
                        require(start in rejected and np.all(np.isin(outside, (-32768, -2048, 2048))),
                                f"{record_id}: unexpected amplitude beyond header range")
                    records.append({
                        "id": record_id, "participant": participant,
                        "session": stem, "trial": i, "cue_sample0": int(cue),
                        "artifact": int(start in rejected), "class": str(key), "scale": str(scale),
                        **{name: ",".join(map(str, window[:, j]))
                           for j, name in enumerate(CHANNELS)},
                    })
    require(len(records) == 2840 and training == {1: 1840, 2: 1840},
            f"Unexpected split counts: train={training}, test={len(records)}")
    with (folder / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the source files")
    args = parser.parse_args()
    try:
        prepare(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
