"""Convert the MassIVE spectra for the 18 scored CASMI challenges."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import re

from rdkit import Chem, rdBase

PARTICIPANTS = {
    "avaniya002": ("Vaniya", 14),
    "felicityallencfmorig": ("Allen", 7),
    "gnpscsifingerid": ("Nothias-Scaglia", 11),
    "nikolic": ("Nikolic", 14),
    "pma": ("Allard", 2),
    "samuelblcms": ("Bertrand", 6),
    "tkind": ("Kind", 12),
}


def connectivity(smiles):
    if not smiles:
        return None
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        key = Chem.MolToInchiKey(molecule) if molecule is not None else ""
    return key.split("-")[0] if key else None


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, columns, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def number(challenge):
    return int(challenge.rsplit("-", 1)[-1])


def spectrum(path, solution):
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    begin, end = lines.index("BEGIN IONS"), lines.index("END IONS")
    if lines.count("BEGIN IONS") != 1 or end != len(lines) - 1:
        raise ValueError(f"{path}: expected one complete MGF spectrum")
    title, metadata, peaks = "", {}, []
    for line in lines[begin + 1:end]:
        if line.casefold().startswith(("title=", "title:")):
            title = line[6:].strip()
        elif "=" in line:
            name, value = line.split("=", 1)
            metadata[name] = value.strip()
        else:
            mz, intensity = line.split()
            if not all(Decimal(x).is_finite() and Decimal(x) >= 0 for x in (mz, intensity)):
                raise ValueError(f"{path}: invalid peak {line}")
            peaks.append(f"{mz}\t{intensity}")
    if not peaks or "PEPMASS" not in metadata:
        raise ValueError(f"{path}: missing peaks or precursor")
    precursor = metadata["PEPMASS"]
    polarity = "negative" if re.search(r"\bESI neg\b", title) else "positive"
    rt = metadata.get("RTINSECONDS")
    if rt is not None:
        minutes = Decimal(rt) / 60
    else:
        minutes = Decimal(re.search(r"(\d+(?:\.\d+)?) mins?\b", title)[1])
    platform = next(name for marker, name in (
        ("Agilent", "Agilent 6540 Q-TOF"),
        ("Waters", "Waters Synapt G2i Q-TOF"),
        ("Q Exactive", "Thermo Q Exactive Plus Orbitrap"),
    ) if marker in title)
    mass_accuracy = int(re.search(r"delta\s*=?\s*(\d+) ppm", title)[1])
    if solution is not None and (
        Decimal(precursor) != Decimal(solution["PRECURSOR_MZ"])
        or polarity != solution["ION_MODE"].lower()
        or minutes != Decimal(solution["RT"])
        or not platform.startswith(solution["Vendor"])
    ):
        raise ValueError(f"{path}: MGF measurements disagree with the organizer metadata")
    return {
        "precursor": precursor, "polarity": polarity, "rt_minutes": str(minutes), "platform": platform,
        "mass_accuracy_ppm": str(mass_accuracy), "fragmentation": metadata.get("ACTIVATION", "Unspecified"),
        "peaks": "\n".join(peaks),
    }


def prepare(folder):
    source = folder / "source"
    _, solutions = read_csv(source / "solutions_casmi2016_cat1.csv")
    keys = {number(row["ChallengeName"]): row for row in solutions}
    official = set(range(1, 20)) - {3}
    if len(solutions) != 18 or set(keys) != official:
        raise ValueError("CASMI solution set must match the 18 official scored challenges")
    html = (source / "results-cat1.shtml").read_bytes()
    if b"Challenge-3 was removed from Category 1" not in html or b"wrong precursor ion" not in html:
        raise ValueError("CASMI organizer's challenge 3 exclusion could not be verified")

    index = json.loads(re.search(
        r"var dataset_files = (\{[^\n]*\});", (source / "massive-files.html").read_text()
    )[1])
    lengths = {
        entry["name"]: entry["size"]
        for entry in index["row_data"] if entry["collection"] == "peak" and entry["name"].endswith(".mgf")
    }
    spectra = {}
    for i in range(1, 20):
        name = f"Challenge-Cat1-{i}.mgf"
        path = source / name
        if path.stat().st_size != lengths[name]:
            raise ValueError(f"{path}: byte length differs from MassIVE")
        spectra[i] = spectrum(path, keys.get(i))

    labels = {}
    for i, row in keys.items():
        label = connectivity(row["SMILES"])
        if not label or label != row["INCHIKEY"].split("-")[0]:
            raise ValueError(f"CASMI challenge {i}: source SMILES and InChIKey do not agree")
        labels[i] = label
    if labels[1] != labels[6] or labels[1] == labels[2]:
        raise ValueError("CASMI duplicate-compound or same-mass different-compound check failed")
    families = Counter(labels.values())
    majority_label = min(families, key=lambda label: (-families[label], label))

    _, ranks = read_csv(source / "category1.csv")
    rank_by_participant = defaultdict(dict)
    for row in ranks:
        i = number(row["challenge"])
        p = row["participant"]
        if i not in official or p not in PARTICIPANTS or i in rank_by_participant[p]:
            raise ValueError(f"unexpected or duplicate organizer rank {p}/{i}")
        rank_by_participant[p][i] = None if row["rank"] == "NA" else float(row["rank"])
    for participant, (_, published_top) in PARTICIPANTS.items():
        ranks_by_id = rank_by_participant[participant]
        tops = sum(ranks_by_id.get(i) == 1 for i in official)
        if tops != published_top:
            raise ValueError(f"{participant}: organizer CSV does not reproduce the published Top column")

    rows = [
        {"id": f"casmi-{i:02d}", "structure": keys[i]["SMILES"], **spectra[i]}
        for i in sorted(official)
    ]
    if not math.isclose(families[majority_label] / len(rows), 2 / 18):
        raise ValueError("unexpected CASMI majority class frequency")
    write_csv(folder / "records.csv", list(rows[0]), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the source files")
    args = parser.parse_args()
    try:
        prepare(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
