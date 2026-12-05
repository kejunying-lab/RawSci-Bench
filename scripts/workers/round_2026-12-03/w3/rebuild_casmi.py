"""Convert the original MassIVE spectra for the 18 scored CASMI challenges."""

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote, urlencode

from casmi_scorer import connectivity
from rebuild import CONVERSIONS, WORK, copy_new, read_csv, sha256, write_csv, write_json


STUDY = "http://casmi-contest.org/2016"
RESULTS = f"{STUDY}/results-cat1.shtml"
FILES = "https://massive.ucsd.edu/ProteoSAFe/dataset_files.jsp?task=2acf8b2e56d441ffa1dba8ad83ca99ad"
DOWNLOAD = "https://gnps.ucsd.edu/ProteoSAFe/DownloadResultFile"
SOURCE = WORK / "source/casmi"
ENVIRONMENT = "w3-massspecgym"
NEW = CONVERSIONS / "w8-casmi-2016-cat1-resumed"
PARTICIPANTS = {
    "avaniya002": ("Vaniya", 14),
    "felicityallencfmorig": ("Allen", 7),
    "gnpscsifingerid": ("Nothias-Scaglia", 11),
    "nikolic": ("Nikolic", 14),
    "pma": ("Allard", 2),
    "samuelblcms": ("Bertrand", 6),
    "tkind": ("Kind", 12),
}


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


def prepare():
    _, solutions = read_csv(SOURCE / "solutions_casmi2016_cat1.csv")
    keys = {number(row["ChallengeName"]): row for row in solutions}
    official = set(range(1, 20)) - {3}
    if len(solutions) != 18 or set(keys) != official:
        raise ValueError("CASMI solution set must match the 18 official scored challenges")
    html = (SOURCE / "results-cat1.shtml").read_bytes()
    if b"Challenge-3 was removed from Category 1" not in html or b"wrong precursor ion" not in html:
        raise ValueError("CASMI organizer's challenge 3 exclusion could not be verified")

    index = json.loads(re.search(
        r"var dataset_files = (\{[^\n]*\});", (SOURCE / "massive-files.html").read_text()
    )[1])
    lengths = {
        entry["name"]: entry["size"]
        for entry in index["row_data"] if entry["collection"] == "peak" and entry["name"].endswith(".mgf")
    }
    spectra, origins = {}, {}
    for i in range(1, 20):
        name = f"Challenge-Cat1-{i}.mgf"
        path = SOURCE / name
        if path.stat().st_size != lengths[name]:
            raise ValueError(f"{path}: byte length differs from MassIVE")
        spectra[i] = spectrum(path, keys.get(i))
        query = urlencode({
            "file": f"f.MSV000079573/peak/CASMI 2016 peak list mgf/{name}",
            "forceDownload": "true",
        }, quote_via=quote)
        origins[name] = f"{DOWNLOAD}?{query}"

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
    majority_smiles = next(keys[i]["SMILES"] for i in sorted(official) if labels[i] == majority_label)

    _, ranks = read_csv(SOURCE / "category1.csv")
    rank_by_participant = defaultdict(dict)
    for row in ranks:
        i = number(row["challenge"])
        p = row["participant"]
        if i not in official or p not in PARTICIPANTS or i in rank_by_participant[p]:
            raise ValueError(f"unexpected or duplicate organizer rank {p}/{i}")
        rank_by_participant[p][i] = None if row["rank"] == "NA" else float(row["rank"])
    results = []
    for participant, (name, published_top) in PARTICIPANTS.items():
        ranks_by_id = rank_by_participant[participant]
        tops = sum(ranks_by_id.get(i) == 1 for i in official)
        if tops != published_top:
            raise ValueError(f"{participant}: organizer CSV does not reproduce the published Top column")
        results.append({
            "participant": name, "top_one": tops, "denominator": len(official), "accuracy": tops / len(official),
            "no_submission": len(official - ranks_by_id.keys()),
            "correct_structure_absent": sum(rank is None for rank in ranks_by_id.values()),
        })

    rows = [
        {"id": f"casmi-{i:02d}", "structure": keys[i]["SMILES"], **spectra[i]}
        for i in sorted(official)
    ]
    observations = [
        {"name": name, "kind": kind, "column": column}
        for name, kind, column in (
            ("Precursor m/z", "value", "precursor"),
            ("Ionization polarity", "value", "polarity"),
            ("Retention time in minutes", "value", "rt_minutes"),
            ("Instrument", "value", "platform"),
            ("Mass accuracy in ppm", "value", "mass_accuracy_ppm"),
            ("Fragmentation method", "value", "fragmentation"),
            ("Fragment m/z and intensity", "text", "peaks"),
        )
    ]
    card = {
        "id": NEW.name, "version": "1", "title": "Natural product identification from tandem mass spectra",
        "domain": "Molecules and materials", "record_type": "mass_spectrometry",
        "question": "infer", "track": "direct",
        "unit": "One LC-MS/MS spectrum with acquisition measurements",
        "context": (
            "The spectrum contains fragment m/z and intensity separated by a tab, on the supplied scale. "
            "The precursor m/z, electrospray polarity, and retention time refer to the same chromatographic peak. "
            "Submit your top structure as a single SMILES string. Scoring matches molecular connectivity."
        ),
        "question_text": "What is the molecular structure of the compound at this retention time?",
        "observations": observations,
        "target": {"column": "structure", "type": "text_exact", "normalize": "none"},
        "metric": {
            "id": "native", "name": "Rank-one connectivity accuracy", "direction": "higher",
            "best": 1.0, "missing": 0.0,
            "scorer": {"argv": [".venv/bin/python", "-B", "scorer.py"], "aggregation": "mean"},
        },
        "split": {
            "kind": "official", "test_units_total": 18, "sample": 18, "seed": 20261123,
            "description": "All 18 challenges scored by the organizers. Challenge 3 was withdrawn for the wrong precursor.",
        },
        "bars": {
            "specialist": {
                "name": "Nikolic and Vaniya (tied at rank one)", "score": 14 / 18,
                "url": RESULTS, "locator": "Category 1 per-participant summary Top column and per-challenge ranks",
                "snippet": f"Vaniya Top 14 and Nikolic Top 14. The 18 scored challenges give {14 / 18}",
            },
            "floor": {
                "kind": "Most frequent connectivity block, with alphabetically resolved frequency top ties",
                "answers": {"strategy": "constant", "value": majority_smiles},
            },
            "human": None,
        },
        "source": {
            "name": "CASMI 2016 Category 1 and MassIVE MSV000079573",
            "url": RESULTS, "data_url": FILES, "access": "public",
            "licence": "MassIVE peak lists are CC0 1.0. The organizer CSV and pages do not state a separate licence.",
            "retrieved": datetime.now(timezone.utc).date().isoformat(), "files": [],
        },
        "comparability": (
            "Top-one accuracy uses the first block of the standard InChIKey. All 18 scored challenges "
            "are included for every participant, including missed challenges. The submitted specialist systems "
            "could use spectral libraries, extra case information and software. This prompt contains the "
            "MassIVE MS/MS record and its acquisition metadata. Full MS1 spectra and sample narratives "
            "are outside this representation. Three pairs of spectra share a connectivity key."
        ),
    }
    if not math.isclose(families[majority_label] / len(rows), 2 / 18):
        raise ValueError("unexpected CASMI majority class frequency")
    NEW.mkdir()
    origins.update({
        "massive-files.html": FILES, "solutions_casmi2016_cat1.csv": f"{STUDY}/solutions_casmi2016_cat1.csv",
        "category1.csv": f"{STUDY}/category1.csv", "results-cat1.shtml": RESULTS,
        "rules-categories.shtml": f"{STUDY}/rules-categories.shtml",
        "challenge-http.html": f"{STUDY}/challenges-cat1.shtml",
    })
    evidence = {}
    for name, url in origins.items():
        dest = NEW / "source" / name
        copy_new(SOURCE / name, dest)
        entry = {"path": f"source/{name}", "sha256": sha256(dest)}
        evidence[name] = {**entry, "url": url, "bytes": dest.stat().st_size}
        card["source"]["files"].append(entry)
    origin_file = NEW / "source/origins.json"
    write_json(origin_file, evidence)
    card["source"]["files"].append({"path": "source/origins.json", "sha256": sha256(origin_file)})
    write_csv(NEW / "specialist-results.csv", list(results[0]), results)
    copy_new(WORK / "casmi_scorer.py", NEW / "scorer.py")
    (NEW / ".venv").symlink_to(Path("..") / ENVIRONMENT / ".venv", target_is_directory=True)
    write_csv(NEW / "records.csv", list(rows[0]), rows)
    write_json(NEW / "card.json", card)
    print(f"{NEW}: 19 source spectra, 18 keyed challenges, all seven published top-one counts reproduced")


if __name__ == "__main__":
    prepare()
