"""Extract the ISIC 2018 Task 3 test records and original JPEGs."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

ISIC_LABELS = {"MEL": "melanoma", "NV": "melanocytic nevus", "BCC": "basal cell carcinoma", "AKIEC": "actinic keratosis or intraepithelial carcinoma", "BKL": "benign keratosis", "DF": "dermatofibroma", "VASC": "vascular lesion"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)



def write_records(folder, rows):
    with (folder / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def isic(folder):
    from PIL import Image

    key_archive = "ISIC2018_Task3_Test_GroundTruth.zip"
    record_archive = "ISIC2018_Task3_Test_Input.zip"
    with ZipFile(folder / "source" / key_archive) as keys, ZipFile(folder / "source" / record_archive) as images:
        labelled = next(n for n in keys.namelist() if n.endswith(".csv"))
        data = list(csv.DictReader(keys.read(labelled).decode("utf-8-sig").splitlines()))
        by_id = {Path(name).stem: name for name in images.namelist() if name.endswith(".jpg")}
        require(len(data) == len(by_id) == 1512 and set(by_id) == {row["image"] for row in data}, "ISIC source join mismatch")
        attachments = folder / "attachments"
        attachments.mkdir()
        rows = []
        for ordinal, row in enumerate(data, 1):
            cell = [float(row[label]) for label in ISIC_LABELS]
            require(set(cell) <= {0, 1} and sum(cell) == 1, "ISIC key is not one-hot")
            source_id = row["image"]
            name = f"image-{ordinal:04d}.jpg"
            image = images.read(by_id[source_id])
            (attachments / name).write_bytes(image)
            with Image.open(BytesIO(image)) as picture:
                width, height = picture.size
                picture.verify()
            rows.append({"id": source_id, "class": list(ISIC_LABELS)[cell.index(1)], "image": name,
                         "width": width, "height": height})
    write_records(folder, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Conversion folder containing the source files")
    args = parser.parse_args()
    try:
        isic(args.folder.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
