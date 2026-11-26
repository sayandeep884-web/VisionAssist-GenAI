import csv
import hashlib
import math
import shutil
from collections import Counter
from pathlib import Path
from PIL import Image

SOURCE = Path("datasets/v1355_hazard_collection")
MANIFEST = SOURCE / "image_manifest.csv"

EXPORT = Path("datasets/v1668_yolo_export")
IMAGES = EXPORT / "images"
LABELS = EXPORT / "labels"

ELIGIBLE = {
    "qualified",
    "pilot_qualified",
    "pilot_accepted",
}

CLASSES = [
    "broken_pavement",
    "open_drain",
    "pothole",
    "uneven_bricks",
    "water_or_puddle",
    "bicycle",
    "bollard",
    "chair",
    "suitcase",
    "traffic_cone",
    "bicycle_symbol",
    "painted_text",
    "pedestrian_crossing",
    "road_arrow",
    "stop_line",
    "building_shadow",
    "person_shadow",
    "pole_shadow",
    "tree_shadow",
    "vehicle_shadow",
]

CLASS_IDS = {
    name: index
    for index, name in enumerate(CLASSES)
}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def convert_box(row, width, height):
    x1, y1, x2, y2 = [
        float(row[k])
        for k in ("x1", "y1", "x2", "y2")
    ]

    coords = (x1, y1, x2, y2)

    if not all(math.isfinite(v) for v in coords):
        raise ValueError("Non-finite coordinates")

    if not (x1 < x2 and y1 < y2):
        raise ValueError("Invalid coordinate ordering")

    if all(0 <= v <= 1 for v in coords):
        fmt = "normalized"

    elif (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        fmt = "pixel"

        x1 /= width
        x2 /= width
        y1 /= height
        y2 /= height

    else:
        raise ValueError("Coordinates outside image")

    xc = (x1 + x2) / 2
    yc = (y1 + y2) / 2
    bw = x2 - x1
    bh = y2 - y1

    return fmt, (xc, yc, bw, bh)


def main():
    print("=" * 65)
    print("V16.68 CONTROLLED YOLO EXPORT")
    print("=" * 65)

    if EXPORT.exists():
        raise FileExistsError(
            f"Export directory already exists: {EXPORT}"
        )

    with MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    eligible = [
        row for row in rows
        if row["status"].strip() in ELIGIBLE
    ]

    if len(rows) != 56 or len(eligible) != 51:
        raise ValueError("Unexpected dataset counts")

    # Validate all inputs before creating the export.
    jobs = []
    seen_ids = set()

    for row in eligible:
        image_id = row["image_id"]
        subtype = row["subtype"].strip()

        if image_id in seen_ids:
            raise ValueError(f"Duplicate ID: {image_id}")

        seen_ids.add(image_id)

        if subtype not in CLASS_IDS:
            raise ValueError(f"Unknown subtype: {subtype}")

        source_path = Path(row["filename"])

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        expected_hash = row["sha256"].strip().lower()

        if sha256(source_path) != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch: {image_id}"
            )

        with Image.open(source_path) as image:
            image.verify()

        with Image.open(source_path) as image:
            width, height = image.size

        fmt, values = convert_box(
            row, width, height
        )

        class_id = CLASS_IDS[subtype]

        label = (
            str(class_id) + " "
            + " ".join(
                f"{value:.8f}"
                for value in values
            )
            + "\n"
        )

        xc, yc, bw, bh = [
            float(v)
            for v in label.split()[1:]
        ]

        if not (
            0 < bw <= 1
            and 0 < bh <= 1
            and -1e-7 <= xc - bw / 2
            and xc + bw / 2 <= 1 + 1e-7
            and -1e-7 <= yc - bh / 2
            and yc + bh / 2 <= 1 + 1e-7
        ):
            raise ValueError(
                f"Invalid YOLO label: {image_id}"
            )

        destination_name = (
            image_id + source_path.suffix.lower()
        )

        jobs.append({
            "row": row,
            "source": source_path,
            "filename": destination_name,
            "label": label,
            "format": fmt,
            "class_id": class_id,
        })

    # All source validations passed.
    EXPORT.mkdir(parents=True, exist_ok=False)

    try:
        IMAGES.mkdir()
        LABELS.mkdir()

        report = []
        formats = Counter()

        for job in jobs:
            row = job["row"]
            image_id = row["image_id"]

            image_dest = IMAGES / job["filename"]
            label_dest = LABELS / f"{image_id}.txt"

            shutil.copy2(job["source"], image_dest)

            if sha256(image_dest) != row["sha256"].lower():
                raise ValueError(
                    f"Copied image hash mismatch: {image_id}"
                )

            label_dest.write_text(
                job["label"],
                encoding="utf-8"
            )

            formats[job["format"]] += 1

            report.append({
                "image_id": image_id,
                "category": row["category"],
                "subtype": row["subtype"],
                "status": row["status"],
                "class_id": job["class_id"],
                "source_format": job["format"],
                "image_filename": job["filename"],
                "sha256": row["sha256"],
            })

        with (
            EXPORT / "export_manifest.csv"
        ).open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(report[0].keys())
            )
            writer.writeheader()
            writer.writerows(report)

        # Fixed class mapping, including the empty class.
        yaml_lines = [
            "path: .",
            "names:",
        ]

        for index, name in enumerate(CLASSES):
            yaml_lines.append(
                f"  {index}: {name}"
            )

        (EXPORT / "data.yaml").write_text(
            "\n".join(yaml_lines) + "\n",
            encoding="utf-8"
        )

        print("\n" + "=" * 65)
        print("V16.68 YOLO EXPORT: PASS")
        print("=" * 65)
        print("Exported images:", len(jobs))
        print("Exported labels:", len(jobs))
        print("Pixel source boxes:", formats["pixel"])
        print("Normalized source boxes:", formats["normalized"])
        print("Configured classes:", len(CLASSES))
        print("Export directory:", EXPORT)
        print("Original dataset modified: NO")

    except Exception:
        shutil.rmtree(EXPORT)
        print("Export failed. Partial export removed.")
        raise


if __name__ == "__main__":
    main()
