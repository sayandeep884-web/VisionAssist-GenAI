import csv
import math
from collections import Counter
from pathlib import Path
from PIL import Image

MANIFEST = Path(
    "datasets/v1355_hazard_collection/image_manifest.csv"
)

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


def convert_box(row, width, height):
    coords = [
        float(row[key])
        for key in ("x1", "y1", "x2", "y2")
    ]

    if not all(math.isfinite(v) for v in coords):
        raise ValueError("Non-finite coordinates")

    x1, y1, x2, y2 = coords

    if not (x1 < x2 and y1 < y2):
        raise ValueError("Invalid coordinate ordering")

    if all(0 <= v <= 1 for v in coords):
        coordinate_format = "normalized"

    elif (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        coordinate_format = "pixel"

        x1 /= width
        x2 /= width
        y1 /= height
        y2 /= height

    else:
        raise ValueError("Coordinates outside image")

    x_center = (x1 + x2) / 2
    y_center = (y1 + y2) / 2
    box_width = x2 - x1
    box_height = y2 - y1

    values = (
        x_center,
        y_center,
        box_width,
        box_height,
    )

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid YOLO values")

    if not (
        0 <= x_center <= 1
        and 0 <= y_center <= 1
        and 0 < box_width <= 1
        and 0 < box_height <= 1
    ):
        raise ValueError("Invalid YOLO bounding box")

    return coordinate_format, values


def main():
    with MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    print("=" * 65)
    print("V16.68 YOLO EXPORT VALIDATION")
    print("=" * 65)

    issues = []
    counts = Counter()
    formats = Counter()
    converted = 0

    eligible = [
        row for row in rows
        if row["status"].strip() in ELIGIBLE
    ]

    if len(rows) != 56:
        issues.append("Expected 56 manifest records")

    if len(eligible) != 51:
        issues.append("Expected 51 eligible records")

    ids = [row["image_id"] for row in eligible]

    if len(ids) != len(set(ids)):
        issues.append("Duplicate eligible image IDs")

    for row in eligible:
        image_id = row["image_id"]
        subtype = row["subtype"].strip()

        try:
            if subtype not in CLASS_IDS:
                raise ValueError("Unknown subtype")

            path = Path(row["filename"])

            if not path.is_file():
                raise FileNotFoundError(path)

            with Image.open(path) as image:
                width, height = image.size

            fmt, values = convert_box(
                row, width, height
            )

            class_id = CLASS_IDS[subtype]

            label = (
                f"{class_id} "
                + " ".join(
                    f"{value:.6f}"
                    for value in values
                )
            )

            # Validate rounded output as well.
            parsed = [
                float(value)
                for value in label.split()[1:]
            ]

            xc, yc, bw, bh = parsed

            if not (
                0 <= xc - bw / 2
                and xc + bw / 2 <= 1.000001
                and 0 <= yc - bh / 2
                and yc + bh / 2 <= 1.000001
            ):
                raise ValueError(
                    "Rounded label outside image"
                )

            counts[subtype] += 1
            formats[fmt] += 1
            converted += 1

            print(
                f"{image_id:8s} "
                f"class={class_id:2d} "
                f"format={fmt:10s} "
                f"PASS"
            )

        except Exception as error:
            issues.append(f"{image_id}: {error}")
            print(image_id, "FAIL:", error)

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)

    print("Manifest records:", len(rows))
    print("Eligible records:", len(eligible))
    print("Converted labels:", converted)
    print("Pixel source boxes:", formats["pixel"])
    print("Normalized source boxes:", formats["normalized"])
    print("Configured classes:", len(CLASSES))
    print("Classes with eligible samples:", len(counts))
    print("Issues:", len(issues))

    for issue in issues:
        print("ISSUE:", issue)

    print(
        "\nFINAL RESULT:",
        "PASS" if (
            len(rows) == 56
            and len(eligible) == 51
            and converted == 51
            and not issues
        ) else "FAIL"
    )

    print("Files modified: NO")


if __name__ == "__main__":
    main()

