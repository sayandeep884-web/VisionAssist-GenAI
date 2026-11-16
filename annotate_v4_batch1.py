import csv
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_validation/annotations/labels_instances.csv"
)

# Suggested labels for the first five images.
# Review these manually before accepting them.
LABELS = {
    "000000007977.jpg": {
        ("person", 1): "uncertain",
        ("skateboard", 1): "uncertain",
        ("skateboard", 2): "uncertain",
    },
    "000000018837.jpg": {
        ("truck", 1): "uncertain",
        ("person", 1): "not_path_obstacle",
    },
    "000000021839.jpg": {
        ("person", 1): "uncertain",
        ("person", 2): "uncertain",
        ("person", 3): "uncertain",
        ("person", 4): "uncertain",
        ("person", 5): "uncertain",
        ("person", 6): "uncertain",
        ("traffic light", 1): "not_path_obstacle",
    },
    "000000022705.jpg": {
        ("person", 1): "uncertain",
        ("refrigerator", 1): "uncertain",
        ("bowl", 1): "not_path_obstacle",
        ("bottle", 1): "not_path_obstacle",
    },
    "000000025393.jpg": {
        ("person", 1): "uncertain",
        ("person", 2): "uncertain",
        ("car", 1): "uncertain",
        ("tie", 1): "not_path_obstacle",
        ("tie", 2): "not_path_obstacle",
        ("tie", 3): "not_path_obstacle",
    },
}

SCENES = {
    "000000007977.jpg": "open_pavement",
    "000000018837.jpg": "roadside",
    "000000021839.jpg": "urban_street",
    "000000022705.jpg": "kitchen",
    "000000025393.jpg": "night_street",
}


def main():
    with CSV_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not fieldnames:
        raise ValueError("Missing CSV headers")

    updated = 0
    found = set()

    for row in rows:
        image = row["image"]
        key = (row["object"], int(row["instance_id"]))

        if image not in LABELS:
            continue

        if key not in LABELS[image]:
            continue

        if row["review_status"] == "reviewed":
            continue

        row["scene_category"] = SCENES[image]
        row["relevance_label"] = LABELS[image][key]
        row["review_status"] = "suggested"

        found.add((image, key))
        updated += 1

    expected = {
        (image, key)
        for image, labels in LABELS.items()
        for key in labels
    }

    if found != expected:
        missing = expected - found
        raise ValueError(
            f"Missing or already reviewed instances: {missing}"
        )

    backup_path = CSV_PATH.with_suffix(".backup.csv")

    if not backup_path.exists():
        backup_path.write_bytes(CSV_PATH.read_bytes())

    with CSV_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Suggested annotations added: {updated}")
    print(f"Backup: {backup_path}")
    print("Review status: suggested")
    print("No annotations marked reviewed automatically.")


if __name__ == "__main__":
    main()
