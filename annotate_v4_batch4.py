import csv
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_validation/annotations/labels_instances.csv"
)

LABELS = {
    "000000316404.jpg": {
        ("person", 1): "not_path_obstacle",
        ("person", 2): "not_path_obstacle",
        ("tennis racket", 1): "not_path_obstacle",
    },

    "000000322844.jpg": {
        ("teddy bear", 1): "not_path_obstacle",
        ("teddy bear", 2): "not_path_obstacle",
        ("bench", 1): "uncertain",
    },

    "000000365745.jpg": {
        ("truck", 1): "uncertain",
        ("person", 1): "uncertain",
        ("person", 2): "uncertain",
    },

    "000000407646.jpg": {
        ("sports ball", 1): "not_path_obstacle",
        ("person", 1): "not_path_obstacle",
        ("tennis racket", 1): "not_path_obstacle",
        ("tennis racket", 2): "not_path_obstacle",
    },

    "000000441442.jpg": {
        ("horse", 1): "uncertain",
        ("person", 1): "not_path_obstacle",
    },
}

SCENES = {
    "000000316404.jpg": "sports_portrait",
    "000000322844.jpg": "outdoor_bench",
    "000000365745.jpg": "urban_road",
    "000000407646.jpg": "sports_court",
    "000000441442.jpg": "equestrian_field",
}


def main():

    with CSV_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)

    if not fields:
        raise ValueError("Missing CSV headers")

    expected = {
        (image, obj, instance_id)
        for image, labels in LABELS.items()
        for (obj, instance_id) in labels
    }

    found = set()

    for row in rows:

        image = row["image"]
        key = (row["object"], int(row["instance_id"]))

        if image not in LABELS:
            continue

        if key not in LABELS[image]:
            continue

        if row["review_status"] != "unreviewed":
            raise ValueError(
                f"Already annotated: {image}, {key}"
            )

        found.add((image, key[0], key[1]))

    if found != expected:
        raise ValueError(
            f"Missing expected detections: {expected - found}"
        )

    backup = CSV_PATH.with_name(
        "labels_instances.before_batch4.csv"
    )

    if not backup.exists():
        backup.write_bytes(CSV_PATH.read_bytes())

    updated = 0

    for row in rows:

        image = row["image"]
        key = (row["object"], int(row["instance_id"]))

        if image in LABELS and key in LABELS[image]:

            row["scene_category"] = SCENES[image]
            row["relevance_label"] = LABELS[image][key]
            row["review_status"] = "suggested"

            updated += 1

    with CSV_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Batch 4 suggested annotations: {updated}")
    print(f"Backup saved: {backup}")
    print("Review status: suggested")


if __name__ == "__main__":
    main()
