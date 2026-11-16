import csv
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_validation/annotations/labels_instances.csv"
)

LABELS = {
    "000000127476.jpg": {
        ("pizza", 1): "not_path_obstacle",
        ("pizza", 2): "not_path_obstacle",
        ("bottle", 1): "not_path_obstacle",
    },

    "000000148783.jpg": {
        ("zebra", 1): "uncertain",
        ("zebra", 2): "uncertain",
    },

    "000000153797.jpg": {
        ("person", 1): "not_path_obstacle",
        ("sports ball", 1): "not_path_obstacle",
    },

    "000000303863.jpg": {
        ("train", 1): "not_path_obstacle",
        ("person", 1): "uncertain",
    },
}

SCENES = {
    "000000127476.jpg": "tabletop",
    "000000148783.jpg": "animal_enclosure",
    "000000153797.jpg": "sports_field",
    "000000303863.jpg": "railway_station",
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
        "labels_instances.before_batch3.csv"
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

    print(f"Batch 3 suggested annotations: {updated}")
    print(f"Backup saved: {backup}")
    print("Review status: suggested")


if __name__ == "__main__":
    main()