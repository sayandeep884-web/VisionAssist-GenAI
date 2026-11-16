import csv
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_validation/annotations/labels_instances.csv"
)

LABELS = {
    "000000032941.jpg": {
        ("car", 1): "not_path_obstacle",
    },

    "000000072852.jpg": {
        ("bicycle", 1): "potential_obstacle",
        ("person", 1): "uncertain",
        ("person", 2): "uncertain",
    },

    "000000097988.jpg": {
        ("bench", 1): "uncertain",
        **{
            ("person", i): "uncertain"
            for i in range(1, 8)
        },
    },
}

SCENES = {
    "000000032941.jpg": "urban_road",
    "000000072852.jpg": "pedestrian_walkway",
    "000000097988.jpg": "park",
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
                f"Instance already annotated: {image}, {key}"
            )

        found.add((image, key[0], key[1]))

    if found != expected:
        raise ValueError(
            f"Missing expected detections: {expected - found}"
        )

    backup = CSV_PATH.with_name(
        "labels_instances.before_batch2.csv"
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

    print(f"Batch 2 suggested annotations: {updated}")
    print(f"Backup saved: {backup}")
    print("Review status: suggested")

if __name__ == "__main__":
    main()