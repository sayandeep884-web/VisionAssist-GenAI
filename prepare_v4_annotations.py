
import csv
from pathlib import Path

DATASET_DIR = Path("datasets/navigation_relevance")

INSTANCES_FILE = DATASET_DIR / "instances.csv"
LABELS_FILE = DATASET_DIR / "labels.csv"
OUTPUT_FILE = DATASET_DIR / "labels_instances.csv"


def read_csv(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def main():

    instances = read_csv(INSTANCES_FILE)
    labels = read_csv(LABELS_FILE)

    # Original labels are class-level annotations.
    label_lookup = {}

    for label in labels:
        key = (label["image"], label["object"])

        if key in label_lookup:
            raise ValueError(
                f"Duplicate class-level label: {key}"
            )

        label_lookup[key] = label

    results = []

    for instance in instances:

        key = (
            instance["image"],
            instance["object"]
        )

        label = label_lookup.get(key)

        # Existing labels are provisional.
        # Repeated classes must be reviewed individually.
        same_class_count = sum(
            row["image"] == instance["image"]
            and row["object"] == instance["object"]
            for row in instances
        )

        if label and same_class_count == 1:
            scene_category = label["scene_category"]
            relevance_label = label["relevance_label"]
            review_status = "needs_review"

        else:
            scene_category = (
                label["scene_category"] if label else ""
            )
            relevance_label = "unreviewed"
            review_status = "needs_review"

        results.append({
            "image": instance["image"],
            "object": instance["object"],
            "instance_id": instance["instance_id"],
            "x1": instance["x1"],
            "y1": instance["y1"],
            "x2": instance["x2"],
            "y2": instance["y2"],
            "confidence": instance["confidence"],
            "scene_category": scene_category,
            "relevance_label": relevance_label,
            "review_status": review_status
        })

    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "object",
                "instance_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "confidence",
                "scene_category",
                "relevance_label",
                "review_status"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nV4 INSTANCE ANNOTATIONS PREPARED")
    print("=" * 45)
    print(f"Total instances: {len(results)}")
    print(
        "Unreviewed instances:",
        sum(
            row["relevance_label"] == "unreviewed"
            for row in results
        )
    )
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()