import csv
from collections import Counter
from pathlib import Path

import cv2

from computer_vision.navigation_v6 import classify_obstacle_v6


ANNOTATIONS = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

V5_RESULTS = Path(
    "runs/v5_outdoor/instance_predictions.csv"
)

IMAGE_DIR = Path(
    "datasets/navigation_test_v5/images"
)

OUTPUT_DIR = Path("runs/v6_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "v5_v6_comparison.csv"


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def to_float(value):
    if value in (None, "", "None"):
        return None
    return float(value)


def main():
    annotations = read_csv(ANNOTATIONS)
    v5_results = read_csv(V5_RESULTS)

    annotation_lookup = {
        (
            row["image"],
            row["object"],
            row["instance_id"],
        ): row
        for row in annotations
    }

    if len(annotations) != 136 or len(v5_results) != 136:
        raise ValueError("Expected 136 annotations and predictions.")

    if len(annotation_lookup) != len(annotations):
        raise ValueError("Duplicate annotation keys found.")

    results = []
    image_sizes = {}

    for row in v5_results:
        key = (
            row["image"],
            row["object"],
            row["instance_id"],
        )

        if key not in annotation_lookup:
            raise ValueError(f"Annotation not found: {key}")

        ann = annotation_lookup[key]

        if row["ground_truth"] != ann["relevance_label"]:
            raise ValueError(f"Ground-truth mismatch: {key}")

        image_name = row["image"]

        if image_name not in image_sizes:
            image = cv2.imread(str(IMAGE_DIR / image_name))

            if image is None:
                raise FileNotFoundError(image_name)

            height, width = image.shape[:2]
            image_sizes[image_name] = (width, height)

        width, height = image_sizes[image_name]

        x1 = float(ann["x1"])
        y1 = float(ann["y1"])
        x2 = float(ann["x2"])
        y2 = float(ann["y2"])

        # Match V3's clipping behavior.
        x1 = max(0.0, min(float(width), x1))
        x2 = max(0.0, min(float(width), x2))
        y1 = max(0.0, min(float(height), y1))
        y2 = max(0.0, min(float(height), y2))

        area_ratio = (
            max(0.0, x2 - x1) * max(0.0, y2 - y1)
        ) / (width * height)

        obj = {
            "object": row["object"],
            "normalized_depth": to_float(
                row["normalized_depth"]
            ),
            "bottom_ratio": to_float(
                row["bottom_ratio"]
            ),
            "area_ratio": round(area_ratio, 4),
            "region_overlap": {
                "center": to_float(
                    row["center_overlap"]
                ) or 0.0
            },
        }

        v6_prediction, v6_reason = classify_obstacle_v6(obj)

        results.append({
            "image": image_name,
            "object": row["object"],
            "instance_id": row["instance_id"],
            "ground_truth": row["ground_truth"],
            "v5_prediction": row["v5_prediction"],
            "v6_prediction": v6_prediction,
            "v6_reason": v6_reason,
            "normalized_depth": row["normalized_depth"],
            "bottom_ratio": row["bottom_ratio"],
            "center_overlap": row["center_overlap"],
            "area_ratio": round(area_ratio, 4),
        })

    columns = list(results[0].keys())

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    print("\nV5 vs V6 Development Comparison")
    print("=" * 50)

    print("\nV5 predictions:")
    for label, count in Counter(
        row["v5_prediction"] for row in results
    ).items():
        print(label, count)

    print("\nV6 predictions:")
    for label, count in Counter(
        row["v6_prediction"] for row in results
    ).items():
        print(label, count)

    print("\nGround truth vs V6:")
    combinations = Counter(
        (row["ground_truth"], row["v6_prediction"])
        for row in results
    )

    for (ground_truth, prediction), count in sorted(
        combinations.items()
    ):
        print(f"{ground_truth} -> {prediction}: {count}")

    print("\nSaved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
