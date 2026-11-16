import csv
from collections import Counter
from pathlib import Path

BASE = Path("runs/v7_development")

FEATURES_CSV = BASE / "corridor_feature_results.csv"
MATCHED_CSV = BASE / "matched_annotations.csv"
OUTPUT_CSV = BASE / "v7_labeled_features.csv"


def load_csv(path):
    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def main():
    features = load_csv(FEATURES_CSV)
    matched = load_csv(MATCHED_CSV)

    # Match by image + YOLO detection index.
    lookup = {
        (row["image"], row["detection_index"]): row
        for row in matched
    }

    if len(lookup) != len(matched):
        raise ValueError("Duplicate matching keys detected")

    results = []

    for row in features:
        key = (row["image"], row["detection_index"])

        if key not in lookup:
            raise ValueError(f"Missing annotation match: {key}")

        ann = lookup[key]

        results.append({
            "image": row["image"],
            "object": row["object"],
            "instance_id": ann["instance_id"],
            "ground_truth": ann["ground_truth"],
            "confidence": float(row["confidence"]),
            "corridor_overlap": float(
                row["corridor_overlap"]
            ),
            "bottom_center_inside": (
                row["bottom_center_inside"].lower() == "true"
            ),
        })

    if len(results) != len(matched):
        raise ValueError("Feature/match count mismatch")

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nV7 Labeled Corridor Feature Analysis")
    print("=" * 65)

    for label in [
        "potential_obstacle",
        "not_path_obstacle",
        "uncertain"
    ]:
        subset = [
            row for row in results
            if row["ground_truth"] == label
        ]

        if not subset:
            continue

        overlaps = [
            row["corridor_overlap"] for row in subset
        ]

        contacts = sum(
            row["bottom_center_inside"] for row in subset
        )

        print(f"\nGround truth: {label}")
        print("Instances:", len(subset))
        print(
            "Mean corridor overlap:",
            round(sum(overlaps) / len(overlaps), 4)
        )
        print(
            "Bottom-center inside:",
            f"{contacts}/{len(subset)}"
        )

    print("\nIndividual instances")
    print("-" * 65)

    for row in results:
        print(
            f"{row['image']:<15} "
            f"{row['object']:<15} "
            f"GT={row['ground_truth']:<19} "
            f"overlap={row['corridor_overlap']:.4f} "
            f"contact={row['bottom_center_inside']}"
        )

    print("\nSaved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
