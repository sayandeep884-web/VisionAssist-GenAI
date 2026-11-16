import csv
from collections import Counter
from pathlib import Path

from computer_vision.navigation_v7 import classify_obstacle_v7


INPUT_CSV = Path(
    "runs/v7_development/v7_labeled_features.csv"
)

OUTPUT_CSV = Path(
    "runs/v7_development/v7_predictions.csv"
)

LABELS = [
    "potential_obstacle",
    "not_path_obstacle",
    "uncertain",
]


def main():
    with INPUT_CSV.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        records = list(csv.DictReader(f))

    if not records:
        raise ValueError("No evaluation records found")

    results = []
    confusion = Counter()

    for record in records:
        contact = (
            record["bottom_center_inside"]
            .strip()
            .lower()
        )

        if contact not in ("true", "false"):
            raise ValueError(
                f"Invalid contact value: {contact}"
            )

        features = {
            "object": record["object"],
            "corridor_overlap": float(
                record["corridor_overlap"]
            ),
            "bottom_center_inside": contact == "true",
        }

        prediction, reason = classify_obstacle_v7(
            features
        )

        ground_truth = record["ground_truth"]

        if ground_truth not in LABELS:
            raise ValueError(
                f"Unknown ground truth: {ground_truth}"
            )

        if prediction not in LABELS:
            raise ValueError(
                f"Unknown prediction: {prediction}"
            )

        confusion[(ground_truth, prediction)] += 1

        results.append({
            **record,
            "v7_prediction": prediction,
            "v7_reason": reason,
            "correct": prediction == ground_truth,
        })

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    total = len(results)
    correct = sum(row["correct"] for row in results)
    abstained = sum(
        row["v7_prediction"] == "uncertain"
        for row in results
    )

    definite_gt = [
        row for row in results
        if row["ground_truth"] != "uncertain"
    ]

    definite_predictions = [
        row for row in definite_gt
        if row["v7_prediction"] != "uncertain"
    ]

    tp = confusion[(
        "potential_obstacle",
        "potential_obstacle"
    )]

    fp = confusion[(
        "not_path_obstacle",
        "potential_obstacle"
    )]

    fn = (
        confusion[(
            "potential_obstacle",
            "not_path_obstacle"
        )]
        + confusion[(
            "potential_obstacle",
            "uncertain"
        )]
    )

    recall = tp / (tp + fn) if tp + fn else 0.0

    print("\nVisionAssist V7 Development Evaluation")
    print("=" * 60)

    print("\nConfusion Matrix")
    print(
        f"{'Ground Truth':<22}"
        + "".join(f"{label[:12]:>15}" for label in LABELS)
    )

    for gt in LABELS:
        print(
            f"{gt:<22}"
            + "".join(
                f"{confusion[(gt, pred)]:>15}"
                for pred in LABELS
            )
        )

    print("\nMetrics")
    print("-" * 60)
    print("Total instances:", total)
    print("Exact label agreement:", f"{correct}/{total}")
    print(
        "Overall abstention rate:",
        f"{abstained / total:.2%}"
    )
    print(
        "Definite-GT prediction coverage:",
        f"{len(definite_predictions)}/{len(definite_gt)}"
    )
    print(
        "Potential obstacle recall "
        "(abstentions counted as misses):",
        f"{recall:.2%}"
    )
    print(
        "False positive potential-obstacle predictions:",
        fp
    )

    print("\nIndividual predictions")
    print("-" * 60)

    for row in results:
        print(
            f"{row['image']:<15} "
            f"{row['object']:<15} "
            f"GT={row['ground_truth']:<19} "
            f"V7={row['v7_prediction']}"
        )

    print("\nSaved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
