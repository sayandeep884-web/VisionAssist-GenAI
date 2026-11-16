import csv
from pathlib import Path
from collections import Counter

from computer_vision.navigation_v5 import classify_obstacle_v5


INPUT_FILE = Path(
    "runs/v4_validation/instance_predictions.csv"
)

CONTEXT_FILE = Path(
    "runs/v4_validation/moondream_context.csv"
)

OUTPUT_DIR = Path("runs/v5_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = OUTPUT_DIR / "instance_predictions.csv"
METRICS_FILE = OUTPUT_DIR / "metrics.csv"

POSITIVE = "potential_obstacle"
NEGATIVE = "not_path_obstacle"
UNCERTAIN = "uncertain"


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_float(value):
    if value is None or str(value).strip() in ("", "None"):
        return None
    return float(value)


def evaluate(rows, prediction_column, model_name):
    """
    Evaluate only definite ground-truth labels.

    Abstentions are reported separately.
    Positive abstentions are counted as missed detections
    for effective recall.
    """

    definite = [
        row for row in rows
        if row["ground_truth"] in (POSITIVE, NEGATIVE)
    ]

    counts = Counter()

    for row in definite:
        truth = row["ground_truth"]
        pred = row[prediction_column]

        if pred == UNCERTAIN:
            if truth == POSITIVE:
                counts["abstain_positive"] += 1
            else:
                counts["abstain_negative"] += 1

        elif truth == POSITIVE:
            if pred == POSITIVE:
                counts["TP"] += 1
            else:
                counts["FN"] += 1

        elif pred == POSITIVE:
            counts["FP"] += 1
        else:
            counts["TN"] += 1

    tp = counts["TP"]
    fp = counts["FP"]
    tn = counts["TN"]
    fn = counts["FN"]

    ap = counts["abstain_positive"]
    an = counts["abstain_negative"]

    total = len(definite)
    decided = tp + fp + tn + fn

    precision = tp / (tp + fp) if tp + fp else None

    effective_recall = (
        tp / (tp + fn + ap)
        if tp + fn + ap else None
    )

    f1 = (
        2 * precision * effective_recall
        / (precision + effective_recall)
        if precision is not None
        and effective_recall is not None
        and precision + effective_recall > 0
        else None
    )

    return {
        "model": model_name,
        "definite_instances": total,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "abstain_positive": ap,
        "abstain_negative": an,
        "coverage": round(decided / total, 4) if total else None,
        "precision": (
            round(precision, 4)
            if precision is not None else None
        ),
        "effective_recall": (
            round(effective_recall, 4)
            if effective_recall is not None else None
        ),
        "F1": round(f1, 4) if f1 is not None else None,
    }


def main():
    rows = read_csv(INPUT_FILE)
    context_rows = read_csv(CONTEXT_FILE)

    context = {
        row["image"]: row["description"]
        for row in context_rows
        if row["status"] == "success"
        and row["description"].strip()
    }

    if len(rows) != 65:
        raise ValueError(
            f"Expected 65 instances, found {len(rows)}"
        )

    for row in rows:
        image_name = row["image"]

        if image_name not in context:
            raise ValueError(
                f"Missing Moondream context: {image_name}"
            )

        obj = {
            "object": row["object"],
            "normalized_depth": parse_float(
                row["normalized_depth"]
            ),
            "bottom_ratio": parse_float(
                row["bottom_ratio"]
            ),
            "region_overlap": {
                "center": parse_float(
                    row["center_overlap"]
                )
            }
        }

        prediction, reason = classify_obstacle_v5(
            obj,
            context[image_name]
        )

        row["v5_prediction"] = prediction
        row["v5_reason"] = reason

    fields = list(rows[0].keys())

    write_csv(PREDICTIONS_FILE, rows, fields)

    metrics = [
        evaluate(rows, "v3_prediction", "V3"),
        evaluate(rows, "v4_prediction", "V4"),
        evaluate(rows, "v5_prediction", "V5"),
    ]

    metric_fields = list(metrics[0].keys())

    write_csv(METRICS_FILE, metrics, metric_fields)

    print("\nNAVIGATION V5 DEVELOPMENT EVALUATION")
    print("=" * 60)
    print("Total instances:", len(rows))

    for metric in metrics:
        print(f"\n{metric['model']}")
        for key, value in metric.items():
            if key != "model":
                print(f"  {key}: {value}")

    print("\nV5 prediction distribution:")
    for label, count in Counter(
        row["v5_prediction"] for row in rows
    ).items():
        print(f"  {label}: {count}")

    print("\nCritical cases:")
    for row in rows:
        if row["ground_truth"] == POSITIVE or (
            row["ground_truth"] == NEGATIVE
            and row["v3_prediction"] == POSITIVE
        ):
            print(
                row["image"],
                row["object"],
                "| GT:", row["ground_truth"],
                "| V3:", row["v3_prediction"],
                "| V4:", row["v4_prediction"],
                "| V5:", row["v5_prediction"]
            )

    print("\nResults saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()