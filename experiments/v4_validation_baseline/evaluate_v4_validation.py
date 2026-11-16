import csv
import importlib.util
from collections import Counter
from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation_v3 import analyze_obstacles


IMAGE_DIR = Path("datasets/navigation_validation/images")
ANNOTATION_DIR = Path("datasets/navigation_validation/annotations")
OUTPUT_DIR = Path("runs/v4_validation")

LABELS_FILE = ANNOTATION_DIR / "labels_instances.csv"
MANIFEST_FILE = ANNOTATION_DIR / "image_manifest.csv"
CONTEXT_FILE = OUTPUT_DIR / "moondream_context.csv"

BASELINE_FILE = Path(
    "experiments/v4_baseline/evaluate_v4_instances.py"
)

IOU_THRESHOLD = 0.50


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_frozen_baseline():
    spec = importlib.util.spec_from_file_location(
        "frozen_v4_baseline", BASELINE_FILE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_box(row):
    return [
        float(row[key])
        for key in ("x1", "y1", "x2", "y2")
    ]


def match_instances(predictions, annotations, iou_function):
    """
    One-to-one matching of same-class boxes.
    Highest IoU pairs are assigned first.
    """
    candidates = []

    for p_idx, pred in enumerate(predictions):
        for a_idx, ann in enumerate(annotations):

            if pred["object"].lower() != ann["object"].lower():
                continue

            iou = iou_function(
                pred["box"],
                parse_box(ann)
            )

            if iou >= IOU_THRESHOLD:
                candidates.append((iou, p_idx, a_idx))

    candidates.sort(reverse=True)

    matched = []
    used_predictions = set()
    used_annotations = set()

    for iou, p_idx, a_idx in candidates:
        if p_idx in used_predictions or a_idx in used_annotations:
            continue

        used_predictions.add(p_idx)
        used_annotations.add(a_idx)

        matched.append((p_idx, a_idx, iou))

    return matched, used_predictions, used_annotations


def calculate_metrics(rows, prediction_key):
    """
    Binary metrics on definite ground-truth labels.

    'uncertain' predictions count as abstentions.
    Coverage and selective accuracy are reported
    separately from potential-obstacle recall.
    """
    definite = [
        row for row in rows
        if row["ground_truth"] in (
            "potential_obstacle",
            "not_path_obstacle"
        )
    ]

    tp = fp = tn = fn = abstain_positive = abstain_negative = 0

    for row in definite:
        truth = row["ground_truth"]
        prediction = row[prediction_key]

        if prediction == "uncertain":
            if truth == "potential_obstacle":
                abstain_positive += 1
            else:
                abstain_negative += 1

        elif truth == "potential_obstacle":
            if prediction == "potential_obstacle":
                tp += 1
            else:
                fn += 1

        else:
            if prediction == "potential_obstacle":
                fp += 1
            else:
                tn += 1

    # For safety-oriented detection, abstentions on
    # positive cases are not credited as detections.
    recall_denominator = tp + fn + abstain_positive

    precision = tp / (tp + fp) if tp + fp else None
    recall = (
        tp / recall_denominator
        if recall_denominator else None
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0
        else None
    )

    decided = tp + fp + tn + fn
    total = len(definite)

    return {
        "evaluated_definite": total,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "abstain_positive": abstain_positive,
        "abstain_negative": abstain_negative,
        "coverage": round(decided / total, 4) if total else None,
        "selective_accuracy": (
            round((tp + tn) / decided, 4)
            if decided else None
        ),
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "F1": round(f1, 4) if f1 is not None else None,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline = load_frozen_baseline()

    labels = read_csv(LABELS_FILE)
    manifest = read_csv(MANIFEST_FILE)
    context_rows = read_csv(CONTEXT_FILE)

    if any(row["review_status"] != "reviewed" for row in labels):
        raise ValueError("Instance annotations are not fully reviewed.")

    if any(row["review_status"] != "reviewed" for row in manifest):
        raise ValueError("Scene annotations are not fully reviewed.")

    context = {
        row["image"]: row
        for row in context_rows
        if row["status"] == "success"
        and row["description"].strip()
    }

    if len(context) != len(manifest):
        raise ValueError("Missing successful Moondream descriptions.")

    all_results = []
    unmatched_annotations = []
    unmatched_predictions = []
    image_summary = []

    print("Frozen Navigation V4 Validation")
    print("=" * 55)

    for index, image_row in enumerate(manifest, start=1):
        image_name = image_row["image"]
        image_path = IMAGE_DIR / image_name

        print(f"[{index}/{len(manifest)}] {image_name}")

        detections = detect_objects(str(image_path))
        depth_map = estimate_depth(str(image_path))

        features = analyze_obstacles(detections, depth_map)

        image_labels = [
            row for row in labels
            if row["image"] == image_name
        ]

        if len(features) != len(detections):
            raise ValueError(
                f"Feature/detection count mismatch: {image_name}"
            )

        matched, used_pred, used_ann = match_instances(
            features,
            image_labels,
            baseline.calculate_iou
        )

        description = context[image_name]["description"]

        for p_idx, a_idx, iou in matched:
            obj = features[p_idx]
            ann = image_labels[a_idx]

            v3_prediction = (
                "potential_obstacle"
                if baseline.v3_candidate(obj)
                else "not_path_obstacle"
            )

            v4_prediction, reason = baseline.v4_classify(
                obj, description
            )

            all_results.append({
                "image": image_name,
                "object": obj["object"],
                "instance_id": ann["instance_id"],
                "iou": round(iou, 4),
                "ground_truth": ann["relevance_label"],
                "v3_prediction": v3_prediction,
                "v4_prediction": v4_prediction,
                "v4_reason": reason,
                "normalized_depth": obj["normalized_depth"],
                "bottom_ratio": obj["bottom_ratio"],
                "center_overlap": obj["region_overlap"]["center"],
            })

        for a_idx, ann in enumerate(image_labels):
            if a_idx not in used_ann:
                unmatched_annotations.append({
                    "image": image_name,
                    "object": ann["object"],
                    "instance_id": ann["instance_id"],
                    "ground_truth": ann["relevance_label"],
                })

        for p_idx, obj in enumerate(features):
            if p_idx not in used_pred:
                unmatched_predictions.append({
                    "image": image_name,
                    "object": obj["object"],
                    "confidence": obj["confidence"],
                })

        image_summary.append({
            "image": image_name,
            "detections": len(detections),
            "annotations": len(image_labels),
            "matched": len(matched),
            "scene_hazard_label": image_row["scene_hazard_label"],
        })

    write_csv(
        OUTPUT_DIR / "instance_predictions.csv",
        all_results,
        [
            "image", "object", "instance_id", "iou",
            "ground_truth", "v3_prediction",
            "v4_prediction", "v4_reason",
            "normalized_depth", "bottom_ratio",
            "center_overlap"
        ]
    )

    write_csv(
        OUTPUT_DIR / "unmatched_annotations.csv",
        unmatched_annotations,
        ["image", "object", "instance_id", "ground_truth"]
    )

    write_csv(
        OUTPUT_DIR / "unmatched_predictions.csv",
        unmatched_predictions,
        ["image", "object", "confidence"]
    )

    write_csv(
        OUTPUT_DIR / "image_summary.csv",
        image_summary,
        [
            "image", "detections", "annotations",
            "matched", "scene_hazard_label"
        ]
    )

    metrics = []

    for model_name, column in [
        ("V3", "v3_prediction"),
        ("V4", "v4_prediction"),
    ]:
        result = calculate_metrics(all_results, column)
        result["model"] = model_name
        metrics.append(result)

    write_csv(
        OUTPUT_DIR / "metrics.csv",
        metrics,
        [
            "model", "evaluated_definite",
            "TP", "FP", "TN", "FN",
            "abstain_positive", "abstain_negative",
            "coverage", "selective_accuracy",
            "precision", "recall", "F1"
        ]
    )

    print("\n" + "=" * 55)
    print("VALIDATION SUMMARY")
    print("=" * 55)
    print("Images:", len(manifest))
    print("Reviewed instances:", len(labels))
    print("Matched instances:", len(all_results))
    print("Unmatched annotations:", len(unmatched_annotations))
    print("Unmatched predictions:", len(unmatched_predictions))

    for row in metrics:
        print(f"\n{row['model']} metrics:")
        for key, value in row.items():
            if key != "model":
                print(f"  {key}: {value}")

    print("\nV4 prediction distribution:")
    for label, count in Counter(
        row["v4_prediction"] for row in all_results
    ).items():
        print(f"  {label}: {count}")

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()