import csv
import time
from collections import Counter, defaultdict
from pathlib import Path

from computer_vision.detector import detect_objects
from computer_vision.midas_depth import estimate_depth
from computer_vision.navigation_v3 import analyze_obstacles
from computer_vision.navigation_v5 import classify_obstacle_v5
from genai.moondream_analyzer import analyze_scene


# =====================================================
# CONFIGURATION
# =====================================================

DATASET = Path("datasets/navigation_test_v5")
IMAGE_DIR = DATASET / "images"
ANNOTATION_CSV = DATASET / "annotations" / "labels_instances.csv"

OUTPUT_DIR = Path("runs/v5_outdoor")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONTEXT_CSV = OUTPUT_DIR / "moondream_context.csv"
PREDICTION_CSV = OUTPUT_DIR / "instance_predictions.csv"
METRICS_CSV = OUTPUT_DIR / "metrics.csv"
UNMATCHED_CSV = OUTPUT_DIR / "unmatched_annotations.csv"

IOU_THRESHOLD = 0.50

LABELS = {
    "potential_obstacle",
    "not_path_obstacle",
    "uncertain",
}


# =====================================================
# CSV UTILITIES
# =====================================================

def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# =====================================================
# BOUNDING BOX IOU
# =====================================================

def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# =====================================================
# MATCH SAVED ANNOTATIONS TO DETECTIONS
# =====================================================

def match_instances(annotations, obstacles):
    """
    Match by object class and bounding-box IoU.

    Each predicted detection can match at most one
    annotation. Matching is one-to-one.
    """

    candidates = []

    for annotation_index, ann in enumerate(annotations):
        ann_box = [
            float(ann["x1"]),
            float(ann["y1"]),
            float(ann["x2"]),
            float(ann["y2"]),
        ]

        for prediction_index, obj in enumerate(obstacles):
            if ann["object"].strip().lower() != str(
                obj["object"]
            ).strip().lower():
                continue

            iou = calculate_iou(ann_box, obj["box"])

            if iou >= IOU_THRESHOLD:
                candidates.append(
                    (iou, annotation_index, prediction_index)
                )

    candidates.sort(reverse=True)

    matched_annotations = set()
    matched_predictions = set()
    matches = []

    for iou, ann_index, pred_index in candidates:
        if ann_index in matched_annotations:
            continue

        if pred_index in matched_predictions:
            continue

        matched_annotations.add(ann_index)
        matched_predictions.add(pred_index)

        matches.append(
            (annotations[ann_index], obstacles[pred_index], iou)
        )

    unmatched = [
        ann for index, ann in enumerate(annotations)
        if index not in matched_annotations
    ]

    return matches, unmatched, len(obstacles) - len(matched_predictions)


# =====================================================
# LOAD OR GENERATE MOONDREAM CONTEXT
# =====================================================

def load_context_cache():
    cache = {}

    if CONTEXT_CSV.exists():
        for row in read_csv(CONTEXT_CSV):
            cache[row["image"]] = row

    return cache


def save_context_cache(cache):
    columns = [
        "image",
        "status",
        "description",
        "latency",
    ]

    write_csv(
        CONTEXT_CSV,
        [cache[key] for key in sorted(cache)],
        columns,
    )


def get_context(image_path, cache):
    name = image_path.name

    if name in cache:
        saved = cache[name]

        if (
            saved["status"] == "success"
            and saved["description"].strip()
        ):
            return saved

    start = time.perf_counter()

    try:
        result = analyze_scene(str(image_path))

        status = str(result.get("status", "error"))
        description = str(result.get("description") or "")

        if status != "success" or not description.strip():
            status = "error"
            description = ""

    except Exception as exc:
        status = "error"
        description = ""
        print(f"Moondream error for {name}: {exc}")

    latency = round(time.perf_counter() - start, 3)

    record = {
        "image": name,
        "status": status,
        "description": description,
        "latency": latency,
    }

    cache[name] = record
    save_context_cache(cache)

    return record


# =====================================================
# METRICS
# =====================================================

def calculate_metrics(rows):
    """
    Evaluate only definite ground-truth labels.

    'uncertain' predictions count as abstentions.
    They are not counted as correct classifications.

    Positive-class recall uses all labeled positives,
    including positives on which V5 abstained.
    """

    definite = [
        row for row in rows
        if row["ground_truth"] in {
            "potential_obstacle",
            "not_path_obstacle",
        }
    ]

    tp = fp = tn = fn = 0
    abstain_positive = 0
    abstain_negative = 0

    for row in definite:
        gt = row["ground_truth"]
        pred = row["v5_prediction"]

        if gt == "potential_obstacle":
            if pred == "potential_obstacle":
                tp += 1
            elif pred == "not_path_obstacle":
                fn += 1
            else:
                abstain_positive += 1

        elif gt == "not_path_obstacle":
            if pred == "not_path_obstacle":
                tn += 1
            elif pred == "potential_obstacle":
                fp += 1
            else:
                abstain_negative += 1

    total = len(definite)
    covered = tp + fp + tn + fn

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else None
    )

    # Abstained positives are not successfully detected.
    recall = (
        tp / (tp + fn + abstain_positive)
        if tp + fn + abstain_positive > 0 else None
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0
        else None
    )

    coverage = covered / total if total else None

    selective_accuracy = (
        (tp + tn) / covered if covered else None
    )

    return {
        "total_definite": total,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "abstain_positive": abstain_positive,
        "abstain_negative": abstain_negative,
        "covered": covered,
        "coverage": coverage,
        "selective_accuracy": selective_accuracy,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "ground_truth_uncertain": sum(
            row["ground_truth"] == "uncertain"
            for row in rows
        ),
    }


# =====================================================
# MAIN EVALUATION
# =====================================================

def main():
    annotations = read_csv(ANNOTATION_CSV)

    if len(annotations) != 136:
        raise ValueError(
            f"Expected 136 annotations, found {len(annotations)}"
        )

    for row in annotations:
        if row["review_status"].strip().lower() != "reviewed":
            raise ValueError("Dataset contains unreviewed annotations.")

        if row["relevance_label"] not in LABELS:
            raise ValueError(
                f"Invalid label: {row['relevance_label']}"
            )

    images = sorted(IMAGE_DIR.glob("*.jpg"))

    if len(images) != 26:
        raise ValueError(
            f"Expected 26 images, found {len(images)}"
        )

    annotations_by_image = defaultdict(list)

    for row in annotations:
        annotations_by_image[row["image"]].append(row)

    image_names = {image.name for image in images}

    if set(annotations_by_image) != image_names:
        raise ValueError(
            "Annotation image names do not match the image folder."
        )

    context_cache = load_context_cache()

    prediction_rows = []
    unmatched_rows = []

    total_unmatched_predictions = 0

    print("\nVisionAssist V5 Outdoor Evaluation")
    print("=" * 55)
    print("Images:", len(images))
    print("Reviewed annotations:", len(annotations))
    print("IoU threshold:", IOU_THRESHOLD)
    print("=" * 55)

    for index, image_path in enumerate(images, start=1):
        print(f"\n[{index}/{len(images)}] {image_path.name}")

        detections = detect_objects(
            str(image_path),
            confidence=0.25
        )
        depth_map = estimate_depth(str(image_path))

        obstacles = analyze_obstacles(
            detections,
            depth_map,
        )

        context = get_context(
            image_path,
            context_cache,
        )

        description = (
            context["description"]
            if context["status"] == "success"
            else ""
        )

        matches, unmatched, unmatched_prediction_count = (
            match_instances(
                annotations_by_image[image_path.name],
                obstacles,
            )
        )

        total_unmatched_predictions += unmatched_prediction_count

        for ann in unmatched:
            unmatched_rows.append({
                "image": image_path.name,
                "object": ann["object"],
                "instance_id": ann["instance_id"],
                "ground_truth": ann["relevance_label"],
            })

        for ann, obj, iou in matches:
            # If scene context failed, mark the prediction
            # as uncertain instead of evaluating incomplete input.
            if context["status"] != "success":
                prediction = "uncertain"
                reason = "Moondream context unavailable"
            else:
                prediction, reason = classify_obstacle_v5(
                    obj,
                    description,
                )

            overlap = obj.get("region_overlap") or {}

            prediction_rows.append({
                "image": image_path.name,
                "object": ann["object"],
                "instance_id": ann["instance_id"],
                "ground_truth": ann["relevance_label"],
                "v5_prediction": prediction,
                "v5_reason": reason,
                "iou": round(iou, 4),
                "normalized_depth": obj.get("normalized_depth"),
                "bottom_ratio": obj.get("bottom_ratio"),
                "center_overlap": overlap.get("center"),
                "moondream_status": context["status"],
            })

        print("Detections:", len(detections))
        print("Matched:", len(matches))
        print("Unmatched annotations:", len(unmatched))
        print("Moondream:", context["status"])

    prediction_columns = [
        "image",
        "object",
        "instance_id",
        "ground_truth",
        "v5_prediction",
        "v5_reason",
        "iou",
        "normalized_depth",
        "bottom_ratio",
        "center_overlap",
        "moondream_status",
    ]

    write_csv(
        PREDICTION_CSV,
        prediction_rows,
        prediction_columns,
    )

    write_csv(
        UNMATCHED_CSV,
        unmatched_rows,
        ["image", "object", "instance_id", "ground_truth"],
    )

    # Do not report a complete evaluation if annotations
    # could not be matched to the current detections.
    if unmatched_rows or total_unmatched_predictions:
        print("\nWARNING: Detection matching is incomplete.")
        print("Review unmatched instances before interpreting metrics.")
        print("Unmatched annotations:", len(unmatched_rows))
        print("Unmatched predictions:", total_unmatched_predictions)
        print("Predictions saved:", PREDICTION_CSV)
        return

    metrics = calculate_metrics(prediction_rows)

    write_csv(
        METRICS_CSV,
        [metrics],
        list(metrics.keys()),
    )

    print("\n" + "=" * 55)
    print("V5 OUTDOOR RESULTS")
    print("=" * 55)

    print("Matched instances:", len(prediction_rows))
    print("Ground-truth distribution:",
          dict(Counter(
              row["ground_truth"]
              for row in prediction_rows
          )))
    print("V5 prediction distribution:",
          dict(Counter(
              row["v5_prediction"]
              for row in prediction_rows
          )))

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nSaved files:")
    print(PREDICTION_CSV)
    print(METRICS_CSV)
    print(CONTEXT_CSV)
    print(UNMATCHED_CSV)


if __name__ == "__main__":
    main()
