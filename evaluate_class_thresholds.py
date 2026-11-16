from pathlib import Path
import csv
from collections import defaultdict

from ultralytics import YOLO


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_PATH = "models/yolo11n.pt"

IMAGE_DIR = Path("datasets/coco_eval/images/val")
LABEL_DIR = Path("datasets/coco_eval/labels/val")

OUTPUT_DIR = Path("runs")
OUTPUT_FILE = OUTPUT_DIR / "class_threshold_comparison.csv"

IOU_THRESHOLD = 0.50

# Baseline: every class uses 0.50
BASELINE_THRESHOLD = 0.50

# Experimental class-specific thresholds
CLASS_THRESHOLDS = {
    "person": 0.35,
    "chair": 0.25,
    "backpack": 0.30,
    "suitcase": 0.30,
    "bottle": 0.30,
    "couch": 0.30,
}

# Low prediction threshold so we can apply
# our own threshold separately for each class.
PREDICTION_CONFIDENCE = 0.01


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

CLASS_NAMES = model.names

NAME_TO_ID = {
    name: class_id
    for class_id, name in CLASS_NAMES.items()
}

print("Model loaded successfully.")


# --------------------------------------------------
# IOU CALCULATION
# --------------------------------------------------

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(
        0, box1[3] - box1[1]
    )

    area2 = max(0, box2[2] - box2[0]) * max(
        0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# --------------------------------------------------
# READ GROUND TRUTH LABELS
# --------------------------------------------------

def read_ground_truth(label_path, image_width, image_height):

    ground_truth = defaultdict(list)

    if not label_path.exists():
        return ground_truth

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            center_x = float(values[1]) * image_width
            center_y = float(values[2]) * image_height

            width = float(values[3]) * image_width
            height = float(values[4]) * image_height

            x1 = center_x - width / 2
            y1 = center_y - height / 2
            x2 = center_x + width / 2
            y2 = center_y + height / 2

            ground_truth[class_id].append(
                [x1, y1, x2, y2]
            )

    return ground_truth


# --------------------------------------------------
# GET CONFIDENCE THRESHOLD
# --------------------------------------------------

def get_threshold(class_id, experiment):

    class_name = CLASS_NAMES[class_id]

    if experiment == "baseline":
        return BASELINE_THRESHOLD

    return CLASS_THRESHOLDS.get(
        class_name,
        BASELINE_THRESHOLD
    )


# --------------------------------------------------
# EVALUATE ONE EXPERIMENT
# --------------------------------------------------

def evaluate_experiment(images, predictions_by_image, experiment):

    counts = defaultdict(
        lambda: {"TP": 0, "FP": 0, "FN": 0}
    )

    for image_path in images:

        label_path = LABEL_DIR / (image_path.stem + ".txt")

        result = predictions_by_image[image_path.name]

        image_height, image_width = result.orig_shape

        ground_truth = read_ground_truth(
            label_path,
            image_width,
            image_height
        )

        predictions = defaultdict(list)

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            threshold = get_threshold(class_id, experiment)

            if confidence < threshold:
                continue

            coordinates = box.xyxy[0].tolist()

            predictions[class_id].append({
                "box": coordinates,
                "confidence": confidence
            })

        all_classes = set(ground_truth) | set(predictions)

        for class_id in all_classes:

            gt_boxes = ground_truth[class_id]

            predicted_boxes = sorted(
                predictions[class_id],
                key=lambda item: item["confidence"],
                reverse=True
            )

            matched_gt = set()

            for prediction in predicted_boxes:

                best_iou = 0
                best_gt_index = -1

                for index, gt_box in enumerate(gt_boxes):

                    if index in matched_gt:
                        continue

                    iou = calculate_iou(
                        prediction["box"],
                        gt_box
                    )

                    if iou > best_iou:
                        best_iou = iou
                        best_gt_index = index

                if best_iou >= IOU_THRESHOLD:

                    counts[class_id]["TP"] += 1
                    matched_gt.add(best_gt_index)

                else:

                    counts[class_id]["FP"] += 1

            counts[class_id]["FN"] += (
                len(gt_boxes) - len(matched_gt)
            )

    return counts


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return precision, recall, f1


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    images = sorted(
        list(IMAGE_DIR.glob("*.jpg")) +
        list(IMAGE_DIR.glob("*.jpeg")) +
        list(IMAGE_DIR.glob("*.png"))
    )

    if not images:
        raise FileNotFoundError(
            f"No images found in {IMAGE_DIR}"
        )

    print(f"\nImages found: {len(images)}")

    print("\nRunning YOLO predictions once...")

    predictions_by_image = {}

    for index, image_path in enumerate(images, start=1):

        result = model.predict(
            source=str(image_path),
            conf=PREDICTION_CONFIDENCE,
            verbose=False,
            device="cpu"
        )[0]

        predictions_by_image[image_path.name] = result

        if index % 10 == 0:
            print(f"Processed {index}/{len(images)} images")

    print("\nEvaluating baseline threshold...")

    baseline = evaluate_experiment(
        images,
        predictions_by_image,
        "baseline"
    )

    print("Evaluating class-specific thresholds...")

    custom = evaluate_experiment(
        images,
        predictions_by_image,
        "custom"
    )

    OUTPUT_DIR.mkdir(exist_ok=True)

    rows = []

    for experiment_name, results in [
        ("baseline_0.50", baseline),
        ("class_specific", custom)
    ]:

        total_tp = 0
        total_fp = 0
        total_fn = 0

        for class_id in sorted(CLASS_NAMES):

            values = results[class_id]

            tp = values["TP"]
            fp = values["FP"]
            fn = values["FN"]

            total_tp += tp
            total_fp += fp
            total_fn += fn

            precision, recall, f1 = calculate_metrics(
                tp, fp, fn
            )

            rows.append({
                "experiment": experiment_name,
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "threshold": get_threshold(
                    class_id,
                    "baseline" if experiment_name == "baseline_0.50"
                    else "custom"
                ),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "F1": round(f1, 4)
            })

        precision, recall, f1 = calculate_metrics(
            total_tp,
            total_fp,
            total_fn
        )

        rows.append({
            "experiment": experiment_name,
            "class_id": "ALL",
            "class_name": "ALL_CLASSES",
            "threshold": "mixed" if experiment_name == "class_specific" else 0.50,
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "F1": round(f1, 4)
        })

    fieldnames = [
        "experiment",
        "class_id",
        "class_name",
        "threshold",
        "TP",
        "FP",
        "FN",
        "precision",
        "recall",
        "F1"
    ]

    with open(OUTPUT_FILE, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nEvaluation completed!")
    print(f"Results saved to: {OUTPUT_FILE}")

    print("\nOVERALL RESULTS")

    for row in rows:

        if row["class_name"] == "ALL_CLASSES":

            print(f"\n{row['experiment']}")
            print(f"TP: {row['TP']}")
            print(f"FP: {row['FP']}")
            print(f"FN: {row['FN']}")
            print(f"Precision: {row['precision']}")
            print(f"Recall: {row['recall']}")
            print(f"F1: {row['F1']}")


if __name__ == "__main__":
    main()