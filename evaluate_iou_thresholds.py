import csv
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

IMAGE_DIR = Path("datasets/coco_eval/images/val")
LABEL_DIR = Path("datasets/coco_eval/labels/val")
OUTPUT_FILE = Path("runs/iou_evaluation_summary.csv")

CONFIDENCE_LEVELS = [0.25, 0.50]
IOU_THRESHOLD = 0.50

model = YOLO("models/yolo11n.pt")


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

    return intersection / union if union > 0 else 0


def load_ground_truth(label_path, width, height):
    objects = []

    if not label_path.exists():
        return objects

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            values = line.split()

            if len(values) != 5:
                continue

            cls = int(values[0])
            cx, cy, bw, bh = map(float, values[1:])

            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height

            objects.append({
                "class": cls,
                "box": [x1, y1, x2, y2]
            })

    return objects


def match_predictions(predictions, ground_truth):
    matched_gt = set()

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    predictions.sort(key=lambda item: item["confidence"],
                     reverse=True)

    for prediction in predictions:
        cls = prediction["class"]

        candidates = []

        for index, gt in enumerate(ground_truth):
            if index in matched_gt:
                continue

            if gt["class"] != cls:
                continue

            iou = calculate_iou(
                prediction["box"], gt["box"]
            )

            candidates.append((iou, index))

        if candidates:
            best_iou, best_index = max(candidates)

            if best_iou >= IOU_THRESHOLD:
                tp[cls] += 1
                matched_gt.add(best_index)
                continue

        fp[cls] += 1

    for index, gt in enumerate(ground_truth):
        if index not in matched_gt:
            fn[gt["class"]] += 1

    return tp, fp, fn


image_files = sorted(
    list(IMAGE_DIR.glob("*.jpg")) +
    list(IMAGE_DIR.glob("*.jpeg")) +
    list(IMAGE_DIR.glob("*.png"))
)

all_results = {}

for confidence in CONFIDENCE_LEVELS:

    print(f"\nEvaluating confidence: {confidence}")

    total_tp = defaultdict(int)
    total_fp = defaultdict(int)
    total_fn = defaultdict(int)

    for image_path in image_files:

        result = model.predict(
            source=str(image_path),
            conf=confidence,
            verbose=False
        )[0]

        height, width = result.orig_shape

        label_path = LABEL_DIR / (
            image_path.stem + ".txt"
        )

        ground_truth = load_ground_truth(
            label_path, width, height
        )

        predictions = []

        for box in result.boxes:
            predictions.append({
                "class": int(box.cls[0]),
                "confidence": float(box.conf[0]),
                "box": box.xyxy[0].tolist()
            })

        tp, fp, fn = match_predictions(
            predictions, ground_truth
        )

        for cls in set(tp) | set(fp) | set(fn):
            total_tp[cls] += tp[cls]
            total_fp[cls] += fp[cls]
            total_fn[cls] += fn[cls]

    all_results[confidence] = (
        total_tp, total_fp, total_fn
    )

    tp_sum = sum(total_tp.values())
    fp_sum = sum(total_fp.values())
    fn_sum = sum(total_fn.values())

    precision = tp_sum / (tp_sum + fp_sum) if tp_sum + fp_sum else 0
    recall = tp_sum / (tp_sum + fn_sum) if tp_sum + fn_sum else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"Images: {len(image_files)}")
    print(f"TP: {tp_sum}")
    print(f"FP: {fp_sum}")
    print(f"FN: {fn_sum}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")


# Save overall and per-class results

rows = []

for confidence, counts in all_results.items():
    total_tp, total_fp, total_fn = counts

    classes = set(total_tp) | set(total_fp) | set(total_fn)

    for cls in sorted(classes):
        tp = total_tp[cls]
        fp = total_fp[cls]
        fn = total_fn[cls]

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        rows.append({
            "confidence": confidence,
            "class_id": cls,
            "class_name": model.names[cls],
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "F1": round(f1, 4)
        })

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "confidence", "class_id", "class_name",
        "TP", "FP", "FN", "precision", "recall", "F1"
    ])
    writer.writeheader()
    writer.writerows(rows)

print("\nEvaluation completed.")
print(f"Results saved to: {OUTPUT_FILE}")
