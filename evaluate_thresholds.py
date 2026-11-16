from ultralytics import YOLO
import csv
from pathlib import Path

model = YOLO("models/yolo11n.pt")

thresholds = [0.25, 0.35, 0.50]
results = []

print("\nYOLO11n Confidence Threshold Evaluation")
print("=" * 50)

for threshold in thresholds:

    print(f"\nTesting confidence threshold: {threshold}")

    metrics = model.val(
        data="datasets/coco_eval/data.yaml",
        imgsz=640,
        batch=8,
        device="cpu",
        conf=threshold,
        plots=False,
        verbose=False,
        project="runs/val_thresholds",
        name=f"conf_{threshold:.2f}",
        exist_ok=True
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    row = {
        "confidence": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map)
    }

    results.append(row)

    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")

# Save results
output_file = Path("runs/val_thresholds/threshold_comparison.csv")
output_file.parent.mkdir(parents=True, exist_ok=True)

with output_file.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n========== FINAL COMPARISON ==========")

for row in results:
    print(
        f"Confidence: {row['confidence']:.2f} | "
        f"Precision: {row['precision']:.4f} | "
        f"Recall: {row['recall']:.4f} | "
        f"F1: {row['f1_score']:.4f}"
    )

print(f"\nCSV saved at: {output_file}")
