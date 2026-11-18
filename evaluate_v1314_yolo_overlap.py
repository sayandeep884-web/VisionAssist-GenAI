import csv
import math
from pathlib import Path

import pandas as pd

from computer_vision.detector import detect_objects


ROOT = Path("datasets/v122_balanced_frozen")
OUTPUT = Path("runs/v1314_yolo_overlap")
OUTPUT.mkdir(parents=True, exist_ok=True)


def calculate_iou(box_a, box_b):
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0

    values = [float(v) for v in (*box_a, *box_b)]

    if not all(math.isfinite(v) for v in values):
        return 0.0

    ax1, ay1, ax2, ay2 = values[:4]
    bx1, by1, bx2, by2 = values[4:]

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    if area_a <= 0 or area_b <= 0:
        return 0.0

    intersection = (
        max(0, min(ax2, bx2) - max(ax1, bx1))
        * max(0, min(ay2, by2) - max(ay1, by1))
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def main():
    gt = pd.read_csv(
        ROOT / "annotations/ground_truth.csv"
    )

    assert len(gt) == 60
    assert gt["image"].is_unique

    rows = []

    for index, record in enumerate(
        gt.itertuples(index=False), start=1
    ):
        image_path = ROOT / "images" / record.image

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        gt_box = [
            record.x1, record.y1,
            record.x2, record.y2
        ]

        detections = detect_objects(str(image_path))

        overlaps = [
            (calculate_iou(gt_box, d["box"]), d)
            for d in detections
        ]

        if overlaps:
            best_iou, best_detection = max(
                overlaps, key=lambda item: item[0]
            )
            best_class = best_detection["object"]
            best_confidence = best_detection["confidence"]
        else:
            best_iou = 0.0
            best_class = ""
            best_confidence = None

        rows.append({
            "image": record.image,
            "label": record.label,
            "detections": len(detections),
            "best_iou": round(best_iou, 6),
            "overlap_030": int(best_iou >= 0.30),
            "overlap_050": int(best_iou >= 0.50),
            "best_yolo_class": best_class,
            "best_yolo_confidence": best_confidence,
        })

        print(
            f"[{index:02d}/60] "
            f"{record.label:15s} | "
            f"detections={len(detections):2d} | "
            f"IoU={best_iou:.3f} | "
            f"{record.image}",
            flush=True,
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT / "per_image_results.csv",
        index=False,
    )

    summary = df.groupby("label").agg(
        images=("image", "count"),
        zero_detections=(
            "detections",
            lambda values: int((values == 0).sum())
        ),
        mean_best_iou=("best_iou", "mean"),
        overlap_030=("overlap_030", "mean"),
        overlap_050=("overlap_050", "mean"),
    )

    summary.to_csv(
        OUTPUT / "category_summary.csv"
    )

    print("\nV13.14 CATEGORY SUMMARY")
    print("=" * 75)
    print(summary.round(4).to_string())

    print("\nV13.14 OVERALL SUMMARY")
    print("=" * 75)

    print("Images:", len(df))
    print("Zero detections:", int((df["detections"] == 0).sum()))
    print("Mean best IoU:", round(df["best_iou"].mean(), 4))
    print("Overlap@0.30:", round(df["overlap_030"].mean(), 4))
    print("Overlap@0.50:", round(df["overlap_050"].mean(), 4))

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()