import csv
import json
from pathlib import Path

import cv2
import numpy as np


# =====================================================
# CONFIGURATION
# =====================================================

IMAGE_DIR = Path("datasets/v9_development/images")
ANNOTATION_FILE = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v10_region_proposals")
VISUAL_DIR = OUTPUT_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "v101_results.csv"
OUTPUT_JSON = OUTPUT_DIR / "v101_summary.json"

IOU_THRESHOLD = 0.30
MAX_PROPOSALS = 20


# =====================================================
# IOU CALCULATION
# =====================================================

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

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
# GENERATE REGION PROPOSALS
# =====================================================

def generate_proposals(image):

    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (7, 7)
    )

    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    proposals = []

    image_area = width * height

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        area = w * h

        if area < image_area * 0.002:
            continue

        if area > image_area * 0.90:
            continue

        if w < 12 or h < 12:
            continue

        proposals.append(
            (x, y, x + w, y + h)
        )

    # Largest regions first
    proposals.sort(
        key=lambda box: (
            (box[2] - box[0]) *
            (box[3] - box[1])
        ),
        reverse=True
    )

    return proposals[:MAX_PROPOSALS]


# =====================================================
# LOAD ANNOTATIONS
# =====================================================

with ANNOTATION_FILE.open(
    "r", newline="", encoding="utf-8-sig"
) as file:

    annotations = list(csv.DictReader(file))


# =====================================================
# RUN EVALUATION
# =====================================================

results = []

print("\nVISIONASSIST V10.1 AUTOMATIC REGION PROPOSALS")
print("=" * 65)

for index, annotation in enumerate(annotations, start=1):

    filename = annotation["image"]
    label = annotation["label"]

    image_path = IMAGE_DIR / filename

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    height, width = image.shape[:2]

    ground_truth = (
        int(float(annotation["x1"])),
        int(float(annotation["y1"])),
        int(float(annotation["x2"])),
        int(float(annotation["y2"]))
    )

    proposals = generate_proposals(image)

    ious = [
        calculate_iou(proposal, ground_truth)
        for proposal in proposals
    ]

    best_iou = max(ious, default=0.0)

    matched = best_iou >= IOU_THRESHOLD

    result = {
        "image": filename,
        "ground_truth": label,
        "num_proposals": len(proposals),
        "best_iou": round(best_iou, 4),
        "matched": matched,
    }

    results.append(result)

    visualization = image.copy()

    # Draw proposals in green
    for box in proposals:

        x1, y1, x2, y2 = box

        cv2.rectangle(
            visualization,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    # Ground-truth box in red
    x1, y1, x2, y2 = ground_truth

    cv2.rectangle(
        visualization,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        2
    )

    cv2.imwrite(
        str(VISUAL_DIR / filename),
        visualization
    )

    print(
        f"[{index}/{len(annotations)}] "
        f"{filename} | "
        f"GT={label} | "
        f"Proposals={len(proposals)} | "
        f"Best IoU={best_iou:.3f} | "
        f"Matched={matched}"
    )


# =====================================================
# SAVE RESULTS
# =====================================================

with OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image",
            "ground_truth",
            "num_proposals",
            "best_iou",
            "matched",
        ]
    )

    writer.writeheader()
    writer.writerows(results)


matched_count = sum(
    row["matched"] for row in results
)

total = len(results)

average_iou = (
    sum(row["best_iou"] for row in results) / total
    if total else 0
)

summary = {
    "total_images": total,
    "matched_images": matched_count,
    "proposal_recall_at_iou_030": (
        round(matched_count / total, 4)
        if total else 0
    ),
    "average_best_iou": round(average_iou, 4),
    "iou_threshold": IOU_THRESHOLD,
    "max_proposals": MAX_PROPOSALS,
}

with OUTPUT_JSON.open(
    "w", encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)


print("\n" + "=" * 65)
print("V10.1 EVALUATION COMPLETE")
print("=" * 65)

print("Total images:", total)
print("Matched images:", matched_count)
print(
    "Proposal recall @ IoU 0.30:",
    f"{summary['proposal_recall_at_iou_030'] * 100:.2f}%"
)
print("Average best IoU:", summary["average_best_iou"])

print("\nResults:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)
print("Visualizations:", VISUAL_DIR)

print("=" * 65)