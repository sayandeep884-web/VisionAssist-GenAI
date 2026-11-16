import csv
import json
import time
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
VISUAL_DIR = OUTPUT_DIR / "v102_visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "v102_results.csv"
OUTPUT_JSON = OUTPUT_DIR / "v102_summary.json"

IOU_THRESHOLDS = [0.30, 0.50]

# Maximum number of proposals per image
MAX_PROPOSALS = 100

# Sliding-window sizes relative to image dimensions
WINDOW_SCALES = [0.15, 0.25, 0.40, 0.60]

# Window movement as a fraction of window size
STRIDE_RATIO = 0.50

# NMS overlap threshold
NMS_THRESHOLD = 0.85


# =====================================================
# INTERSECTION OVER UNION
# =====================================================

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# =====================================================
# SLIDING-WINDOW PROPOSALS
# =====================================================

def sliding_window_proposals(image):

    height, width = image.shape[:2]

    proposals = []

    for scale in WINDOW_SCALES:

        window_width = max(16, int(width * scale))
        window_height = max(16, int(height * scale))

        stride_x = max(1, int(window_width * STRIDE_RATIO))
        stride_y = max(1, int(window_height * STRIDE_RATIO))

        # Include windows touching the right/bottom borders.
        xs = list(range(
            0,
            max(1, width - window_width + 1),
            stride_x
        ))

        ys = list(range(
            0,
            max(1, height - window_height + 1),
            stride_y
        ))

        last_x = max(0, width - window_width)
        last_y = max(0, height - window_height)

        if last_x not in xs:
            xs.append(last_x)

        if last_y not in ys:
            ys.append(last_y)

        for y in ys:
            for x in xs:

                proposals.append((
                    x,
                    y,
                    min(width, x + window_width),
                    min(height, y + window_height)
                ))

    return proposals


# =====================================================
# CONTOUR PROPOSALS
# =====================================================

def contour_proposals(image):

    height, width = image.shape[:2]

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    edges = cv2.Canny(
        blurred, 50, 150
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (7, 7)
    )

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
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

        proposals.append((
            x, y, x + w, y + h
        ))

    return proposals


# =====================================================
# NON-MAXIMUM SUPPRESSION
# =====================================================

def non_maximum_suppression(boxes, threshold):

    # This is a geometry-based deduplication method.
    # It does not assign semantic object confidence.

    if not boxes:
        return []

    boxes = sorted(
        set(boxes),
        key=lambda box: (
            (box[2] - box[0]) *
            (box[3] - box[1])
        ),
        reverse=True
    )

    selected = []

    for candidate in boxes:

        if all(
            calculate_iou(candidate, chosen) < threshold
            for chosen in selected
        ):
            selected.append(candidate)

    return selected


# =====================================================
# PROPOSAL GENERATION
# =====================================================

def generate_proposals(image):

    windows = sliding_window_proposals(image)
    contours = contour_proposals(image)

    combined = windows + contours

    filtered = non_maximum_suppression(
        combined,
        NMS_THRESHOLD
    )

    # This selection favors larger boxes.
    # It is a baseline, not a learned ranking.
    return filtered[:MAX_PROPOSALS]


# =====================================================
# LOAD ANNOTATIONS
# =====================================================

with ANNOTATION_FILE.open(
    "r",
    newline="",
    encoding="utf-8-sig"
) as file:

    annotations = list(csv.DictReader(file))

if len(annotations) != 20:
    raise ValueError(
        f"Expected 20 annotations, found {len(annotations)}"
    )


# =====================================================
# EVALUATION
# =====================================================

results = []

print("\nVISIONASSIST V10.2 MULTI-SCALE REGION PROPOSALS")
print("=" * 70)

for index, annotation in enumerate(
    annotations, start=1
):

    filename = annotation["image"]
    category = annotation["label"]

    image_path = IMAGE_DIR / filename

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    ground_truth = (
        int(float(annotation["x1"])),
        int(float(annotation["y1"])),
        int(float(annotation["x2"])),
        int(float(annotation["y2"]))
    )

    start = time.perf_counter()

    proposals = generate_proposals(image)

    latency = time.perf_counter() - start

    ious = [
        calculate_iou(box, ground_truth)
        for box in proposals
    ]

    best_iou = max(ious, default=0.0)

    match_030 = best_iou >= 0.30
    match_050 = best_iou >= 0.50

    result = {
        "image": filename,
        "category": category,
        "num_proposals": len(proposals),
        "best_iou": round(best_iou, 4),
        "matched_030": match_030,
        "matched_050": match_050,
        "latency": round(latency, 4),
    }

    results.append(result)

    # =================================================
    # VISUALIZATION
    # =================================================

    visualization = image.copy()

    # Green: automatically generated proposals
    for box in proposals:

        x1, y1, x2, y2 = box

        cv2.rectangle(
            visualization,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            1
        )

    # Red: ground-truth annotation
    x1, y1, x2, y2 = ground_truth

    cv2.rectangle(
        visualization,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        3
    )

    cv2.imwrite(
        str(VISUAL_DIR / filename),
        visualization
    )

    print(
        f"[{index:02d}/20] {filename} | "
        f"GT={category:<13} | "
        f"Proposals={len(proposals):3d} | "
        f"Best IoU={best_iou:.3f} | "
        f"@0.30={match_030} | "
        f"@0.50={match_050} | "
        f"Time={latency:.3f}s"
    )


# =====================================================
# SAVE CSV
# =====================================================

with OUTPUT_CSV.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# =====================================================
# SUMMARY
# =====================================================

total = len(results)

matched_030 = sum(
    row["matched_030"] for row in results
)

matched_050 = sum(
    row["matched_050"] for row in results
)

summary = {
    "total_images": total,
    "matched_at_030": matched_030,
    "matched_at_050": matched_050,
    "recall_at_030": round(
        matched_030 / total, 4
    ),
    "recall_at_050": round(
        matched_050 / total, 4
    ),
    "average_best_iou": round(
        sum(row["best_iou"] for row in results) / total,
        4
    ),
    "average_proposals": round(
        sum(row["num_proposals"] for row in results) / total,
        2
    ),
    "average_latency": round(
        sum(row["latency"] for row in results) / total,
        4
    ),
    "category_results": {},
}

categories = sorted(
    set(row["category"] for row in results)
)

for category in categories:

    subset = [
        row for row in results
        if row["category"] == category
    ]

    summary["category_results"][category] = {
        "images": len(subset),
        "matched_030": sum(
            row["matched_030"] for row in subset
        ),
        "matched_050": sum(
            row["matched_050"] for row in subset
        ),
    }

with OUTPUT_JSON.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)


# =====================================================
# PRINT SUMMARY
# =====================================================

print("\n" + "=" * 70)
print("V10.2 EVALUATION COMPLETE")
print("=" * 70)

print("Total images:", total)

print(
    "Proposal recall @ IoU 0.30:",
    f"{matched_030}/{total}",
    f"({summary['recall_at_030'] * 100:.2f}%)"
)

print(
    "Proposal recall @ IoU 0.50:",
    f"{matched_050}/{total}",
    f"({summary['recall_at_050'] * 100:.2f}%)"
)

print(
    "Average best IoU:",
    summary["average_best_iou"]
)

print(
    "Average proposals/image:",
    summary["average_proposals"]
)

print(
    "Average proposal time:",
    summary["average_latency"],
    "seconds"
)

print("\nCategory results:")

for category, item in summary["category_results"].items():

    print(
        f"  {category:<15} "
        f"@0.30={item['matched_030']}/{item['images']} "
        f"@0.50={item['matched_050']}/{item['images']}"
    )

print("\nResults saved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)
print("Visualizations:", VISUAL_DIR)

print("=" * 70)
