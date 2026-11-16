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
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "v103_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v103_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "v103_summary.json"

BUDGETS = [5, 10, 20, 50, 100]
RANKING_METHODS = [
    "largest_area",
    "edge_density",
    "hybrid"
]

WINDOW_SCALES = [0.15, 0.25, 0.40, 0.60]
STRIDE_RATIO = 0.50
NMS_THRESHOLD = 0.85

# Used only for reporting localization recall.
IOU_THRESHOLDS = [0.30, 0.50]


# =====================================================
# IOU
# =====================================================

def calculate_iou(a, b):

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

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
# MULTI-SCALE SLIDING WINDOWS
# =====================================================

def sliding_window_proposals(image):

    height, width = image.shape[:2]
    proposals = []

    for scale in WINDOW_SCALES:

        ww = max(16, int(width * scale))
        wh = max(16, int(height * scale))

        sx = max(1, int(ww * STRIDE_RATIO))
        sy = max(1, int(wh * STRIDE_RATIO))

        xs = list(range(
            0, max(1, width - ww + 1), sx
        ))

        ys = list(range(
            0, max(1, height - wh + 1), sy
        ))

        last_x = max(0, width - ww)
        last_y = max(0, height - wh)

        if last_x not in xs:
            xs.append(last_x)

        if last_y not in ys:
            ys.append(last_y)

        for y in ys:
            for x in xs:
                proposals.append((
                    x, y,
                    min(width, x + ww),
                    min(height, y + wh)
                ))

    return proposals


# =====================================================
# CONTOUR PROPOSALS
# =====================================================

def contour_proposals(image, edges):

    height, width = image.shape[:2]
    image_area = height * width

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (7, 7)
    )

    closed = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    proposals = []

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
# GEOMETRIC NMS
# =====================================================

def non_maximum_suppression(boxes, threshold):

    boxes = sorted(
        set(boxes),
        key=lambda b: (
            (b[2] - b[0]) *
            (b[3] - b[1])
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
# RANKING SCORES
# =====================================================

def score_proposals(proposals, edges, image_shape):

    height, width = image_shape[:2]
    image_area = height * width

    scored = []

    for box in proposals:

        x1, y1, x2, y2 = box

        area = max(1, (x2 - x1) * (y2 - y1))

        patch = edges[y1:y2, x1:x2]

        edge_density = (
            float(np.count_nonzero(patch)) /
            patch.size
            if patch.size else 0.0
        )

        area_score = area / image_area

        # Heuristic combination of region size and edges.
        # This is not a trained hazard confidence.
        hybrid_score = (
            0.5 * area_score +
            0.5 * edge_density
        )

        scored.append({
            "box": box,
            "largest_area": area_score,
            "edge_density": edge_density,
            "hybrid": hybrid_score
        })

    return scored


# =====================================================
# LOAD ANNOTATIONS
# =====================================================

with ANNOTATION_FILE.open(
    "r", newline="", encoding="utf-8-sig"
) as file:
    annotations = list(csv.DictReader(file))

if len(annotations) != 20:
    raise ValueError(
        f"Expected 20 annotations, found {len(annotations)}"
    )


# =====================================================
# EVALUATE
# =====================================================

results = []

print("\nVISIONASSIST V10.3 PROPOSAL BUDGET + RANKING")
print("=" * 72)

for index, annotation in enumerate(annotations, start=1):

    filename = annotation["image"]
    category = annotation["label"]

    image = cv2.imread(str(IMAGE_DIR / filename))

    if image is None:
        raise FileNotFoundError(IMAGE_DIR / filename)

    gt = tuple(
        int(float(annotation[key]))
        for key in ("x1", "y1", "x2", "y2")
    )

    start = time.perf_counter()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)

    windows = sliding_window_proposals(image)
    contours = contour_proposals(image, edges)

    proposals = non_maximum_suppression(
        windows + contours,
        NMS_THRESHOLD
    )

    scored = score_proposals(
        proposals, edges, image.shape
    )

    generation_time = time.perf_counter() - start

    for method in RANKING_METHODS:

        ranked = sorted(
            scored,
            key=lambda item: item[method],
            reverse=True
        )

        for budget in BUDGETS:

            selected = ranked[:budget]

            best_iou = max(
                (
                    calculate_iou(item["box"], gt)
                    for item in selected
                ),
                default=0.0
            )

            results.append({
                "image": filename,
                "category": category,
                "ranking": method,
                "budget": budget,
                "selected_proposals": len(selected),
                "best_iou": round(best_iou, 4),
                "matched_030": int(best_iou >= 0.30),
                "matched_050": int(best_iou >= 0.50),
                "generation_time": round(
                    generation_time, 4
                )
            })

    print(
        f"[{index:02d}/20] {filename} | "
        f"GT={category:<13} | "
        f"Candidates={len(proposals):3d} | "
        f"Time={generation_time:.3f}s"
    )


# =====================================================
# SAVE DETAILED RESULTS
# =====================================================

with OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8"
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

summary_rows = []

for method in RANKING_METHODS:

    for budget in BUDGETS:

        subset = [
            row for row in results
            if row["ranking"] == method
            and row["budget"] == budget
        ]

        total = len(subset)

        recall_030 = sum(
            row["matched_030"] for row in subset
        ) / total

        recall_050 = sum(
            row["matched_050"] for row in subset
        ) / total

        avg_iou = sum(
            row["best_iou"] for row in subset
        ) / total

        summary_rows.append({
            "ranking": method,
            "budget": budget,
            "recall_030": round(recall_030, 4),
            "recall_050": round(recall_050, 4),
            "average_best_iou": round(avg_iou, 4),
            "average_selected_proposals": round(
                sum(
                    row["selected_proposals"]
                    for row in subset
                ) / total, 2
            )
        })


with SUMMARY_CSV.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)


with SUMMARY_JSON.open(
    "w", encoding="utf-8"
) as file:

    json.dump(
        {
            "total_images": len(annotations),
            "budgets": BUDGETS,
            "ranking_methods": RANKING_METHODS,
            "results": summary_rows
        },
        file,
        indent=4
    )


# =====================================================
# PRINT RESULTS
# =====================================================

print("\n" + "=" * 72)
print("V10.3 SUMMARY")
print("=" * 72)

print(
    f"{'Ranking':<16}"
    f"{'Budget':>8}"
    f"{'Recall@.30':>13}"
    f"{'Recall@.50':>13}"
    f"{'Avg IoU':>12}"
)

print("-" * 72)

for row in summary_rows:

    print(
        f"{row['ranking']:<16}"
        f"{row['budget']:>8}"
        f"{row['recall_030'] * 100:>12.1f}%"
        f"{row['recall_050'] * 100:>12.1f}%"
        f"{row['average_best_iou']:>12.3f}"
    )

print("\nFiles saved:")
print(OUTPUT_CSV)
print(SUMMARY_CSV)
print(SUMMARY_JSON)

print("\nV10.3 EVALUATION COMPLETE")
