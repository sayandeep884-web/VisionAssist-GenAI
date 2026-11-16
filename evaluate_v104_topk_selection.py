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
VISUAL_DIR = OUTPUT_DIR / "v104_visualizations"

RESULTS_CSV = OUTPUT_DIR / "v104_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v104_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "v104_summary.json"

TOP_K_VALUES = [3, 5, 10, 20]

METHODS = [
    "largest_area",
    "visual_saliency",
    "diversity_aware"
]

WINDOW_SCALES = [0.15, 0.25, 0.40, 0.60]
STRIDE_RATIO = 0.50
NMS_THRESHOLD = 0.85

SHORTLIST_SIZE = 20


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

    area_a = (
        max(0, ax2 - ax1) *
        max(0, ay2 - ay1)
    )

    area_b = (
        max(0, bx2 - bx1) *
        max(0, by2 - by1)
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# =====================================================
# SLIDING-WINDOW PROPOSALS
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
            0,
            max(1, width - ww + 1),
            sx
        ))

        ys = list(range(
            0,
            max(1, height - wh + 1),
            sy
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
                    x,
                    y,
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
        cv2.MORPH_RECT,
        (7, 7)
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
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
            x,
            y,
            x + w,
            y + h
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
# GENERATE FULL CANDIDATE POOL
# =====================================================

def generate_candidate_pool(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    windows = sliding_window_proposals(image)
    contours = contour_proposals(image, edges)

    proposals = non_maximum_suppression(
        windows + contours,
        NMS_THRESHOLD
    )

    proposals.sort(
        key=lambda b: (
            (b[2] - b[0]) *
            (b[3] - b[1])
        ),
        reverse=True
    )

    return proposals


# =====================================================
# GENERATE TOP-20 SHORTLIST
# =====================================================

def generate_shortlist(image):

    proposals = generate_candidate_pool(image)

    return proposals[:SHORTLIST_SIZE]


# =====================================================
# VISUAL SALIENCY
# =====================================================

def calculate_saliency_map(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Simple contrast heuristic.
    # Not a trained semantic saliency model.

    fine = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    coarse = cv2.GaussianBlur(
        gray,
        (31, 31),
        0
    )

    saliency = cv2.absdiff(
        fine,
        coarse
    )

    return (
        saliency.astype(np.float32) / 255.0
    )


def score_box_saliency(box, saliency_map):

    x1, y1, x2, y2 = box

    patch = saliency_map[
        y1:y2,
        x1:x2
    ]

    if patch.size == 0:
        return 0.0

    return float(np.mean(patch))


# =====================================================
# SELECTION METHODS
# =====================================================

def select_largest_area(shortlist, k):

    return shortlist[:k]


def select_visual_saliency(
    shortlist,
    saliency_map,
    k
):

    ranked = sorted(
        shortlist,
        key=lambda box: score_box_saliency(
            box,
            saliency_map
        ),
        reverse=True
    )

    return ranked[:k]


def select_diversity_aware(
    shortlist,
    saliency_map,
    image_shape,
    k
):

    height, width = image_shape[:2]
    image_area = height * width

    remaining = list(shortlist)
    selected = []

    while remaining and len(selected) < k:

        best_box = None
        best_score = -float("inf")

        for box in remaining:

            x1, y1, x2, y2 = box

            area = (
                (x2 - x1) *
                (y2 - y1)
            ) / image_area

            saliency = score_box_saliency(
                box,
                saliency_map
            )

            max_overlap = max(
                (
                    calculate_iou(box, chosen)
                    for chosen in selected
                ),
                default=0.0
            )

            score = (
                0.45 * area +
                0.35 * saliency +
                0.20 * (1.0 - max_overlap)
            )

            if score > best_score:

                best_score = score
                best_box = box

        selected.append(best_box)
        remaining.remove(best_box)

    return selected


def select_proposals(
    method,
    shortlist,
    saliency_map,
    image_shape,
    k
):

    if method == "largest_area":

        return select_largest_area(
            shortlist,
            k
        )

    if method == "visual_saliency":

        return select_visual_saliency(
            shortlist,
            saliency_map,
            k
        )

    if method == "diversity_aware":

        return select_diversity_aware(
            shortlist,
            saliency_map,
            image_shape,
            k
        )

    raise ValueError(
        f"Unknown method: {method}"
    )


# =====================================================
# MAIN EVALUATION
# =====================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    VISUAL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------------------------------
    # LOAD ANNOTATIONS
    # -------------------------------------------------

    with ANNOTATION_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        annotations = list(
            csv.DictReader(file)
        )

    if len(annotations) != 20:

        raise ValueError(
            f"Expected 20 annotations, "
            f"found {len(annotations)}"
        )

    # -------------------------------------------------
    # EVALUATION
    # -------------------------------------------------

    results = []

    print(
        "\nVISIONASSIST V10.4 "
        "TOP-K REGION SELECTION"
    )

    print("=" * 76)

    for index, annotation in enumerate(
        annotations,
        start=1
    ):

        filename = annotation["image"]
        category = annotation["label"]

        image = cv2.imread(
            str(IMAGE_DIR / filename)
        )

        if image is None:

            raise FileNotFoundError(
                IMAGE_DIR / filename
            )

        gt = tuple(
            int(float(annotation[key]))
            for key in (
                "x1", "y1", "x2", "y2"
            )
        )

        start = time.perf_counter()

        shortlist = generate_shortlist(image)

        saliency_map = calculate_saliency_map(
            image
        )

        preparation_time = (
            time.perf_counter() - start
        )

        for method in METHODS:

            for k in TOP_K_VALUES:

                selection_start = (
                    time.perf_counter()
                )

                selected = select_proposals(
                    method,
                    shortlist,
                    saliency_map,
                    image.shape,
                    k
                )

                selection_time = (
                    time.perf_counter()
                    - selection_start
                )

                best_iou = max(
                    (
                        calculate_iou(box, gt)
                        for box in selected
                    ),
                    default=0.0
                )

                results.append({

                    "image": filename,

                    "category": category,

                    "method": method,

                    "top_k": k,

                    "selected_proposals": len(
                        selected
                    ),

                    "best_iou": round(
                        best_iou, 4
                    ),

                    "matched_030": int(
                        best_iou >= 0.30
                    ),

                    "matched_050": int(
                        best_iou >= 0.50
                    ),

                    "preparation_time": round(
                        preparation_time, 4
                    ),

                    "selection_time": round(
                        selection_time, 4
                    )
                })

                # -------------------------------------
                # VISUALIZATIONS
                # -------------------------------------

                if k in (3, 5):

                    visualization = image.copy()

                    for rank, box in enumerate(
                        selected,
                        start=1
                    ):

                        x1, y1, x2, y2 = box

                        cv2.rectangle(
                            visualization,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            visualization,
                            str(rank),
                            (
                                x1 + 3,
                                max(15, y1 + 17)
                            ),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 0),
                            2
                        )

                    x1, y1, x2, y2 = gt

                    cv2.rectangle(
                        visualization,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        3
                    )

                    method_dir = (
                        VISUAL_DIR /
                        method /
                        f"top_{k}"
                    )

                    method_dir.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    cv2.imwrite(
                        str(method_dir / filename),
                        visualization
                    )

        print(
            f"[{index:02d}/20] "
            f"{filename} | "
            f"GT={category:<13} | "
            f"Shortlist={len(shortlist):2d} | "
            f"Preparation={preparation_time:.3f}s"
        )

    # -------------------------------------------------
    # SAVE DETAILED RESULTS
    # -------------------------------------------------

    with RESULTS_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                results[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(results)

    # -------------------------------------------------
    # SUMMARY
    # -------------------------------------------------

    summary_rows = []

    for method in METHODS:

        for k in TOP_K_VALUES:

            subset = [
                row
                for row in results
                if (
                    row["method"] == method
                    and row["top_k"] == k
                )
            ]

            total = len(subset)

            matched_030 = sum(
                row["matched_030"]
                for row in subset
            )

            matched_050 = sum(
                row["matched_050"]
                for row in subset
            )

            summary_rows.append({

                "method": method,

                "top_k": k,

                "matched_030": matched_030,

                "matched_050": matched_050,

                "recall_030": round(
                    matched_030 / total,
                    4
                ),

                "recall_050": round(
                    matched_050 / total,
                    4
                ),

                "average_best_iou": round(
                    sum(
                        row["best_iou"]
                        for row in subset
                    ) / total,
                    4
                ),

                "average_selection_time": round(
                    sum(
                        row["selection_time"]
                        for row in subset
                    ) / total,
                    4
                )
            })

    # -------------------------------------------------
    # SAVE SUMMARY CSV
    # -------------------------------------------------

    with SUMMARY_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                summary_rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    # -------------------------------------------------
    # SAVE SUMMARY JSON
    # -------------------------------------------------

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "total_images": len(annotations),
                "shortlist_size": SHORTLIST_SIZE,
                "top_k_values": TOP_K_VALUES,
                "methods": METHODS,
                "results": summary_rows
            },
            file,
            indent=4
        )

    # -------------------------------------------------
    # PRINT SUMMARY
    # -------------------------------------------------

    print("\n" + "=" * 76)
    print("V10.4 SUMMARY")
    print("=" * 76)

    print(
        f"{'Method':<19}"
        f"{'Top-K':>7}"
        f"{'Recall@.30':>13}"
        f"{'Recall@.50':>13}"
        f"{'Avg IoU':>12}"
    )

    print("-" * 76)

    for row in summary_rows:

        print(
            f"{row['method']:<19}"
            f"{row['top_k']:>7}"
            f"{row['recall_030'] * 100:>12.1f}%"
            f"{row['recall_050'] * 100:>12.1f}%"
            f"{row['average_best_iou']:>12.3f}"
        )

    print("\nFiles saved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(SUMMARY_JSON)

    print(
        "Visualizations:",
        VISUAL_DIR
    )

    print(
        "\nV10.4 EVALUATION COMPLETE"
    )


# =====================================================
# SAFE ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()