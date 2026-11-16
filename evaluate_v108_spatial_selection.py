
import csv
import json
import time
from pathlib import Path

import cv2

from evaluate_v104_topk_selection import (
    IMAGE_DIR,
    ANNOTATION_FILE,
    calculate_iou,
    generate_candidate_pool,
    calculate_saliency_map,
    score_box_saliency,
    select_diversity_aware,
)


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v10_region_proposals")
VISUAL_DIR = OUTPUT_DIR / "v108_visualizations"

RESULTS_CSV = OUTPUT_DIR / "v108_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v108_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "v108_summary.json"

TOP_K = 5

METHODS = [
    "baseline",
    "spatial_balanced",
    "spatial_ground_priority",
]

# Allocate up to five regions across three image columns.
# Remaining slots are filled by global diversity selection.
ZONE_QUOTAS = {
    "left": 1,
    "center": 2,
    "right": 1,
}

AREA_WEIGHT = 0.45
SALIENCY_WEIGHT = 0.35
DIVERSITY_WEIGHT = 0.20

GROUND_BONUS_WEIGHT = 0.15


# =====================================================
# REGION HELPERS
# =====================================================

def box_center(box):

    x1, y1, x2, y2 = box

    return (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0
    )


def get_zone(box, image_shape):

    height, width = image_shape[:2]

    cx, cy = box_center(box)

    if cx < width / 3:
        return "left"

    if cx < 2 * width / 3:
        return "center"

    return "right"


def get_ground_score(box, image_shape):

    height, width = image_shape[:2]

    cx, cy = box_center(box)

    # Normalized vertical position.
    # This is a geometric heuristic, not ground detection.
    return max(
        0.0,
        min(1.0, cy / height)
    )


def calculate_score(
    box,
    selected,
    saliency_map,
    image_shape,
    ground_priority=False
):

    height, width = image_shape[:2]

    x1, y1, x2, y2 = box

    area = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    ) / (height * width)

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

    diversity = 1.0 - max_overlap

    score = (
        AREA_WEIGHT * area
        + SALIENCY_WEIGHT * saliency
        + DIVERSITY_WEIGHT * diversity
    )

    if ground_priority:

        score += (
            GROUND_BONUS_WEIGHT *
            get_ground_score(box, image_shape)
        )

    return score


# =====================================================
# SPATIAL SELECTION
# =====================================================

def select_spatial(
    candidates,
    saliency_map,
    image_shape,
    k,
    ground_priority=False
):

    remaining = list(candidates)
    selected = []

    # Phase 1: satisfy spatial quotas.
    for zone, quota in ZONE_QUOTAS.items():

        for _ in range(quota):

            zone_candidates = [
                box
                for box in remaining
                if get_zone(
                    box,
                    image_shape
                ) == zone
            ]

            if not zone_candidates:
                break

            best_box = max(
                zone_candidates,
                key=lambda box: calculate_score(
                    box,
                    selected,
                    saliency_map,
                    image_shape,
                    ground_priority
                )
            )

            selected.append(best_box)
            remaining.remove(best_box)

            if len(selected) >= k:
                return selected

    # Phase 2: fill remaining slots globally.
    while remaining and len(selected) < k:

        best_box = max(
            remaining,
            key=lambda box: calculate_score(
                box,
                selected,
                saliency_map,
                image_shape,
                ground_priority
            )
        )

        selected.append(best_box)
        remaining.remove(best_box)

    return selected


# =====================================================
# VISUALIZATION
# =====================================================

def save_visualization(
    image,
    gt,
    selected,
    method,
    filename
):

    visual = image.copy()

    height, width = visual.shape[:2]

    # Spatial boundaries
    for x in (
        width // 3,
        2 * width // 3
    ):

        cv2.line(
            visual,
            (x, 0),
            (x, height),
            (255, 255, 0),
            1
        )

    # Selected proposals
    for rank, box in enumerate(
        selected,
        start=1
    ):

        x1, y1, x2, y2 = box

        cv2.rectangle(
            visual,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            visual,
            str(rank),
            (x1 + 3, max(18, y1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    # Ground-truth region
    x1, y1, x2, y2 = gt

    cv2.rectangle(
        visual,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        3
    )

    method_dir = VISUAL_DIR / method

    method_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(method_dir / filename),
        visual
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

    results = []

    print(
        "\nVISIONASSIST V10.8 "
        "SPATIAL REGION SELECTION"
    )

    print("=" * 82)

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

        # ---------------------------------------------
        # GENERATE PROPOSALS
        # ---------------------------------------------

        preparation_start = (
            time.perf_counter()
        )

        candidates = generate_candidate_pool(
            image
        )

        saliency_map = calculate_saliency_map(
            image
        )

        preparation_time = (
            time.perf_counter()
            - preparation_start
        )

        image_rows = []

        # ---------------------------------------------
        # TEST EACH METHOD
        # ---------------------------------------------

        for method in METHODS:

            selection_start = (
                time.perf_counter()
            )

            if method == "baseline":

                selected = select_diversity_aware(
                    candidates,
                    saliency_map,
                    image.shape,
                    TOP_K
                )

            elif method == "spatial_balanced":

                selected = select_spatial(
                    candidates,
                    saliency_map,
                    image.shape,
                    TOP_K,
                    ground_priority=False
                )

            else:

                selected = select_spatial(
                    candidates,
                    saliency_map,
                    image.shape,
                    TOP_K,
                    ground_priority=True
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

            row = {

                "image": filename,
                "category": category,
                "method": method,

                "candidate_count": len(
                    candidates
                ),

                "selected_count": len(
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
                ),

                "selected_boxes": json.dumps(
                    selected
                )
            }

            results.append(row)
            image_rows.append(row)

            save_visualization(
                image,
                gt,
                selected,
                method,
                filename
            )

        print(
            f"[{index:02d}/20] "
            f"{filename} | "
            f"Baseline={image_rows[0]['best_iou']:.3f} | "
            f"Spatial={image_rows[1]['best_iou']:.3f} | "
            f"Ground={image_rows[2]['best_iou']:.3f}"
        )

    # =================================================
    # SAVE DETAILED RESULTS
    # =================================================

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

    # =================================================
    # OVERALL SUMMARY
    # =================================================

    summary_rows = []

    for method in METHODS:

        subset = [
            row
            for row in results
            if row["method"] == method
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

            "images": total,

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

    # =================================================
    # CATEGORY-WISE SUMMARY
    # =================================================

    categories = sorted(
        set(
            row["category"]
            for row in results
        )
    )

    category_results = {}

    for category in categories:

        category_results[category] = {}

        for method in METHODS:

            subset = [
                row
                for row in results
                if (
                    row["category"] == category
                    and row["method"] == method
                )
            ]

            category_results[category][method] = {

                "images": len(subset),

                "matched_030": sum(
                    row["matched_030"]
                    for row in subset
                ),

                "matched_050": sum(
                    row["matched_050"]
                    for row in subset
                ),

                "average_best_iou": round(
                    sum(
                        row["best_iou"]
                        for row in subset
                    ) / len(subset),
                    4
                )
            }

    summary = {

        "total_images": len(annotations),

        "top_k": TOP_K,

        "methods": METHODS,

        "zone_quotas": ZONE_QUOTAS,

        "ground_bonus_weight": GROUND_BONUS_WEIGHT,

        "overall_results": summary_rows,

        "category_results": category_results
    }

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # =================================================
    # PRINT SUMMARY
    # =================================================

    print("\n" + "=" * 82)
    print("V10.8 SUMMARY")
    print("=" * 82)

    print(
        f"{'Method':<26}"
        f"{'Recall@.30':>14}"
        f"{'Recall@.50':>14}"
        f"{'Avg IoU':>12}"
        f"{'Selection(s)':>15}"
    )

    print("-" * 82)

    for row in summary_rows:

        print(
            f"{row['method']:<26}"
            f"{row['recall_030'] * 100:>13.1f}%"
            f"{row['recall_050'] * 100:>13.1f}%"
            f"{row['average_best_iou']:>12.3f}"
            f"{row['average_selection_time']:>15.4f}"
        )

    print("\nCATEGORY-WISE RECALL @ IoU 0.30")

    for category in categories:

        print(f"\n{category}")

        for method in METHODS:

            item = category_results[category][method]

            print(
                f"  {method:<26}"
                f"{item['matched_030']}/"
                f"{item['images']}"
            )

    print("\nFiles saved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(SUMMARY_JSON)
    print("Visualizations:", VISUAL_DIR)

    print("\nV10.8 EVALUATION COMPLETE")


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
