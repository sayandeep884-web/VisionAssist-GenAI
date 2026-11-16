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
)

# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v10_region_proposals")
VISUAL_DIR = OUTPUT_DIR / "v107_visualizations"

RESULTS_CSV = OUTPUT_DIR / "v107_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v107_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "v107_summary.json"

TOP_K = 5

WEIGHT_CONFIGS = {
    "baseline": (0.45, 0.35, 0.20),
    "reduced_area": (0.20, 0.40, 0.40),
    "saliency_focused": (0.10, 0.60, 0.30),
    "diversity_focused": (0.10, 0.20, 0.70),
    "balanced": (0.33, 0.34, 0.33),
    "no_area": (0.00, 0.50, 0.50),
}

# Keep the candidate pool identical across configurations.
# No ground-truth information is used during selection.


# =====================================================
# WEIGHTED DIVERSITY SELECTION
# =====================================================

def select_weighted(
    candidates,
    saliency_map,
    image_shape,
    k,
    weights
):

    height, width = image_shape[:2]
    image_area = height * width

    area_weight, saliency_weight, diversity_weight = weights

    remaining = list(candidates)
    selected = []

    # Precompute fixed features for efficiency.
    features = {}

    for box in remaining:

        x1, y1, x2, y2 = box

        area = (
            max(0, x2 - x1) *
            max(0, y2 - y1)
        ) / image_area

        saliency = score_box_saliency(
            box,
            saliency_map
        )

        features[box] = (area, saliency)

    while remaining and len(selected) < k:

        best_box = None
        best_score = -float("inf")

        for box in remaining:

            area, saliency = features[box]

            max_overlap = max(
                (
                    calculate_iou(box, chosen)
                    for chosen in selected
                ),
                default=0.0
            )

            diversity = 1.0 - max_overlap

            score = (
                area_weight * area +
                saliency_weight * saliency +
                diversity_weight * diversity
            )

            if score > best_score:
                best_score = score
                best_box = box

        selected.append(best_box)
        remaining.remove(best_box)

    return selected


# =====================================================
# EVALUATION HELPERS
# =====================================================

def best_iou_of_boxes(boxes, ground_truth):

    return max(
        (
            calculate_iou(box, ground_truth)
            for box in boxes
        ),
        default=0.0
    )


def save_visualization(
    image,
    gt,
    selected,
    configuration,
    filename
):

    visualization = image.copy()

    for rank, box in enumerate(selected, start=1):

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
            (x1 + 3, max(18, y1 + 18)),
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

    directory = VISUAL_DIR / configuration
    directory.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(directory / filename),
        visualization
    )


# =====================================================
# MAIN EXPERIMENT
# =====================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)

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

    results = []

    print("\nVISIONASSIST V10.7 WEIGHT ABLATION")
    print("=" * 78)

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
            for key in ("x1", "y1", "x2", "y2")
        )

        start = time.perf_counter()

        candidates = generate_candidate_pool(image)

        saliency_map = calculate_saliency_map(image)

        preparation_time = time.perf_counter() - start

        image_results = []

        for config_name, weights in WEIGHT_CONFIGS.items():

            selection_start = time.perf_counter()

            selected = select_weighted(
                candidates,
                saliency_map,
                image.shape,
                TOP_K,
                weights
            )

            selection_time = (
                time.perf_counter() - selection_start
            )

            best_iou = best_iou_of_boxes(
                selected,
                gt
            )

            row = {
                "image": filename,
                "category": category,
                "configuration": config_name,
                "area_weight": weights[0],
                "saliency_weight": weights[1],
                "diversity_weight": weights[2],
                "candidate_count": len(candidates),
                "selected_count": len(selected),
                "best_iou": round(best_iou, 4),
                "matched_030": int(best_iou >= 0.30),
                "matched_050": int(best_iou >= 0.50),
                "preparation_time": round(
                    preparation_time, 4
                ),
                "selection_time": round(
                    selection_time, 4
                ),
                "selected_boxes": json.dumps(selected)
            }

            results.append(row)
            image_results.append(row)

            save_visualization(
                image,
                gt,
                selected,
                config_name,
                filename
            )

        baseline = next(
            row for row in image_results
            if row["configuration"] == "baseline"
        )

        best_config = max(
            image_results,
            key=lambda row: row["best_iou"]
        )

        print(
            f"[{index:02d}/20] {filename} | "
            f"Pool={len(candidates):3d} | "
            f"Baseline={baseline['best_iou']:.3f} | "
            f"Best={best_config['best_iou']:.3f} "
            f"({best_config['configuration']})"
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
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    # =================================================
    # OVERALL SUMMARY
    # =================================================

    summary_rows = []

    for config_name in WEIGHT_CONFIGS:

        subset = [
            row for row in results
            if row["configuration"] == config_name
        ]

        total = len(subset)

        matched_030 = sum(
            row["matched_030"] for row in subset
        )

        matched_050 = sum(
            row["matched_050"] for row in subset
        )

        summary_rows.append({
            "configuration": config_name,
            "images": total,
            "matched_030": matched_030,
            "matched_050": matched_050,
            "recall_030": round(
                matched_030 / total, 4
            ),
            "recall_050": round(
                matched_050 / total, 4
            ),
            "average_best_iou": round(
                sum(row["best_iou"] for row in subset)
                / total, 4
            ),
            "average_selection_time": round(
                sum(row["selection_time"] for row in subset)
                / total, 4
            )
        })

    with SUMMARY_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    # =================================================
    # CATEGORY-WISE SUMMARY
    # =================================================

    categories = sorted(
        set(row["category"] for row in results)
    )

    category_results = {}

    for category in categories:

        category_results[category] = {}

        for config_name in WEIGHT_CONFIGS:

            subset = [
                row for row in results
                if (
                    row["category"] == category
                    and row["configuration"] == config_name
                )
            ]

            category_results[category][config_name] = {
                "images": len(subset),
                "matched_030": sum(
                    row["matched_030"] for row in subset
                ),
                "matched_050": sum(
                    row["matched_050"] for row in subset
                ),
                "average_best_iou": round(
                    sum(row["best_iou"] for row in subset)
                    / len(subset),
                    4
                )
            }

    summary = {
        "total_images": len(annotations),
        "top_k": TOP_K,
        "weight_configurations": WEIGHT_CONFIGS,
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

    print("\n" + "=" * 78)
    print("V10.7 SUMMARY")
    print("=" * 78)

    print(
        f"{'Configuration':<22}"
        f"{'Recall@.30':>14}"
        f"{'Recall@.50':>14}"
        f"{'Avg IoU':>12}"
        f"{'Selection(s)':>15}"
    )

    print("-" * 78)

    for row in summary_rows:

        print(
            f"{row['configuration']:<22}"
            f"{row['recall_030'] * 100:>13.1f}%"
            f"{row['recall_050'] * 100:>13.1f}%"
            f"{row['average_best_iou']:>12.3f}"
            f"{row['average_selection_time']:>15.4f}"
        )

    print("\nCATEGORY-WISE RECALL @ IoU 0.30")

    for category in categories:

        print(f"\n{category}")

        for config_name in WEIGHT_CONFIGS:

            item = category_results[category][config_name]

            print(
                f"  {config_name:<20}"
                f"{item['matched_030']}/{item['images']}"
            )

    print("\nFiles saved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(SUMMARY_JSON)
    print("Visualizations:", VISUAL_DIR)

    print("\nV10.7 EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
