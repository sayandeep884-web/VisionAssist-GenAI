import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2

from evaluate_v104_topk_selection import (
    IMAGE_DIR,
    ANNOTATION_FILE,
    calculate_iou,
    generate_candidate_pool,
    calculate_saliency_map,
    select_diversity_aware,
)


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v10_region_proposals")
VISUAL_DIR = OUTPUT_DIR / "v106_visualizations"

RESULTS_CSV = OUTPUT_DIR / "v106_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v106_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "v106_summary.json"

TOP_K = 5

METHODS = [
    "top20_diversity",
    "fullpool_diversity"
]

IOU_THRESHOLDS = [0.30, 0.50]


# =====================================================
# EVALUATION HELPERS
# =====================================================

def best_match(proposals, ground_truth):

    if not proposals:
        return 0.0, None

    best_box = max(
        proposals,
        key=lambda box: calculate_iou(
            box, ground_truth
        )
    )

    best_iou = calculate_iou(
        best_box, ground_truth
    )

    return best_iou, best_box


def save_visualization(
    image,
    ground_truth,
    selected,
    method,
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

    x1, y1, x2, y2 = ground_truth

    cv2.rectangle(
        visualization,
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
        visualization
    )


# =====================================================
# MAIN EXPERIMENT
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
        "\nVISIONASSIST V10.6 "
        "FULL-POOL TOP-5 SELECTION"
    )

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

        ground_truth = tuple(
            int(float(annotation[key]))
            for key in (
                "x1", "y1", "x2", "y2"
            )
        )

        # ---------------------------------------------
        # GENERATE CANDIDATES
        # ---------------------------------------------

        preparation_start = time.perf_counter()

        full_pool = generate_candidate_pool(image)

        shortlist = full_pool[:20]

        saliency_map = calculate_saliency_map(
            image
        )

        preparation_time = (
            time.perf_counter()
            - preparation_start
        )

        # ---------------------------------------------
        # COMPARE SELECTION METHODS
        # ---------------------------------------------

        for method in METHODS:

            if method == "top20_diversity":
                candidates = shortlist
            else:
                candidates = full_pool

            selection_start = time.perf_counter()

            selected = select_diversity_aware(
                candidates,
                saliency_map,
                image.shape,
                TOP_K
            )

            selection_time = (
                time.perf_counter()
                - selection_start
            )

            best_iou, best_box = best_match(
                selected,
                ground_truth
            )

            results.append({

                "image": filename,
                "category": category,
                "method": method,

                "candidate_count": len(candidates),
                "selected_count": len(selected),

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

            save_visualization(
                image,
                ground_truth,
                selected,
                method,
                filename
            )

        baseline = results[-2]
        fullpool = results[-1]

        print(
            f"[{index:02d}/20] {filename} | "
            f"Pool={len(full_pool):3d} | "
            f"Baseline={baseline['best_iou']:.3f} | "
            f"FullPool={fullpool['best_iou']:.3f}"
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
    # SUMMARY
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
    # CATEGORY-WISE RESULTS
    # =================================================

    category_results = {}

    categories = sorted(
        set(
            row["category"]
            for row in results
        )
    )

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
    # PRINT RESULTS
    # =================================================

    print("\n" + "=" * 78)
    print("V10.6 SUMMARY")
    print("=" * 78)

    print(
        f"{'Method':<22}"
        f"{'Recall@.30':>14}"
        f"{'Recall@.50':>14}"
        f"{'Avg IoU':>12}"
        f"{'Selection(s)':>15}"
    )

    print("-" * 78)

    for row in summary_rows:

        print(
            f"{row['method']:<22}"
            f"{row['recall_030'] * 100:>13.1f}%"
            f"{row['recall_050'] * 100:>13.1f}%"
            f"{row['average_best_iou']:>12.3f}"
            f"{row['average_selection_time']:>15.4f}"
        )

    print("\nCATEGORY-WISE RECALL @ IoU 0.30")

    for category, methods in category_results.items():

        baseline = methods["top20_diversity"]
        fullpool = methods["fullpool_diversity"]

        print(
            f"{category:<16} "
            f"Baseline={baseline['matched_030']}/"
            f"{baseline['images']} | "
            f"FullPool={fullpool['matched_030']}/"
            f"{fullpool['images']}"
        )

    print("\nFiles saved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(SUMMARY_JSON)
    print("Visualizations:", VISUAL_DIR)

    print("\nV10.6 EVALUATION COMPLETE")


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
