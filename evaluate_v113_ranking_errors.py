import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v11_learned_ranking")

V111_RESULTS = OUTPUT_DIR / "v111_results.csv"
V112_RESULTS = OUTPUT_DIR / "v112_results.csv"

IMAGE_DIR = Path("datasets/v9_development/images")

ANNOTATION_FILE = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_CSV = OUTPUT_DIR / "v113_ranking_errors.csv"
SUMMARY_JSON = OUTPUT_DIR / "v113_summary.json"

VISUAL_DIR = OUTPUT_DIR / "v113_visualizations"

METHODS = [
    "diversity_baseline",
    "all_features",
    "no_area_features",
]

IOU_THRESHOLDS = [0.30, 0.50]


# =====================================================
# HELPERS
# =====================================================

def classify_iou(iou):

    if iou >= 0.50:
        return "strong_match"

    if iou >= 0.30:
        return "coarse_match"

    return "missed"


def load_results():

    if not V111_RESULTS.exists():
        raise FileNotFoundError(V111_RESULTS)

    if not V112_RESULTS.exists():
        raise FileNotFoundError(V112_RESULTS)

    v111 = pd.read_csv(V111_RESULTS)
    v112 = pd.read_csv(V112_RESULTS)

    baseline = v111[
        v111["method"] == "diversity_baseline"
    ].copy()

    baseline["method"] = "diversity_baseline"

    selected_rf = v112[
        v112["configuration"].isin([
            "all_features",
            "no_area_features"
        ])
    ].copy()

    selected_rf["method"] = selected_rf["configuration"]

    combined = pd.concat(
        [
            baseline[
                ["image", "category", "method", "best_iou"]
            ],
            selected_rf[
                ["image", "category", "method", "best_iou"]
            ]
        ],
        ignore_index=True
    )

    duplicates = combined.duplicated(
        ["image", "method"]
    )

    if duplicates.any():
        raise ValueError(
            "Duplicate image/method results found."
        )

    return combined


def draw_image_panel(
    image,
    gt,
    title,
    iou
):

    panel = image.copy()

    x1, y1, x2, y2 = gt

    cv2.rectangle(
        panel,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        3
    )

    cv2.rectangle(
        panel,
        (0, 0),
        (panel.shape[1], 38),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        panel,
        f"{title}: IoU={iou:.3f}",
        (8, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    return panel


# =====================================================
# MAIN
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

    combined = load_results()

    pivot = combined.pivot(
        index=["image", "category"],
        columns="method",
        values="best_iou"
    ).reset_index()

    missing_methods = [
        method
        for method in METHODS
        if method not in pivot.columns
    ]

    if missing_methods:
        raise ValueError(
            f"Missing methods: {missing_methods}"
        )

    if len(pivot) != 20:
        raise ValueError(
            f"Expected 20 images, found {len(pivot)}"
        )

    annotations = pd.read_csv(
        ANNOTATION_FILE
    )

    annotation_lookup = (
        annotations
        .set_index("image")
        .to_dict(orient="index")
    )

    rows = []

    print("\nVISIONASSIST V11.3 RANKING ERROR ANALYSIS")
    print("=" * 90)

    for _, item in pivot.iterrows():

        filename = item["image"]
        category = item["category"]

        baseline = float(
            item["diversity_baseline"]
        )

        all_features = float(
            item["all_features"]
        )

        no_area = float(
            item["no_area_features"]
        )

        baseline_status = classify_iou(
            baseline
        )

        no_area_status = classify_iou(
            no_area
        )

        if no_area > baseline:
            comparison = "improved"
        elif no_area < baseline:
            comparison = "worse"
        else:
            comparison = "unchanged"

        recovered_030 = int(
            baseline < 0.30
            and no_area >= 0.30
        )

        lost_030 = int(
            baseline >= 0.30
            and no_area < 0.30
        )

        recovered_050 = int(
            baseline < 0.50
            and no_area >= 0.50
        )

        lost_050 = int(
            baseline >= 0.50
            and no_area < 0.50
        )

        row = {
            "image": filename,
            "category": category,
            "baseline_iou": baseline,
            "all_features_iou": all_features,
            "no_area_iou": no_area,
            "iou_difference": round(
                no_area - baseline,
                4
            ),
            "baseline_status": baseline_status,
            "no_area_status": no_area_status,
            "comparison": comparison,
            "recovered_030": recovered_030,
            "lost_030": lost_030,
            "recovered_050": recovered_050,
            "lost_050": lost_050,
        }

        rows.append(row)

        print(
            f"{filename} | "
            f"Baseline={baseline:.3f} | "
            f"All={all_features:.3f} | "
            f"NoArea={no_area:.3f} | "
            f"{comparison}"
        )

    # =================================================
    # SAVE RESULTS
    # =================================================

    results_df = pd.DataFrame(rows)

    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # =================================================
    # SUMMARY
    # =================================================

    summary = {
        "total_images": len(rows),

        "improved_images": int(
            (results_df["comparison"] == "improved").sum()
        ),

        "worse_images": int(
            (results_df["comparison"] == "worse").sum()
        ),

        "unchanged_images": int(
            (results_df["comparison"] == "unchanged").sum()
        ),

        "recovered_030": int(
            results_df["recovered_030"].sum()
        ),

        "lost_030": int(
            results_df["lost_030"].sum()
        ),

        "recovered_050": int(
            results_df["recovered_050"].sum()
        ),

        "lost_050": int(
            results_df["lost_050"].sum()
        ),

        "average_iou_difference": float(
            results_df["iou_difference"].mean()
        ),

        "category_results": {},
    }

    for category, subset in results_df.groupby(
        "category"
    ):

        summary["category_results"][category] = {
            "images": len(subset),
            "baseline_average_iou": float(
                subset["baseline_iou"].mean()
            ),
            "no_area_average_iou": float(
                subset["no_area_iou"].mean()
            ),
            "recovered_030": int(
                subset["recovered_030"].sum()
            ),
            "lost_030": int(
                subset["lost_030"].sum()
            ),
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

    print("\n" + "=" * 90)
    print("V11.3 SUMMARY")
    print("=" * 90)

    print(
        "Improved images:",
        summary["improved_images"]
    )

    print(
        "Worse images:",
        summary["worse_images"]
    )

    print(
        "Unchanged images:",
        summary["unchanged_images"]
    )

    print(
        "\nRecovered @ IoU 0.30:",
        summary["recovered_030"]
    )

    print(
        "Lost @ IoU 0.30:",
        summary["lost_030"]
    )

    print(
        "\nRecovered @ IoU 0.50:",
        summary["recovered_050"]
    )

    print(
        "Lost @ IoU 0.50:",
        summary["lost_050"]
    )

    print(
        "\nAverage IoU difference:",
        f"{summary['average_iou_difference']:.4f}"
    )

    print("\nCATEGORY-WISE SUMMARY")

    for category, item in summary[
        "category_results"
    ].items():

        print(
            f"{category:<20} | "
            f"Baseline={item['baseline_average_iou']:.3f} | "
            f"NoArea={item['no_area_average_iou']:.3f} | "
            f"Recovered={item['recovered_030']} | "
            f"Lost={item['lost_030']}"
        )

    print("\nSaved:")
    print(OUTPUT_CSV)
    print(SUMMARY_JSON)

    print("\nV11.3 ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
