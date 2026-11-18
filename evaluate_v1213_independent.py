
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from evaluate_v124_allocation_ablation import (
    prepare_image,
    train_rf9,
    get_rf9_ranking,
)

from evaluate_v1211_diversity_reranking import (
    select_with_nms,
)

from evaluate_v1212_hybrid_allocation import (
    select_hybrid,
)

from evaluate_v104_topk_selection import (
    calculate_iou,
)


# ============================================================
# V12.13 — INDEPENDENT EVALUATION
# ============================================================

TOP_K = 5
NMS_THRESHOLD = 0.70

DEV_FEATURES = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

TEST_ROOT = Path("datasets/v122_balanced_frozen")

OUTPUT = Path("runs/v1213_independent")

METHODS = [
    "baseline_5",
    "rf_nms_5",
    "hybrid_1_4",
]


def evaluate_selection(candidates, selected_ids, gt_box):

    if len(selected_ids) != TOP_K:
        raise RuntimeError(
            f"Expected {TOP_K} selected proposals."
        )

    if len(set(selected_ids)) != TOP_K:
        raise RuntimeError(
            "Duplicate selected proposal IDs."
        )

    ious = [
        float(calculate_iou(candidates[int(pid)], gt_box))
        for pid in selected_ids
    ]

    best_iou = max(ious)

    return {
        "best_iou": best_iou,
        "recall_030": int(best_iou >= 0.30),
        "recall_050": int(best_iou >= 0.50),
    }


def evaluate_image(
    image_path,
    row,
    model,
    positive_index,
):

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Cannot read image: {image_path}"
        )

    candidates, proposal_df, baseline_ranking = (
        prepare_image(image)
    )

    if len(candidates) < TOP_K:
        raise RuntimeError(
            f"Insufficient proposals: {image_path.name}"
        )

    rf_ranking = get_rf9_ranking(
        proposal_df,
        model,
        positive_index,
    )

    rf_nms_ranking = select_with_nms(
        candidates,
        rf_ranking,
        threshold=NMS_THRESHOLD,
        k=len(candidates),
    )

    baseline_selected = [
        int(pid)
        for pid in baseline_ranking[:TOP_K]
    ]

    rf_selected = [
        int(pid)
        for pid in rf_nms_ranking[:TOP_K]
    ]

    hybrid_selected = select_hybrid(
        baseline_ranking,
        rf_nms_ranking,
        baseline_count=1,
        rf_count=4,
        k=TOP_K,
    )

    selections = {
        "baseline_5": baseline_selected,
        "rf_nms_5": rf_selected,
        "hybrid_1_4": hybrid_selected,
    }

    gt_box = [
        float(row["x1"]),
        float(row["y1"]),
        float(row["x2"]),
        float(row["y2"]),
    ]

    results = []

    for method, selected_ids in selections.items():

        metrics = evaluate_selection(
            candidates,
            selected_ids,
            gt_box,
        )

        results.append({
            "image": row["image"],
            "category": row["label"],
            "method": method,
            "candidate_count": len(candidates),
            "selected_ids": ",".join(
                map(str, selected_ids)
            ),
            **metrics,
        })

    return results


def summarize(df, group_columns):

    summary = (
        df.groupby(group_columns, as_index=False)
        .agg(
            images=("image", "nunique"),
            recall_030=("recall_030", "mean"),
            recall_050=("recall_050", "mean"),
            mean_iou=("best_iou", "mean"),
        )
    )

    return summary


def main():

    start = time.perf_counter()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # TRAIN RF9 ON DEVELOPMENT DATA ONLY
    # --------------------------------------------------------

    print("\nLoading development features...")

    dev_df = pd.read_csv(DEV_FEATURES)

    print("Development images:", dev_df["image"].nunique())
    print("Development proposals:", len(dev_df))

    if dev_df["image"].nunique() != 20:
        raise RuntimeError(
            "Expected exactly 20 development images."
        )

    model, positive_index = train_rf9(dev_df)

    print("RF9 training completed.")

    # --------------------------------------------------------
    # LOAD FROZEN INDEPENDENT TEST ANNOTATIONS
    # --------------------------------------------------------

    gt = pd.read_csv(
        TEST_ROOT / "annotations/ground_truth.csv"
    )

    if len(gt) != 60 or gt["image"].nunique() != 60:
        raise RuntimeError(
            "Expected 60 unique test annotations."
        )

    print("\nIndependent test images:", len(gt))

    print("\nCategory distribution:")
    print(gt["label"].value_counts().to_string())

    # --------------------------------------------------------
    # CHECK DEVELOPMENT / TEST OVERLAP
    # --------------------------------------------------------

    development_names = set(dev_df["image"].astype(str))
    test_names = set(gt["image"].astype(str))

    overlap = development_names & test_names

    if overlap:
        raise RuntimeError(
            f"Development/test filename overlap: {overlap}"
        )

    print("\nDevelopment/test filename overlap: 0")

    # --------------------------------------------------------
    # EVALUATE
    # --------------------------------------------------------

    results = []

    for index, (_, row) in enumerate(
        gt.sort_values("image").iterrows(),
        start=1,
    ):

        image_path = TEST_ROOT / "images" / row["image"]

        image_results = evaluate_image(
            image_path,
            row,
            model,
            positive_index,
        )

        results.extend(image_results)

        print(
            f"[{index:02d}/60] "
            f"{row['image']} | "
            f"{row['label']} | "
            f"Hybrid IoU="
            f"{image_results[2]['best_iou']:.4f}"
        )

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # SAVE PER-IMAGE RESULTS
    # --------------------------------------------------------

    results_df.to_csv(
        OUTPUT / "per_image_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # OVERALL SUMMARY
    # --------------------------------------------------------

    overall = summarize(
        results_df,
        ["method"],
    )

    overall.to_csv(
        OUTPUT / "overall_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # CATEGORY SUMMARY
    # --------------------------------------------------------

    category_summary = summarize(
        results_df,
        ["method", "category"],
    )

    category_summary.to_csv(
        OUTPUT / "category_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PAIRED COMPARISON
    # --------------------------------------------------------

    paired = results_df.pivot(
        index="image",
        columns="method",
        values="recall_030",
    )

    baseline = paired["baseline_5"]
    hybrid = paired["hybrid_1_4"]

    comparison = pd.DataFrame([{
        "both_success": int(
            ((baseline == 1) & (hybrid == 1)).sum()
        ),
        "baseline_only": int(
            ((baseline == 1) & (hybrid == 0)).sum()
        ),
        "hybrid_only": int(
            ((baseline == 0) & (hybrid == 1)).sum()
        ),
        "both_fail": int(
            ((baseline == 0) & (hybrid == 0)).sum()
        ),
    }])

    comparison.to_csv(
        OUTPUT / "paired_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("V12.13 INDEPENDENT EVALUATION RESULTS")
    print("=" * 65)

    print("\nOVERALL")
    print(
        overall.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nCATEGORY-WISE")
    print(
        category_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nPAIRED COMPARISON")
    print(comparison.to_string(index=False))

    print(
        f"\nTotal runtime: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("\nResults saved to:", OUTPUT)


if __name__ == "__main__":
    main()
