import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from evaluate_v124_allocation_ablation import (
    DEV_CSV,
    IMAGE_DIR,
    GT_CSV,
    validate_data,
    train_rf9,
    prepare_image,
    get_rf9_ranking,
)

from evaluate_v104_topk_selection import calculate_iou

from evaluate_v1211_diversity_reranking import select_with_nms


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v1212_hybrid_allocation")

RESULTS_CSV = OUTPUT_DIR / "v1212_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v1212_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v1212_category.csv"
CHANGES_CSV = OUTPUT_DIR / "v1212_changes.csv"

V124_CSV = Path(
    "runs/v124_allocation_ablation/v124_allocation_results.csv"
)

V1211_CSV = Path(
    "runs/v1211_diversity_reranking/v1211_results.csv"
)

TOP_K = 5
N_SPLITS = 5
RANDOM_STATE = 42
NMS_THRESHOLD = 0.70

METHODS = {
    "baseline_5_0": (5, 0),
    "hybrid_4_1": (4, 1),
    "hybrid_3_2": (3, 2),
    "hybrid_2_3": (2, 3),
    "hybrid_1_4": (1, 4),
    "rf_nms_0_5": (0, 5),
}


# =====================================================
# FIXED-BUDGET HYBRID SELECTION
# =====================================================

def select_hybrid(
    baseline_ranking,
    rf_nms_ranking,
    baseline_count,
    rf_count,
    k=5,
):
    """
    Select k unique proposal IDs.

    First take the requested baseline allocation,
    then the RF-NMS allocation.

    If duplicate IDs reduce the total count,
    fill remaining slots from the two rankings.
    """

    assert baseline_count + rf_count == k

    selected = []
    selected_set = set()

    def add_from_ranking(ranking, count):

        added = 0

        for proposal_id in ranking:

            proposal_id = int(proposal_id)

            if proposal_id in selected_set:
                continue

            selected.append(proposal_id)
            selected_set.add(proposal_id)

            added += 1

            if added == count:
                break

        if added != count:
            raise RuntimeError(
                "Insufficient unique proposals."
            )

    if baseline_count > 0:
        add_from_ranking(
            baseline_ranking,
            baseline_count,
        )

    if rf_count > 0:
        add_from_ranking(
            rf_nms_ranking,
            rf_count,
        )

    if len(selected) != k:
        raise RuntimeError(
            f"Expected {k} proposals, got {len(selected)}."
        )

    return selected


# =====================================================
# REPRODUCIBILITY CHECKS
# =====================================================

def verify_against_previous(
    results_df,
    current_method,
    previous_csv,
    previous_method,
):

    previous = pd.read_csv(previous_csv)

    old = previous[
        previous["method"] == previous_method
    ][["image", "fold", "best_iou"]]

    new = results_df[
        results_df["method"] == current_method
    ][["image", "fold", "best_iou"]]

    merged = new.merge(
        old,
        on=["image", "fold"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )

    if len(merged) != 20:
        raise RuntimeError(
            f"{current_method}: incomplete verification."
        )

    if not np.allclose(
        merged["best_iou_new"],
        merged["best_iou_old"],
        rtol=0,
        atol=1e-9,
    ):
        raise RuntimeError(
            f"{current_method}: reproducibility FAILED."
        )

    print(
        f"{current_method}: reproducibility PASSED."
    )


# =====================================================
# EVALUATE ONE IMAGE
# =====================================================

def evaluate_image(
    image,
    filename,
    category,
    gt_box,
    fold,
    model,
    positive_index,
):

    candidates, proposal_df, baseline_ranking = (
        prepare_image(image)
    )

    rf_ranking = get_rf9_ranking(
        proposal_df,
        model,
        positive_index,
    )

    # Create a complete RF-NMS ranking.
    # The first five must reproduce V12.11.
    rf_nms_ranking = select_with_nms(
        candidates,
        rf_ranking,
        NMS_THRESHOLD,
        k=len(candidates),
    )

    candidate_ious = np.array([
        float(calculate_iou(box, gt_box))
        for box in candidates
    ])

    rows = []

    for method, (baseline_count, rf_count) in METHODS.items():

        selected = select_hybrid(
            baseline_ranking,
            rf_nms_ranking,
            baseline_count,
            rf_count,
            TOP_K,
        )

        best_iou = float(
            max(candidate_ious[i] for i in selected)
        )

        rows.append({
            "fold": fold,
            "image": filename,
            "category": category,
            "method": method,
            "best_iou": best_iou,
            "matched_030": int(best_iou >= 0.30),
            "matched_050": int(best_iou >= 0.50),
            "selected_proposal_ids": ",".join(
                str(i) for i in selected
            ),
        })

    return rows


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 65)
    print("VISIONASSIST V12.12 HYBRID ALLOCATION")
    print("=" * 65)

    dev = pd.read_csv(DEV_CSV)
    gt = pd.read_csv(GT_CSV)

    validate_data(dev, gt)

    gt = gt.sort_values("image").reset_index(drop=True)

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    all_results = []
    start_time = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(gt["image"], gt["label"]),
        start=1,
    ):

        train_images = set(
            gt.iloc[train_idx]["image"]
        )

        val_gt = gt.iloc[val_idx]

        if train_images & set(val_gt["image"]):
            raise RuntimeError(
                "Training/validation leakage."
            )

        train_df = dev[
            dev["image"].isin(train_images)
        ].copy()

        if train_df["image"].nunique() != 16:
            raise RuntimeError(
                "Expected 16 training images."
            )

        model, positive_index = train_rf9(train_df)

        print(f"\nFold {fold}/{N_SPLITS}")

        for _, annotation in val_gt.iterrows():

            filename = annotation["image"]
            image_path = IMAGE_DIR / filename

            image = cv2.imread(str(image_path))

            if image is None:
                raise FileNotFoundError(image_path)

            gt_box = tuple(
                int(float(annotation[key]))
                for key in ["x1", "y1", "x2", "y2"]
            )

            rows = evaluate_image(
                image,
                filename,
                annotation["label"],
                gt_box,
                fold,
                model,
                positive_index,
            )

            all_results.extend(rows)

            print(
                f"  {filename} | "
                f"{annotation['label']} | "
                f"{len(rows)} methods evaluated"
            )

    results_df = pd.DataFrame(all_results)

    expected = 20 * len(METHODS)

    if len(results_df) != expected:
        raise RuntimeError(
            f"Expected {expected} rows."
        )

    # Verify original baseline.
    verify_against_previous(
        results_df,
        "baseline_5_0",
        V124_CSV,
        "baseline_5_0",
    )

    # Verify RF-NMS 0.70.
    verify_against_previous(
        results_df,
        "rf_nms_0_5",
        V1211_CSV,
        "RF9_NMS_070",
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    summary = (
        results_df.groupby("method")
        .agg(
            images=("image", "count"),
            recall_030=("matched_030", "mean"),
            recall_050=("matched_050", "mean"),
            mean_iou=("best_iou", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(
        SUMMARY_CSV,
        index=False,
    )

    category_summary = (
        results_df.groupby(["method", "category"])
        .agg(
            images=("image", "count"),
            recall_030=("matched_030", "mean"),
            recall_050=("matched_050", "mean"),
            mean_iou=("best_iou", "mean"),
        )
        .reset_index()
    )

    category_summary.to_csv(
        CATEGORY_CSV,
        index=False,
    )

    pivot = results_df.pivot(
        index=["image", "category"],
        columns="method",
        values="best_iou",
    ).reset_index()

    pivot.to_csv(
        CHANGES_CSV,
        index=False,
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("V12.12 HYBRID ALLOCATION COMPLETE")
    print("=" * 65)

    print(f"\nRuntime: {elapsed:.2f}s")

    print("\nOVERALL RESULTS")
    print(summary.to_string(index=False))

    print("\nCATEGORY RESULTS")
    print(category_summary.to_string(index=False))

    print("\nIMAGE-LEVEL RESULTS")
    print(pivot.to_string(index=False))

    print("\nSaved files:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(CHANGES_CSV)


if __name__ == "__main__":
    main()
