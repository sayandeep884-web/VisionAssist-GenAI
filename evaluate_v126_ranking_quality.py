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
    RF9_FEATURES,
    validate_data,
    train_rf9,
    prepare_image,
    get_rf9_ranking,
)

from evaluate_v104_topk_selection import calculate_iou


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v126_ranking_quality")

RESULTS_CSV = OUTPUT_DIR / "v126_ranking_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v126_ranking_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v126_ranking_category.csv"
FOLD_CSV = OUTPUT_DIR / "v126_ranking_folds.csv"

K_VALUES = [1, 2, 3, 4, 5, 10, 20]

N_SPLITS = 5
RANDOM_STATE = 42

IOU_THRESHOLDS = [0.30, 0.50]


# =====================================================
# EVALUATE RF-9 RANKING FOR ONE IMAGE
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

    start = time.perf_counter()

    candidates, proposal_df, _ = prepare_image(image)

    rf_ranking = get_rf9_ranking(
        proposal_df,
        model,
        positive_index,
    )

    if len(rf_ranking) < max(K_VALUES):
        raise RuntimeError(
            f"Insufficient RF proposals: {filename}"
        )

    # Compute IoU for every RF-ranked proposal once.
    ranked_ious = np.array([
        float(
            calculate_iou(
                candidates[proposal_id],
                gt_box,
            )
        )
        for proposal_id in rf_ranking
    ])

    # First rank that reaches each IoU threshold.
    first_rank_030 = next(
        (
            index + 1
            for index, iou in enumerate(ranked_ious)
            if iou >= 0.30
        ),
        None,
    )

    first_rank_050 = next(
        (
            index + 1
            for index, iou in enumerate(ranked_ious)
            if iou >= 0.50
        ),
        None,
    )

    rows = []

    for k in K_VALUES:

        best_iou = float(
            ranked_ious[:k].max()
        )

        rows.append({
            "fold": fold,
            "image": filename,
            "category": category,
            "k": k,
            "best_iou": best_iou,
            "matched_030": int(best_iou >= 0.30),
            "matched_050": int(best_iou >= 0.50),
            "first_rank_030": first_rank_030,
            "first_rank_050": first_rank_050,
            "candidate_count": len(candidates),
        })

    elapsed = time.perf_counter() - start

    for row in rows:
        row["shared_processing_time"] = elapsed

    return rows


# =====================================================
# VERIFY V12.4 RF-9 RESULTS AT K=5
# =====================================================

def verify_previous_results(results_df):

    previous_path = Path(
        "runs/v124_allocation_ablation/"
        "v124_allocation_results.csv"
    )

    if not previous_path.exists():
        raise FileNotFoundError(previous_path)

    previous = pd.read_csv(previous_path)

    old = previous[
        previous["method"] == "rf_0_5"
    ][["image", "fold", "best_iou"]]

    new = results_df[
        results_df["k"] == 5
    ][["image", "fold", "best_iou"]]

    merged = new.merge(
        old,
        on=["image", "fold"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )

    if len(merged) != 20:
        raise RuntimeError(
            "Incomplete V12.4 reproducibility comparison."
        )

    if not np.allclose(
        merged["best_iou_new"],
        merged["best_iou_old"],
        rtol=0,
        atol=1e-9,
    ):
        raise RuntimeError(
            "V12.6 RF-9 K=5 does not reproduce V12.4."
        )

    print("Reproduced V12.4 RF-9 results at K=5.")


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 60)
    print("VISIONASSIST V12.6 RF-9 RANKING QUALITY")
    print("=" * 60)

    dev = pd.read_csv(DEV_CSV)
    gt = pd.read_csv(GT_CSV)

    validate_data(dev, gt)

    gt = gt.sort_values(
        "image"
    ).reset_index(drop=True)

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    all_results = []
    total_start = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(gt["image"], gt["label"]),
        start=1,
    ):

        train_images = set(
            gt.iloc[train_idx]["image"]
        )

        val_gt = gt.iloc[val_idx]

        val_images = set(
            val_gt["image"]
        )

        if train_images & val_images:
            raise RuntimeError(
                "Training/validation image leakage."
            )

        train_dev = dev[
            dev["image"].isin(train_images)
        ].copy()

        if train_dev["image"].nunique() != 16:
            raise RuntimeError(
                "Expected 16 training images."
            )

        model, positive_index = train_rf9(train_dev)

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
                image=image,
                filename=filename,
                category=annotation["label"],
                gt_box=gt_box,
                fold=fold,
                model=model,
                positive_index=positive_index,
            )

            all_results.extend(rows)

            print(
                f"  {filename} | "
                f"{annotation['label']} | "
                f"{len(K_VALUES)} K-values evaluated"
            )

    results_df = pd.DataFrame(all_results)

    expected_rows = 20 * len(K_VALUES)

    if len(results_df) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rows."
        )

    # Ensure each image has one result per K.
    for k in K_VALUES:
        subset = results_df[results_df["k"] == k]

        if len(subset) != 20 or subset["image"].nunique() != 20:
            raise RuntimeError(
                f"Incomplete results at K={k}"
            )

    # Recall and best IoU must never decrease as K grows.
    for filename, group in results_df.groupby("image"):

        group = group.sort_values("k")

        if np.any(
            np.diff(group["best_iou"].to_numpy()) < -1e-12
        ):
            raise RuntimeError(
                f"Non-monotonic IoU for {filename}"
            )

    verify_previous_results(results_df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    summary = (
        results_df.groupby("k")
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
        results_df.groupby(["k", "category"])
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

    fold_summary = (
        results_df.groupby(["fold", "k"])
        .agg(
            images=("image", "count"),
            recall_030=("matched_030", "mean"),
            recall_050=("matched_050", "mean"),
            mean_iou=("best_iou", "mean"),
        )
        .reset_index()
    )

    fold_summary.to_csv(
        FOLD_CSV,
        index=False,
    )

    elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 60)
    print("V12.6 RANKING QUALITY COMPLETE")
    print("=" * 60)

    print(f"\nTotal runtime: {elapsed:.2f}s")

    print("\nOVERALL RESULTS")
    print(summary.to_string(index=False))

    print("\nCATEGORY RESULTS")
    print(category_summary.to_string(index=False))

    print("\nFIRST SUCCESSFUL RANK (IoU >= 0.30)")

    first_ranks = (
        results_df[results_df["k"] == 1][
            ["image", "category", "first_rank_030"]
        ]
        .sort_values("first_rank_030")
    )

    print(first_ranks.to_string(index=False))

    print("\nSaved files:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(FOLD_CSV)


if __name__ == "__main__":
    main()