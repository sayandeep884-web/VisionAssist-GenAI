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


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v127_coverage_analysis")

RESULTS_CSV = OUTPUT_DIR / "v127_coverage_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v127_coverage_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v127_coverage_category.csv"
FAILURES_CSV = OUTPUT_DIR / "v127_failure_analysis.csv"

PREVIOUS_V126_CSV = Path(
    "runs/v126_ranking_quality/v126_ranking_results.csv"
)

PREVIOUS_V124_CSV = Path(
    "runs/v124_allocation_ablation/v124_allocation_results.csv"
)

N_SPLITS = 5
RANDOM_STATE = 42

IOU_THRESHOLD = 0.30
TOP_K = 5
RF_EXTENDED_K = 20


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

    start = time.perf_counter()

    candidates, proposal_df, baseline_ranking = prepare_image(
        image
    )

    rf_ranking = get_rf9_ranking(
        proposal_df,
        model,
        positive_index,
    )

    if len(candidates) < RF_EXTENDED_K:
        raise RuntimeError(
            f"Insufficient proposals for {filename}"
        )

    # Calculate IoU for every generated candidate.
    candidate_ious = np.array([
        float(calculate_iou(box, gt_box))
        for box in candidates
    ])

    # Oracle: best candidate anywhere in the pool.
    oracle_best_id = int(np.argmax(candidate_ious))
    oracle_best_iou = float(candidate_ious[oracle_best_id])

    baseline_ids = baseline_ranking[:TOP_K]
    rf5_ids = rf_ranking[:TOP_K]
    rf20_ids = rf_ranking[:RF_EXTENDED_K]

    baseline_best_iou = float(
        max(candidate_ious[i] for i in baseline_ids)
    )

    rf5_best_iou = float(
        max(candidate_ious[i] for i in rf5_ids)
    )

    rf20_best_iou = float(
        max(candidate_ious[i] for i in rf20_ids)
    )

    first_successful_rank = None

    for rank, proposal_id in enumerate(rf_ranking, start=1):
        if candidate_ious[proposal_id] >= IOU_THRESHOLD:
            first_successful_rank = rank
            break

    oracle_success = oracle_best_iou >= IOU_THRESHOLD
    baseline_success = baseline_best_iou >= IOU_THRESHOLD
    rf5_success = rf5_best_iou >= IOU_THRESHOLD
    rf20_success = rf20_best_iou >= IOU_THRESHOLD

    # Mutually exclusive RF-9 failure classification.
    if not oracle_success:
        failure_type = "candidate_coverage_failure"
    elif rf5_success:
        failure_type = "rf5_success"
    elif first_successful_rank <= RF_EXTENDED_K:
        failure_type = "top5_budget_failure"
    else:
        failure_type = "deep_ranking_failure"

    elapsed = time.perf_counter() - start

    return {
        "fold": fold,
        "image": filename,
        "category": category,
        "candidate_count": len(candidates),
        "oracle_best_id": oracle_best_id,
        "oracle_best_iou": oracle_best_iou,
        "baseline_best_iou": baseline_best_iou,
        "rf5_best_iou": rf5_best_iou,
        "rf20_best_iou": rf20_best_iou,
        "oracle_success": int(oracle_success),
        "baseline_success": int(baseline_success),
        "rf5_success": int(rf5_success),
        "rf20_success": int(rf20_success),
        "first_successful_rank": first_successful_rank,
        "failure_type": failure_type,
        "processing_time": elapsed,
    }


# =====================================================
# REPRODUCIBILITY CHECKS
# =====================================================

def verify_previous_results(results_df):

    if not PREVIOUS_V126_CSV.exists():
        raise FileNotFoundError(PREVIOUS_V126_CSV)

    if not PREVIOUS_V124_CSV.exists():
        raise FileNotFoundError(PREVIOUS_V124_CSV)

    v126 = pd.read_csv(PREVIOUS_V126_CSV)
    v124 = pd.read_csv(PREVIOUS_V124_CSV)

    comparisons = [
        (
            "RF-9 K=5",
            results_df[["image", "fold", "rf5_best_iou"]],
            v126[v126["k"] == 5][
                ["image", "fold", "best_iou"]
            ],
            "rf5_best_iou",
        ),
        (
            "RF-9 K=20",
            results_df[["image", "fold", "rf20_best_iou"]],
            v126[v126["k"] == 20][
                ["image", "fold", "best_iou"]
            ],
            "rf20_best_iou",
        ),
        (
            "Baseline K=5",
            results_df[["image", "fold", "baseline_best_iou"]],
            v124[v124["method"] == "baseline_5_0"][
                ["image", "fold", "best_iou"]
            ],
            "baseline_best_iou",
        ),
    ]

    for name, new, old, column in comparisons:

        merged = new.merge(
            old,
            on=["image", "fold"],
            validate="one_to_one",
        )

        if len(merged) != 20:
            raise RuntimeError(
                f"Incomplete reproducibility check: {name}"
            )

        if not np.allclose(
            merged[column],
            merged["best_iou"],
            rtol=0,
            atol=1e-9,
        ):
            raise RuntimeError(
                f"Reproducibility failed: {name}"
            )

        print(f"Reproduced previous results: {name}")


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 60)
    print("VISIONASSIST V12.7 COVERAGE VS RANKING")
    print("=" * 60)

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
    total_start = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(gt["image"], gt["label"]),
        start=1,
    ):

        train_images = set(gt.iloc[train_idx]["image"])
        val_gt = gt.iloc[val_idx]

        val_images = set(val_gt["image"])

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

            result = evaluate_image(
                image=image,
                filename=filename,
                category=annotation["label"],
                gt_box=gt_box,
                fold=fold,
                model=model,
                positive_index=positive_index,
            )

            all_results.append(result)

            print(
                f"  {filename} | "
                f"{result['failure_type']} | "
                f"Oracle={result['oracle_best_iou']:.4f} | "
                f"RF5={result['rf5_best_iou']:.4f}"
            )

    results_df = pd.DataFrame(all_results)

    if len(results_df) != 20:
        raise RuntimeError(
            "Expected 20 evaluation rows."
        )

    if results_df["image"].nunique() != 20:
        raise RuntimeError(
            "Duplicate or missing development images."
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

    # =================================================
    # OVERALL SUMMARY
    # =================================================

    summary = pd.DataFrame([{
        "images": len(results_df),
        "candidate_oracle_recall": results_df[
            "oracle_success"
        ].mean(),
        "baseline_top5_recall": results_df[
            "baseline_success"
        ].mean(),
        "rf_top5_recall": results_df[
            "rf5_success"
        ].mean(),
        "rf_top20_recall": results_df[
            "rf20_success"
        ].mean(),
        "oracle_mean_iou": results_df[
            "oracle_best_iou"
        ].mean(),
        "baseline_mean_iou": results_df[
            "baseline_best_iou"
        ].mean(),
        "rf5_mean_iou": results_df[
            "rf5_best_iou"
        ].mean(),
        "rf20_mean_iou": results_df[
            "rf20_best_iou"
        ].mean(),
    }])

    summary.to_csv(
        SUMMARY_CSV,
        index=False,
    )

    # =================================================
    # CATEGORY SUMMARY
    # =================================================

    category_summary = (
        results_df.groupby("category")
        .agg(
            images=("image", "count"),
            oracle_recall=("oracle_success", "mean"),
            baseline_recall=("baseline_success", "mean"),
            rf5_recall=("rf5_success", "mean"),
            rf20_recall=("rf20_success", "mean"),
            oracle_mean_iou=("oracle_best_iou", "mean"),
            baseline_mean_iou=("baseline_best_iou", "mean"),
            rf5_mean_iou=("rf5_best_iou", "mean"),
            rf20_mean_iou=("rf20_best_iou", "mean"),
        )
        .reset_index()
    )

    category_summary.to_csv(
        CATEGORY_CSV,
        index=False,
    )

    # =================================================
    # FAILURE ANALYSIS
    # =================================================

    failure_summary = (
        results_df.groupby("failure_type")
        .agg(images=("image", "count"))
        .reset_index()
    )

    failure_summary.to_csv(
        FAILURES_CSV,
        index=False,
    )

    elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 60)
    print("V12.7 COVERAGE ANALYSIS COMPLETE")
    print("=" * 60)

    print(f"\nTotal runtime: {elapsed:.2f}s")

    print("\nOVERALL RESULTS")
    print(summary.to_string(index=False))

    print("\nCATEGORY RESULTS")
    print(category_summary.to_string(index=False))

    print("\nFAILURE ANALYSIS")
    print(failure_summary.to_string(index=False))

    print("\nDETAILED FAILED IMAGES")
    failed = results_df[
        results_df["failure_type"] != "rf5_success"
    ]

    print(
        failed[
            [
                "image",
                "category",
                "oracle_best_iou",
                "baseline_best_iou",
                "rf5_best_iou",
                "rf20_best_iou",
                "first_successful_rank",
                "failure_type",
            ]
        ].to_string(index=False)
    )

    print("\nSaved files:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(FAILURES_CSV)


if __name__ == "__main__":
    main()
