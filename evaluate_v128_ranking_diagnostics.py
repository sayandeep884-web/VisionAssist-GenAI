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

OUTPUT_DIR = Path("runs/v128_ranking_diagnostics")

PROPOSALS_CSV = OUTPUT_DIR / "v128_proposal_diagnostics.csv"
IMAGE_CSV = OUTPUT_DIR / "v128_image_diagnostics.csv"
CATEGORY_CSV = OUTPUT_DIR / "v128_category_diagnostics.csv"
FEATURE_CSV = OUTPUT_DIR / "v128_feature_diagnostics.csv"
TRAINING_CSV = OUTPUT_DIR / "v128_training_balance.csv"

V127_CSV = Path(
    "runs/v127_coverage_analysis/v127_coverage_results.csv"
)

N_SPLITS = 5
RANDOM_STATE = 42
TOP_K = 5
IOU_THRESHOLD = 0.30


# =====================================================
# SCORE ALL CANDIDATES
# =====================================================

def analyze_image(
    image,
    filename,
    category,
    gt_box,
    fold,
    model,
    positive_index,
):

    candidates, proposal_df, _ = prepare_image(image)

    ranking = get_rf9_ranking(
        proposal_df,
        model,
        positive_index,
    )

    scores = model.predict_proba(
        proposal_df[RF9_FEATURES]
    )[:, positive_index]

    if len(ranking) != len(candidates):
        raise RuntimeError(
            f"Ranking/candidate mismatch: {filename}"
        )

    if len(set(ranking)) != len(ranking):
        raise RuntimeError(
            f"Duplicate ranking IDs: {filename}"
        )

    # Map proposal ID to its RF rank.
    rank_lookup = {
        int(proposal_id): rank
        for rank, proposal_id in enumerate(ranking, start=1)
    }

    proposal_rows = []

    for proposal_id in range(len(candidates)):

        iou = float(
            calculate_iou(
                candidates[proposal_id],
                gt_box,
            )
        )

        row = {
            "fold": fold,
            "image": filename,
            "category": category,
            "proposal_id": proposal_id,
            "rf_rank": rank_lookup[proposal_id],
            "rf_score": float(scores[proposal_id]),
            "iou": iou,
            "is_positive_030": int(iou >= IOU_THRESHOLD),
            "selected_top5": int(
                rank_lookup[proposal_id] <= TOP_K
            ),
        }

        for feature in RF9_FEATURES:
            row[feature] = float(
                proposal_df.iloc[proposal_id][feature]
            )

        proposal_rows.append(row)

    proposal_result = pd.DataFrame(proposal_rows)

    positive = proposal_result[
        proposal_result["is_positive_030"] == 1
    ]

    negative = proposal_result[
        proposal_result["is_positive_030"] == 0
    ]

    top5 = proposal_result[
        proposal_result["selected_top5"] == 1
    ]

    oracle_iou = float(
        proposal_result["iou"].max()
    )

    rf5_iou = float(top5["iou"].max())

    first_successful_rank = (
        int(positive["rf_rank"].min())
        if not positive.empty
        else np.nan
    )

    image_row = {
        "fold": fold,
        "image": filename,
        "category": category,
        "candidate_count": len(candidates),
        "positive_count": len(positive),
        "positive_fraction": (
            len(positive) / len(candidates)
        ),
        "oracle_best_iou": oracle_iou,
        "rf5_best_iou": rf5_iou,
        "first_successful_rank": first_successful_rank,
        "positive_mean_score": (
            positive["rf_score"].mean()
            if not positive.empty
            else np.nan
        ),
        "negative_mean_score": (
            negative["rf_score"].mean()
            if not negative.empty
            else np.nan
        ),
        "top5_mean_score": top5["rf_score"].mean(),
        "top5_mean_iou": top5["iou"].mean(),
    }

    return proposal_rows, image_row


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 65)
    print("VISIONASSIST V12.8 RANKING ERROR DIAGNOSTICS")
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

    all_proposals = []
    all_images = []
    training_rows = []

    total_start = time.perf_counter()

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
                "Training/validation image leakage."
            )

        train_dev = dev[
            dev["image"].isin(train_images)
        ].copy()

        model, positive_index = train_rf9(
            train_dev
        )

        # Training-label balance, not validation labels.
        if "label" in train_dev.columns:
            for label_value, count in (
                train_dev["label"]
                .value_counts(dropna=False)
                .items()
            ):
                training_rows.append({
                    "fold": fold,
                    "training_label": str(label_value),
                    "count": int(count),
                })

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

            proposal_rows, image_row = analyze_image(
                image=image,
                filename=filename,
                category=annotation["label"],
                gt_box=gt_box,
                fold=fold,
                model=model,
                positive_index=positive_index,
            )

            all_proposals.extend(proposal_rows)
            all_images.append(image_row)

            print(
                f"  {filename} | "
                f"Positive proposals: "
                f"{image_row['positive_count']} | "
                f"First rank: "
                f"{image_row['first_successful_rank']} | "
                f"RF5 IoU: "
                f"{image_row['rf5_best_iou']:.4f}"
            )

    proposal_df = pd.DataFrame(all_proposals)
    image_df = pd.DataFrame(all_images)

    if len(image_df) != 20:
        raise RuntimeError(
            "Expected 20 image-level results."
        )

    # =================================================
    # REPRODUCE V12.7
    # =================================================

    if not V127_CSV.exists():
        raise FileNotFoundError(V127_CSV)

    previous = pd.read_csv(V127_CSV)

    merged = image_df.merge(
        previous[
            [
                "image",
                "fold",
                "oracle_best_iou",
                "rf5_best_iou",
            ]
        ],
        on=["image", "fold"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )

    if len(merged) != 20:
        raise RuntimeError(
            "Incomplete V12.7 comparison."
        )

    for metric in ["oracle_best_iou", "rf5_best_iou"]:
        if not np.allclose(
            merged[f"{metric}_new"],
            merged[f"{metric}_old"],
            rtol=0,
            atol=1e-9,
        ):
            raise RuntimeError(
                f"V12.7 mismatch: {metric}"
            )

    print("\nV12.7 reproducibility check PASSED.")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    proposal_df.to_csv(
        PROPOSALS_CSV,
        index=False,
    )

    image_df.to_csv(
        IMAGE_CSV,
        index=False,
    )

    # =================================================
    # CATEGORY DIAGNOSTICS
    # =================================================

    category_df = (
        image_df.groupby("category")
        .agg(
            images=("image", "count"),
            mean_positive_fraction=(
                "positive_fraction", "mean"
            ),
            mean_positive_score=(
                "positive_mean_score", "mean"
            ),
            mean_negative_score=(
                "negative_mean_score", "mean"
            ),
            mean_first_rank=(
                "first_successful_rank", "mean"
            ),
            mean_rf5_iou=("rf5_best_iou", "mean"),
            mean_oracle_iou=("oracle_best_iou", "mean"),
        )
        .reset_index()
    )

    category_df.to_csv(
        CATEGORY_CSV,
        index=False,
    )

    # =================================================
    # FEATURE DIAGNOSTICS
    # =================================================

    feature_rows = []

    for category, group in proposal_df.groupby("category"):

        good = group[
            group["is_positive_030"] == 1
        ]

        bad = group[
            group["is_positive_030"] == 0
        ]

        top5 = group[
            group["selected_top5"] == 1
        ]

        for feature in RF9_FEATURES:

            feature_rows.append({
                "category": category,
                "feature": feature,
                "positive_mean": (
                    good[feature].mean()
                    if not good.empty
                    else np.nan
                ),
                "negative_mean": (
                    bad[feature].mean()
                    if not bad.empty
                    else np.nan
                ),
                "top5_mean": top5[feature].mean(),
            })

    feature_df = pd.DataFrame(feature_rows)

    feature_df.to_csv(
        FEATURE_CSV,
        index=False,
    )

    training_df = pd.DataFrame(training_rows)

    training_df.to_csv(
        TRAINING_CSV,
        index=False,
    )

    elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 65)
    print("V12.8 DIAGNOSTICS COMPLETE")
    print("=" * 65)

    print(f"\nTotal runtime: {elapsed:.2f}s")
    print(f"Total evaluated proposals: {len(proposal_df)}")

    print("\nCATEGORY DIAGNOSTICS")
    print(category_df.to_string(index=False))

    print("\nTRAINING LABEL BALANCE")
    print(training_df.to_string(index=False))

    print("\nFLAT-MARKING FEATURE DIAGNOSTICS")

    flat = feature_df[
        feature_df["category"] == "flat_marking"
    ]

    print(flat.to_string(index=False))

    print("\nFLAT-MARKING IMAGE DIAGNOSTICS")

    flat_images = image_df[
        image_df["category"] == "flat_marking"
    ]

    print(
        flat_images[
            [
                "image",
                "candidate_count",
                "positive_count",
                "positive_fraction",
                "positive_mean_score",
                "negative_mean_score",
                "first_successful_rank",
                "rf5_best_iou",
            ]
        ].to_string(index=False)
    )

    print("\nSaved files:")
    print(PROPOSALS_CSV)
    print(IMAGE_CSV)
    print(CATEGORY_CSV)
    print(FEATURE_CSV)
    print(TRAINING_CSV)


if __name__ == "__main__":
    main()
