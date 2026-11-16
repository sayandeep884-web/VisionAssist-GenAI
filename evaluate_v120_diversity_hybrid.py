from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold

from evaluate_v104_topk_selection import calculate_iou

from evaluate_v114_hybrid_selection import (
    create_model,
    get_baseline_ranking,
    select_hybrid,
    FEATURES,
    TOP_K,
)


# =====================================================
# CONFIGURATION
# =====================================================

TRAIN_CSV = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

IMAGE_DIR = Path("datasets/v9_development/images")

OUTPUT_DIR = Path("runs/v120_diversity_hybrid")

RESULTS_CSV = OUTPUT_DIR / "v120_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v120_summary.csv"

DIVERSITY_PENALTY = 0.20
N_SPLITS = 5


# =====================================================
# HELPER: GET PROPOSAL BOX
# =====================================================

def get_box(proposals, proposal_id):

    row = proposals.iloc[int(proposal_id)]

    return tuple(
        int(row[column])
        for column in ("x1", "y1", "x2", "y2")
    )


# =====================================================
# DIVERSITY-AWARE RF SELECTION
# =====================================================

def select_diverse_rf(
    proposals,
    probabilities,
    baseline_ids,
    penalty=DIVERSITY_PENALTY,
):

    baseline_ids = [
        int(proposal_id)
        for proposal_id in baseline_ids
    ]

    selected_boxes = [
        get_box(proposals, proposal_id)
        for proposal_id in baseline_ids
    ]

    selected_set = set(baseline_ids)

    best_id = None
    best_score = -float("inf")

    for proposal_id in range(len(proposals)):

        if proposal_id in selected_set:
            continue

        candidate_box = get_box(
            proposals,
            proposal_id
        )

        max_overlap = max(
            (
                calculate_iou(
                    candidate_box,
                    selected_box
                )
                for selected_box in selected_boxes
            ),
            default=0.0
        )

        score = (
            float(probabilities[proposal_id])
            - penalty * max_overlap
        )

        if score > best_score:
            best_score = score
            best_id = proposal_id

    if best_id is None:
        raise RuntimeError(
            "No available RF candidate."
        )

    return baseline_ids + [best_id]


# =====================================================
# EVALUATION
# =====================================================

def evaluate_ids(
    proposals,
    selected_ids,
):

    ground_truth_ious = (
        proposals["iou"].to_numpy()
    )

    best_iou = max(
        float(ground_truth_ious[int(proposal_id)])
        for proposal_id in selected_ids
    )

    return {
        "best_iou": best_iou,
        "hit_030": int(best_iou >= 0.30),
        "hit_050": int(best_iou >= 0.50),
    }


# =====================================================
# MAIN
# =====================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "\nVISIONASSIST V12.0 "
        "DIVERSITY-AWARE HYBRID EVALUATION"
    )

    print("=" * 70)

    # -------------------------------------------------
    # LOAD V9 DEVELOPMENT DATASET
    # -------------------------------------------------

    if not TRAIN_CSV.exists():
        raise FileNotFoundError(TRAIN_CSV)

    df = pd.read_csv(TRAIN_CSV)

    required_columns = set(FEATURES) | {
        "image",
        "label_030",
        "proposal_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "iou",
    }

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing columns: "
            f"{sorted(missing_columns)}"
        )

    image_names = sorted(
        df["image"].unique()
    )

    print(
        f"\nDevelopment images: {len(image_names)}"
    )

    print(
        f"Total proposals: {len(df)}"
    )

    print(
        f"Features: {FEATURES}"
    )

    print(
        f"Diversity penalty: {DIVERSITY_PENALTY}"
    )

    # -------------------------------------------------
    # SAME GROUPKFOLD STRUCTURE AS V11.4
    # -------------------------------------------------

    labels = (
        df["label_030"]
        .astype(int)
        .to_numpy()
    )

    groups = df["image"].to_numpy()

    splitter = GroupKFold(
        n_splits=N_SPLITS
    )

    folds = list(
        splitter.split(
            df,
            labels,
            groups
        )
    )

    results = []

    # -------------------------------------------------
    # CROSS-VALIDATION
    # -------------------------------------------------

    for fold, (
        train_idx,
        test_idx
    ) in enumerate(folds, start=1):

        train_df = df.iloc[train_idx]

        test_df = df.iloc[test_idx]

        train_images = set(
            train_df["image"].unique()
        )

        test_images = sorted(
            test_df["image"].unique()
        )

        # Verify no image leakage
        overlap = (
            train_images & set(test_images)
        )

        if overlap:
            raise RuntimeError(
                f"Image leakage in fold {fold}: "
                f"{overlap}"
            )

        print(
            f"\nFold {fold}"
            f" | Train images: {len(train_images)}"
            f" | Test images: {len(test_images)}"
        )

        # ---------------------------------------------
        # TRAIN RANDOM FOREST
        # ---------------------------------------------

        model = create_model()

        model.fit(
            train_df[FEATURES],
            train_df["label_030"].astype(int)
        )

        if 1 not in model.classes_:
            raise RuntimeError(
                "Positive class missing from "
                f"training fold {fold}"
            )

        positive_index = (
            list(model.classes_).index(1)
        )

        # ---------------------------------------------
        # EVALUATE TEST IMAGES
        # ---------------------------------------------

        for filename in test_images:

            proposals = (
                test_df[
                    test_df["image"] == filename
                ]
                .sort_values("proposal_id")
                .reset_index(drop=True)
            )

            expected_ids = np.arange(
                len(proposals)
            )

            actual_ids = (
                proposals["proposal_id"]
                .to_numpy()
            )

            if not np.array_equal(
                actual_ids,
                expected_ids
            ):
                raise RuntimeError(
                    "Proposal ID mismatch: "
                    f"{filename}"
                )

            image = cv2.imread(
                str(IMAGE_DIR / filename)
            )

            if image is None:
                raise FileNotFoundError(
                    IMAGE_DIR / filename
                )

            if len(proposals) < TOP_K:
                raise RuntimeError(
                    f"Insufficient proposals: {filename}"
                )

            # -----------------------------------------
            # BASELINE RANKING
            # -----------------------------------------

            baseline_ranking = (
                get_baseline_ranking(
                    image,
                    proposals
                )
            )

            baseline_ids = (
                baseline_ranking[:TOP_K]
            )

            # -----------------------------------------
            # RANDOM FOREST RANKING
            # -----------------------------------------

            probabilities = (
                model.predict_proba(
                    proposals[FEATURES]
                )[:, positive_index]
            )

            rf_ranking = (
                np.argsort(
                    -probabilities,
                    kind="stable"
                ).tolist()
            )

            # -----------------------------------------
            # ORIGINAL HYBRID 4:1
            # -----------------------------------------

            hybrid_ids = select_hybrid(
                baseline_ranking,
                rf_ranking,
                baseline_count=4,
                rf_count=1,
                top_k=TOP_K
            )

            # -----------------------------------------
            # NEW DIVERSITY-AWARE RF HYBRID
            # -----------------------------------------

            diverse_ids = select_diverse_rf(
                proposals,
                probabilities,
                baseline_ranking[:4],
                penalty=DIVERSITY_PENALTY
            )

            if len(set(diverse_ids)) != TOP_K:
                raise RuntimeError(
                    "Diversity hybrid did not "
                    "select five unique proposals."
                )

            # -----------------------------------------
            # CALCULATE METRICS
            # -----------------------------------------

            configurations = {
                "baseline_only": baseline_ids,
                "hybrid_4_1": hybrid_ids,
                "diversity_rf_hybrid": diverse_ids,
            }

            for method, selected_ids in (
                configurations.items()
            ):

                metrics = evaluate_ids(
                    proposals,
                    selected_ids
                )

                results.append({
                    "fold": fold,
                    "image": filename,
                    "method": method,
                    "best_iou": metrics["best_iou"],
                    "hit_030": metrics["hit_030"],
                    "hit_050": metrics["hit_050"],
                    "selected_proposal_ids": (
                        str(selected_ids)
                    ),
                })

            baseline_metrics = evaluate_ids(
                proposals,
                baseline_ids
            )

            hybrid_metrics = evaluate_ids(
                proposals,
                hybrid_ids
            )

            diverse_metrics = evaluate_ids(
                proposals,
                diverse_ids
            )

            print(
                f"  {filename}"
                f" | Baseline: "
                f"{baseline_metrics['best_iou']:.4f}"
                f" | Hybrid: "
                f"{hybrid_metrics['best_iou']:.4f}"
                f" | Diverse: "
                f"{diverse_metrics['best_iou']:.4f}"
            )

    # -------------------------------------------------
    # SAVE DETAILED RESULTS
    # -------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    results_df.to_csv(
        RESULTS_CSV,
        index=False
    )

    # -------------------------------------------------
    # GENERATE SUMMARY
    # -------------------------------------------------

    summary_df = (
        results_df.groupby(
            "method",
            as_index=False
        )
        .agg(
            images=("image", "count"),
            recall_030=("hit_030", "mean"),
            recall_050=("hit_050", "mean"),
            avg_best_iou=("best_iou", "mean"),
        )
    )

    summary_df.to_csv(
        SUMMARY_CSV,
        index=False
    )

    print("\n" + "=" * 70)
    print("V12.0 FINAL SUMMARY")
    print("=" * 70)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nResults saved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)


if __name__ == "__main__":
    main()