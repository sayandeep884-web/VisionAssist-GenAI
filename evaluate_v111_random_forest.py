import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from evaluate_v104_topk_selection import (
    calculate_iou,
    select_diversity_aware,
    calculate_saliency_map,
)

import cv2


# =====================================================
# CONFIGURATION
# =====================================================

DATASET_CSV = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

IMAGE_DIR = Path("datasets/v9_development/images")

OUTPUT_DIR = Path("runs/v11_learned_ranking")

RESULTS_CSV = OUTPUT_DIR / "v111_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v111_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "v111_summary.json"
IMPORTANCE_CSV = OUTPUT_DIR / "v111_feature_importance.csv"

TOP_K = 5
N_SPLITS = 5
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "area_ratio",
    "aspect_ratio",
    "center_x",
    "center_y",
    "width_ratio",
    "height_ratio",
    "saliency",
    "edge_density",
    "contrast",
]


# =====================================================
# MODEL
# =====================================================

def create_model():

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# =====================================================
# METRICS
# =====================================================

def calculate_metrics(
    selected,
    ground_truth
):

    best_iou = max(
        (
            calculate_iou(box, ground_truth)
            for box in selected
        ),
        default=0.0
    )

    return {
        "best_iou": best_iou,
        "matched_030": int(best_iou >= 0.30),
        "matched_050": int(best_iou >= 0.50),
    }


# =====================================================
# MAIN
# =====================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not DATASET_CSV.exists():
        raise FileNotFoundError(DATASET_CSV)

    df = pd.read_csv(DATASET_CSV)

    required_columns = (
        FEATURE_COLUMNS
        + [
            "image", "category",
            "label_030", "iou",
            "x1", "y1", "x2", "y2"
        ]
    )

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    groups = df["image"].values

    unique_images = df["image"].nunique()

    if unique_images < N_SPLITS:
        raise ValueError(
            "Not enough distinct images for GroupKFold."
        )

    X = df[FEATURE_COLUMNS]
    y = df["label_030"]

    splitter = GroupKFold(
        n_splits=N_SPLITS
    )

    results = []
    feature_importances = []

    print("\nVISIONASSIST V11.1 RANDOM FOREST")
    print("=" * 85)

    print("Images:", unique_images)
    print("Proposals:", len(df))
    print("Features:", len(FEATURE_COLUMNS))
    print("Cross-validation folds:", N_SPLITS)

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups),
        start=1
    ):

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_test = X.iloc[test_idx]

        test_df = df.iloc[test_idx].copy()

        train_images = set(
            df.iloc[train_idx]["image"]
        )

        test_images = set(
            test_df["image"]
        )

        assert train_images.isdisjoint(
            test_images
        ), "Image leakage detected!"

        model = create_model()

        train_start = time.perf_counter()

        model.fit(
            X_train,
            y_train
        )

        train_time = (
            time.perf_counter() - train_start
        )

        # Probability of positive class
        positive_index = list(
            model.classes_
        ).index(1)

        predict_start = time.perf_counter()

        probabilities = model.predict_proba(
            X_test
        )[:, positive_index]

        prediction_time = (
            time.perf_counter() - predict_start
        )

        test_df["rf_score"] = probabilities

        for feature, importance in zip(
            FEATURE_COLUMNS,
            model.feature_importances_
        ):

            feature_importances.append({
                "fold": fold,
                "feature": feature,
                "importance": float(importance)
            })

        print(
            f"\nFold {fold} | "
            f"Train images={len(train_images)} | "
            f"Test images={len(test_images)} | "
            f"Training={train_time:.3f}s"
        )

        for filename, image_df in test_df.groupby(
            "image",
            sort=True
        ):

            image = cv2.imread(
                str(IMAGE_DIR / filename)
            )

            if image is None:
                raise FileNotFoundError(
                    IMAGE_DIR / filename
                )

            # Ground truth is used only for evaluation.
            # Proposal IoU values are precomputed labels.
            # We recover the original GT from annotation CSV.

            annotation_df = pd.read_csv(
                "datasets/v9_development/"
                "annotations/ground_truth.csv"
            )

            gt_row = annotation_df[
                annotation_df["image"] == filename
            ].iloc[0]

            gt = tuple(
                int(float(gt_row[key]))
                for key in ("x1", "y1", "x2", "y2")
            )

            # -----------------------------------------
            # RANDOM FOREST TOP-5
            # -----------------------------------------

            ranked_df = image_df.sort_values(
                "rf_score",
                ascending=False,
                kind="stable"
            )

            top5_df = ranked_df.head(TOP_K)

            rf_boxes = [
                tuple(
                    int(row[key])
                    for key in ("x1", "y1", "x2", "y2")
                )
                for _, row in top5_df.iterrows()
            ]

            rf_metrics = calculate_metrics(
                rf_boxes,
                gt
            )

            # -----------------------------------------
            # EXISTING DIVERSITY-AWARE BASELINE
            # -----------------------------------------

            saliency_map = calculate_saliency_map(
                image
            )

            # Original proposal ordering is preserved
            # through proposal_id from V11.0.
            ordered_df = image_df.sort_values(
                "proposal_id"
            )

            candidates = [
                tuple(
                    int(row[key])
                    for key in ("x1", "y1", "x2", "y2")
                )
                for _, row in ordered_df.iterrows()
            ]

            baseline_start = time.perf_counter()

            baseline_boxes = select_diversity_aware(
                candidates,
                saliency_map,
                image.shape,
                TOP_K
            )

            baseline_time = (
                time.perf_counter()
                - baseline_start
            )

            baseline_metrics = calculate_metrics(
                baseline_boxes,
                gt
            )

            # -----------------------------------------
            # SAVE PER-IMAGE RESULTS
            # -----------------------------------------

            for method, metrics in [
                ("random_forest", rf_metrics),
                ("diversity_baseline", baseline_metrics)
            ]:

                results.append({
                    "fold": fold,
                    "image": filename,
                    "category": image_df["category"].iloc[0],
                    "method": method,
                    "best_iou": round(
                        metrics["best_iou"], 4
                    ),
                    "matched_030": metrics["matched_030"],
                    "matched_050": metrics["matched_050"],
                    "selection_time": (
                        prediction_time / len(test_images)
                        if method == "random_forest"
                        else baseline_time
                    ),
                })

            print(
                f"  {filename} | "
                f"RF={rf_metrics['best_iou']:.3f} | "
                f"Baseline={baseline_metrics['best_iou']:.3f}"
            )

    # =================================================
    # SAVE RESULTS
    # =================================================

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_CSV,
        index=False
    )

    summary_rows = []

    for method, subset in results_df.groupby(
        "method"
    ):

        summary_rows.append({
            "method": method,
            "images": len(subset),
            "matched_030": int(
                subset["matched_030"].sum()
            ),
            "matched_050": int(
                subset["matched_050"].sum()
            ),
            "recall_030": float(
                subset["matched_030"].mean()
            ),
            "recall_050": float(
                subset["matched_050"].mean()
            ),
            "average_best_iou": float(
                subset["best_iou"].mean()
            ),
            "average_selection_time": float(
                subset["selection_time"].mean()
            ),
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        SUMMARY_CSV,
        index=False
    )

    importance_df = pd.DataFrame(
        feature_importances
    )

    importance_summary = (
        importance_df
        .groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values(
            "importance",
            ascending=False
        )
    )

    importance_summary.to_csv(
        IMPORTANCE_CSV,
        index=False
    )

    summary = {
        "images": unique_images,
        "proposals": len(df),
        "features": FEATURE_COLUMNS,
        "folds": N_SPLITS,
        "results": summary_rows,
        "feature_importance": importance_summary.to_dict(
            orient="records"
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

    print("\n" + "=" * 85)
    print("V11.1 SUMMARY")
    print("=" * 85)

    print(
        f"{'Method':<24}"
        f"{'Recall@.30':>14}"
        f"{'Recall@.50':>14}"
        f"{'Avg IoU':>12}"
    )

    print("-" * 85)

    for row in summary_rows:

        print(
            f"{row['method']:<24}"
            f"{row['recall_030'] * 100:>13.1f}%"
            f"{row['recall_050'] * 100:>13.1f}%"
            f"{row['average_best_iou']:>12.3f}"
        )

    print("\nFEATURE IMPORTANCE")

    for _, row in importance_summary.iterrows():

        print(
            f"{row['feature']:<22}"
            f"{row['importance']:.4f}"
        )

    print("\nSaved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(SUMMARY_JSON)
    print(IMPORTANCE_CSV)

    print("\nV11.1 EVALUATION COMPLETE")


if __name__ == "__main__":
    main()