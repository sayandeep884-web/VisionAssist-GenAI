import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold


# =====================================================
# CONFIGURATION
# =====================================================

DATASET_CSV = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

OUTPUT_DIR = Path("runs/v11_learned_ranking")

RESULTS_CSV = OUTPUT_DIR / "v112_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v112_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "v112_summary.json"
CATEGORY_CSV = OUTPUT_DIR / "v112_category_results.csv"

TOP_K = 5
N_SPLITS = 5
RANDOM_STATE = 42

FEATURE_SETS = {
    "all_features": [
        "area_ratio",
        "aspect_ratio",
        "center_x",
        "center_y",
        "width_ratio",
        "height_ratio",
        "saliency",
        "edge_density",
        "contrast",
    ],
    "geometry_only": [
        "area_ratio",
        "aspect_ratio",
        "center_x",
        "center_y",
        "width_ratio",
        "height_ratio",
    ],
    "visual_only": [
        "saliency",
        "edge_density",
        "contrast",
    ],
    "no_area_features": [
        "aspect_ratio",
        "center_x",
        "center_y",
        "saliency",
        "edge_density",
        "contrast",
    ],
    "compact_features": [
        "area_ratio",
        "center_x",
        "center_y",
        "saliency",
        "edge_density",
    ],
}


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
        n_jobs=-1,
    )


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

    required_columns = {
        "image",
        "category",
        "proposal_id",
        "iou",
        "label_030",
    }

    for columns in FEATURE_SETS.values():
        required_columns.update(columns)

    missing = sorted(
        required_columns - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    if df["image"].nunique() != 20:
        raise ValueError(
            "Expected 20 unique development images."
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    groups = df["image"].to_numpy()
    labels = df["label_030"].to_numpy()

    splitter = GroupKFold(
        n_splits=N_SPLITS
    )

    # Reuse exactly the same folds for all feature sets.
    folds = list(
        splitter.split(
            df,
            labels,
            groups
        )
    )

    results = []

    print("\nVISIONASSIST V11.2 FEATURE ABLATION")
    print("=" * 85)

    print("Images:", df["image"].nunique())
    print("Proposals:", len(df))
    print("Feature configurations:", len(FEATURE_SETS))
    print("Cross-validation folds:", N_SPLITS)

    for configuration, features in FEATURE_SETS.items():

        print("\n" + "-" * 85)
        print("Configuration:", configuration)
        print("Features:", len(features))
        print("-" * 85)

        X = df[features]

        for fold, (train_idx, test_idx) in enumerate(
            folds,
            start=1
        ):

            train_images = set(
                df.iloc[train_idx]["image"]
            )

            test_images = set(
                df.iloc[test_idx]["image"]
            )

            if not train_images.isdisjoint(test_images):
                raise RuntimeError(
                    "Image-level data leakage detected."
                )

            X_train = X.iloc[train_idx]
            y_train = labels[train_idx]
            X_test = X.iloc[test_idx]

            model = create_model()

            training_start = time.perf_counter()

            model.fit(
                X_train,
                y_train
            )

            training_time = (
                time.perf_counter()
                - training_start
            )

            if 1 not in model.classes_:
                raise RuntimeError(
                    f"No positive training labels in fold {fold}."
                )

            positive_index = list(
                model.classes_
            ).index(1)

            prediction_start = time.perf_counter()

            probabilities = model.predict_proba(
                X_test
            )[:, positive_index]

            prediction_time = (
                time.perf_counter()
                - prediction_start
            )

            test_df = df.iloc[
                test_idx
            ].copy()

            test_df["score"] = probabilities

            print(
                f"\nFold {fold} | "
                f"Training={training_time:.3f}s | "
                f"Prediction={prediction_time:.3f}s"
            )

            for filename, image_df in test_df.groupby(
                "image",
                sort=True
            ):

                ranked = image_df.sort_values(
                    ["score", "proposal_id"],
                    ascending=[False, True],
                    kind="stable"
                )

                selected = ranked.head(TOP_K)

                # Ground-truth IoU is used only here,
                # after prediction, for evaluation.
                best_iou = float(
                    selected["iou"].max()
                )

                results.append({
                    "configuration": configuration,
                    "fold": fold,
                    "image": filename,
                    "category": image_df["category"].iloc[0],
                    "best_iou": best_iou,
                    "matched_030": int(
                        best_iou >= 0.30
                    ),
                    "matched_050": int(
                        best_iou >= 0.50
                    ),
                    "selected_proposal_ids": json.dumps(
                        selected["proposal_id"].astype(int).tolist()
                    ),
                })

                print(
                    f"  {filename} | "
                    f"BestIoU={best_iou:.3f} | "
                    f"Match@.30={int(best_iou >= 0.30)}"
                )

    # =================================================
    # SAVE PER-IMAGE RESULTS
    # =================================================

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_CSV,
        index=False
    )

    # =================================================
    # OVERALL SUMMARY
    # =================================================

    summary_rows = []

    for configuration in FEATURE_SETS:

        subset = results_df[
            results_df["configuration"] == configuration
        ]

        summary_rows.append({
            "configuration": configuration,
            "features": len(
                FEATURE_SETS[configuration]
            ),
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
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        SUMMARY_CSV,
        index=False
    )

    # =================================================
    # CATEGORY-WISE RESULTS
    # =================================================

    category_rows = []

    for (configuration, category), subset in (
        results_df.groupby(
            ["configuration", "category"],
            sort=True
        )
    ):

        category_rows.append({
            "configuration": configuration,
            "category": category,
            "images": len(subset),
            "matched_030": int(
                subset["matched_030"].sum()
            ),
            "matched_050": int(
                subset["matched_050"].sum()
            ),
            "average_best_iou": float(
                subset["best_iou"].mean()
            ),
        })

    category_df = pd.DataFrame(
        category_rows
    )

    category_df.to_csv(
        CATEGORY_CSV,
        index=False
    )

    summary = {
        "experiment": "V11.2 Feature Ablation",
        "total_images": int(
            df["image"].nunique()
        ),
        "total_proposals": len(df),
        "top_k": TOP_K,
        "folds": N_SPLITS,
        "feature_sets": FEATURE_SETS,
        "results": summary_rows,
        "category_results": category_rows,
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
    print("V11.2 FEATURE ABLATION SUMMARY")
    print("=" * 85)

    print(
        f"{'Configuration':<23}"
        f"{'Features':>10}"
        f"{'Recall@.30':>14}"
        f"{'Recall@.50':>14}"
        f"{'Avg IoU':>12}"
    )

    print("-" * 85)

    for row in summary_rows:

        print(
            f"{row['configuration']:<23}"
            f"{row['features']:>10}"
            f"{row['recall_030'] * 100:>13.1f}%"
            f"{row['recall_050'] * 100:>13.1f}%"
            f"{row['average_best_iou']:>12.3f}"
        )

    print("\nCATEGORY-WISE RECALL @ IoU 0.30")

    for configuration in FEATURE_SETS:

        print(f"\n{configuration}")

        subset = category_df[
            category_df["configuration"] == configuration
        ]

        for _, row in subset.iterrows():

            print(
                f"  {row['category']:<20}"
                f"{int(row['matched_030'])}/"
                f"{int(row['images'])}"
            )

    print("\nFiles saved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(SUMMARY_JSON)
    print(CATEGORY_CSV)

    print("\nV11.2 EVALUATION COMPLETE")


if __name__ == "__main__":
    main()