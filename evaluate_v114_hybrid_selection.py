import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from evaluate_v104_topk_selection import (
    generate_candidate_pool,
    calculate_saliency_map,
    select_diversity_aware,
)


# =====================================================
# CONFIGURATION
# =====================================================

DATASET_CSV = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

IMAGE_DIR = Path("datasets/v9_development/images")

OUTPUT_DIR = Path("runs/v11_learned_ranking")

RESULTS_CSV = OUTPUT_DIR / "v114_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v114_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v114_category_results.csv"
SUMMARY_JSON = OUTPUT_DIR / "v114_summary.json"

TOP_K = 5
N_SPLITS = 5
RANDOM_STATE = 42

FEATURES = [
    "aspect_ratio",
    "center_x",
    "center_y",
    "saliency",
    "edge_density",
    "contrast",
]

HYBRID_CONFIGS = {
    "baseline_only": (5, 0),
    "rf_only": (0, 5),
    "hybrid_4_1": (4, 1),
    "hybrid_3_2": (3, 2),
    "hybrid_2_3": (2, 3),
    "hybrid_1_4": (1, 4),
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
# BASELINE RANKING
# =====================================================

def get_baseline_ranking(image, proposal_df):

    candidates = generate_candidate_pool(image)

    if len(candidates) != len(proposal_df):
        raise ValueError(
            "Candidate pool does not match V11.0 dataset. "
            f"Generated={len(candidates)}, "
            f"Saved={len(proposal_df)}"
        )

    # Ensure proposal IDs still correspond to the
    # exact bounding boxes generated in V11.0.
    ordered_df = proposal_df.sort_values("proposal_id")

    for proposal_id, (_, row) in enumerate(
        ordered_df.iterrows()
    ):
        expected = tuple(
            int(row[col])
            for col in ["x1", "y1", "x2", "y2"]
        )

        actual = tuple(
            int(value)
            for value in candidates[proposal_id]
        )

        if expected != actual:
            raise ValueError(
                f"Proposal mismatch at ID {proposal_id}: "
                f"{expected} != {actual}"
            )

    saliency_map = calculate_saliency_map(image)

    # Generate a full greedy ranking.
    selected = select_diversity_aware(
        candidates,
        saliency_map,
        image.shape,
        len(candidates)
    )

    # Map boxes back to proposal IDs.
    box_to_id = {
        tuple(map(int, box)): index
        for index, box in enumerate(candidates)
    }

    ranking = []

    for box in selected:
        key = tuple(map(int, box))
        ranking.append(box_to_id[key])

    return ranking


# =====================================================
# HYBRID SELECTION
# =====================================================

def select_hybrid(
    baseline_ranking,
    rf_ranking,
    baseline_count,
    rf_count,
    top_k=TOP_K
):
    selected = []
    selected_set = set()

    def take_unique(ranking, count):
        added = 0

        for proposal_id in ranking:
            proposal_id = int(proposal_id)

            if proposal_id in selected_set:
                continue

            selected.append(proposal_id)
            selected_set.add(proposal_id)
            added += 1

            if added >= count:
                break

    # Preserve the requested allocation.
    if baseline_count > 0:
        take_unique(baseline_ranking, baseline_count)

    if rf_count > 0:
        take_unique(rf_ranking, rf_count)

    if len(selected) != top_k:
        raise RuntimeError(
            f"Expected {top_k} unique proposals, "
            f"found {len(selected)}"
        )

    return selected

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

    required = {
        "image",
        "category",
        "proposal_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "iou",
        "label_030",
        *FEATURES,
    }

    missing = sorted(required - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df["image"].nunique() != 20:
        raise ValueError(
            "Expected 20 development images."
        )

    groups = df["image"].to_numpy()
    labels = df["label_030"].to_numpy()

    folds = list(
        GroupKFold(n_splits=N_SPLITS).split(
            df,
            labels,
            groups
        )
    )

    # Cache baseline rankings once per image.
    baseline_cache = {}

    print("\nPreparing baseline rankings...")

    for filename, image_df in df.groupby(
        "image",
        sort=True
    ):

        image_path = IMAGE_DIR / filename

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        baseline_cache[filename] = get_baseline_ranking(
            image,
            image_df
        )

        print(
            f"  {filename}: "
            f"{len(baseline_cache[filename])} proposals"
        )

    results = []

    print("\nVISIONASSIST V11.4 HYBRID SELECTION")
    print("=" * 90)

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

        model = create_model()

        start = time.perf_counter()

        model.fit(
            df.iloc[train_idx][FEATURES],
            labels[train_idx]
        )

        training_time = time.perf_counter() - start

        if 1 not in model.classes_:
            raise RuntimeError(
                "Training fold has no positive labels."
            )

        positive_index = list(
            model.classes_
        ).index(1)

        test_df = df.iloc[test_idx].copy()

        test_df["rf_score"] = model.predict_proba(
            test_df[FEATURES]
        )[:, positive_index]

        print(
            f"\nFold {fold} | "
            f"Train={len(train_images)} images | "
            f"Test={len(test_images)} images | "
            f"Training={training_time:.3f}s"
        )

        for filename, image_df in test_df.groupby(
            "image",
            sort=True
        ):

            baseline_ranking = baseline_cache[filename]

            rf_ranking = (
                image_df.sort_values(
                    ["rf_score", "proposal_id"],
                    ascending=[False, True],
                    kind="stable"
                )["proposal_id"]
                .astype(int)
                .tolist()
            )

            iou_lookup = dict(
                zip(
                    image_df["proposal_id"].astype(int),
                    image_df["iou"].astype(float)
                )
            )

            for config_name, (
                baseline_count,
                rf_count
            ) in HYBRID_CONFIGS.items():

                selected_ids = select_hybrid(
                    baseline_ranking,
                    rf_ranking,
                    baseline_count,
                    rf_count
                )

                best_iou = max(
                    iou_lookup[proposal_id]
                    for proposal_id in selected_ids
                )

                results.append({
                    "fold": fold,
                    "image": filename,
                    "category": image_df["category"].iloc[0],
                    "configuration": config_name,
                    "baseline_count": baseline_count,
                    "rf_count": rf_count,
                    "best_iou": float(best_iou),
                    "matched_030": int(
                        best_iou >= 0.30
                    ),
                    "matched_050": int(
                        best_iou >= 0.50
                    ),
                    "selected_proposal_ids": json.dumps(
                        selected_ids
                    ),
                })

            print(
                f"  {filename}: "
                "all configurations evaluated"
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

    for config_name in HYBRID_CONFIGS:

        subset = results_df[
            results_df["configuration"] == config_name
        ]

        summary_rows.append({
            "configuration": config_name,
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

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        SUMMARY_CSV,
        index=False
    )

    # =================================================
    # CATEGORY RESULTS
    # =================================================

    category_rows = []

    for (
        configuration,
        category
    ), subset in results_df.groupby(
        ["configuration", "category"],
        sort=True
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

    category_df = pd.DataFrame(category_rows)

    category_df.to_csv(
        CATEGORY_CSV,
        index=False
    )

    summary = {
        "experiment": "V11.4 Hybrid Proposal Selection",
        "images": int(df["image"].nunique()),
        "proposals": len(df),
        "top_k": TOP_K,
        "folds": N_SPLITS,
        "configurations": HYBRID_CONFIGS,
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
    # PRINT RESULTS
    # =================================================

    print("\n" + "=" * 90)
    print("V11.4 SUMMARY")
    print("=" * 90)

    print(
        f"{'Configuration':<22}"
        f"{'Recall@.30':>15}"
        f"{'Recall@.50':>15}"
        f"{'Avg IoU':>14}"
    )

    print("-" * 90)

    for row in summary_rows:

        print(
            f"{row['configuration']:<22}"
            f"{row['recall_030'] * 100:>14.1f}%"
            f"{row['recall_050'] * 100:>14.1f}%"
            f"{row['average_best_iou']:>14.3f}"
        )

    print("\nCATEGORY-WISE RECALL @ IoU 0.30")

    for configuration in HYBRID_CONFIGS:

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

    print("\nSaved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(SUMMARY_JSON)

    print("\nV11.4 EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
