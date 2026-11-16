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

V114_CSV = Path(
    "runs/v11_learned_ranking/v114_results.csv"
)

OUTPUT_DIR = Path("runs/v11_learned_ranking")

RESULTS_CSV = OUTPUT_DIR / "v117_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v117_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v117_category_results.csv"
SUMMARY_JSON = OUTPUT_DIR / "v117_summary.json"

TOP_K = 5
N_SPLITS = 5
RANDOM_STATE = 42

BASELINE_POOL = 5
RF_POOL = 20

FEATURES = [
    "aspect_ratio",
    "center_x",
    "center_y",
    "saliency",
    "edge_density",
    "contrast",
]

CONFIGS = {
    "union_rf": (1.0, 0.0),
    "union_75_25": (0.75, 0.25),
    "union_50_50": (0.50, 0.50),
    "union_25_75": (0.25, 0.75),
}

DIVERSITY_WEIGHT = 0.15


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
# BOX IOU
# =====================================================

def box_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# =====================================================
# UNION AND RERANK
# =====================================================

def union_rerank(
    image_df,
    baseline_ids,
    rf_ids,
    rf_weight,
    baseline_weight,
):

    baseline_ids = [int(x) for x in baseline_ids[:BASELINE_POOL]]
    rf_ids = [int(x) for x in rf_ids[:RF_POOL]]

    candidate_ids = list(dict.fromkeys(
        baseline_ids + rf_ids
    ))

    lookup = image_df.set_index("proposal_id")

    candidate_df = lookup.loc[candidate_ids].copy()

    # RF probabilities are already between 0 and 1.
    candidate_df["rf_component"] = candidate_df["rf_score"]

    # Rank-based baseline component.
    baseline_score = {
        proposal_id: 1.0 - rank / BASELINE_POOL
        for rank, proposal_id in enumerate(baseline_ids)
    }

    candidate_df["baseline_component"] = [
        baseline_score.get(int(proposal_id), 0.0)
        for proposal_id in candidate_df.index
    ]

    candidate_df["combined_score"] = (
        rf_weight * candidate_df["rf_component"]
        + baseline_weight * candidate_df["baseline_component"]
    )

    selected = []

    while len(selected) < TOP_K:

        best_id = None
        best_score = float("-inf")

        for proposal_id, row in candidate_df.iterrows():

            proposal_id = int(proposal_id)

            if proposal_id in selected:
                continue

            box = (
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"]),
            )

            if selected:
                max_overlap = max(
                    box_iou(
                        box,
                        tuple(
                            lookup.loc[chosen][
                                ["x1", "y1", "x2", "y2"]
                            ].to_numpy(dtype=float)
                        )
                    )
                    for chosen in selected
                )
            else:
                max_overlap = 0.0

            score = (
                float(row["combined_score"])
                + DIVERSITY_WEIGHT * (1.0 - max_overlap)
            )

            if score > best_score:
                best_score = score
                best_id = proposal_id

        if best_id is None:
            raise RuntimeError(
                "Unable to select TOP_K proposals."
            )

        selected.append(best_id)

    return selected


# =====================================================
# MAIN
# =====================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_CSV)
    v114 = pd.read_csv(V114_CSV)

    if df["image"].nunique() != 20:
        raise ValueError("Expected 20 development images.")

    baseline_df = v114[
        v114["configuration"] == "baseline_only"
    ].copy()

    if baseline_df["image"].nunique() != 20:
        raise ValueError("Missing V11.4 baseline results.")

    baseline_lookup = {
        row["image"]: json.loads(row["selected_proposal_ids"])
        for _, row in baseline_df.iterrows()
    }

    groups = df["image"].to_numpy()
    labels = df["label_030"].to_numpy()

    folds = GroupKFold(
        n_splits=N_SPLITS
    ).split(df, labels, groups)

    results = []

    print("\nVISIONASSIST V11.7 UNION-AND-RERANK")
    print("=" * 85)

    for fold, (train_idx, test_idx) in enumerate(folds, 1):

        train_images = set(df.iloc[train_idx]["image"])
        test_images = set(df.iloc[test_idx]["image"])

        if not train_images.isdisjoint(test_images):
            raise RuntimeError("Image-level data leakage.")

        model = create_model()

        start = time.perf_counter()

        model.fit(
            df.iloc[train_idx][FEATURES],
            labels[train_idx]
        )

        training_time = time.perf_counter() - start

        positive_index = list(model.classes_).index(1)

        test_df = df.iloc[test_idx].copy()

        test_df["rf_score"] = model.predict_proba(
            test_df[FEATURES]
        )[:, positive_index]

        print(
            f"\nFold {fold} | "
            f"Training={training_time:.3f}s"
        )

        for filename, image_df in test_df.groupby("image"):

            baseline_ids = baseline_lookup[filename]

            rf_ids = (
                image_df.sort_values(
                    ["rf_score", "proposal_id"],
                    ascending=[False, True]
                )["proposal_id"].astype(int).tolist()
            )

            iou_lookup = dict(zip(
                image_df["proposal_id"].astype(int),
                image_df["iou"].astype(float)
            ))

            for name, (rf_weight, baseline_weight) in CONFIGS.items():

                selected = union_rerank(
                    image_df,
                    baseline_ids,
                    rf_ids,
                    rf_weight,
                    baseline_weight,
                )

                best_iou = max(
                    iou_lookup[proposal_id]
                    for proposal_id in selected
                )

                results.append({
                    "fold": fold,
                    "image": filename,
                    "category": image_df["category"].iloc[0],
                    "configuration": name,
                    "best_iou": best_iou,
                    "matched_030": int(best_iou >= 0.30),
                    "matched_050": int(best_iou >= 0.50),
                    "selected_proposal_ids": json.dumps(selected),
                })

            print(f"  {filename}: evaluated")

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_CSV, index=False)

    summary_rows = []

    for name, subset in results_df.groupby("configuration"):

        summary_rows.append({
            "configuration": name,
            "images": len(subset),
            "recall_030": float(subset["matched_030"].mean()),
            "recall_050": float(subset["matched_050"].mean()),
            "average_best_iou": float(subset["best_iou"].mean()),
        })

    # Include previous reference methods.
    for name in ["baseline_only", "hybrid_4_1"]:

        subset = v114[v114["configuration"] == name]

        summary_rows.append({
            "configuration": name,
            "images": len(subset),
            "recall_030": float(subset["matched_030"].mean()),
            "recall_050": float(subset["matched_050"].mean()),
            "average_best_iou": float(subset["best_iou"].mean()),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False)

    category_rows = []

    for (name, category), subset in results_df.groupby(
        ["configuration", "category"]
    ):

        category_rows.append({
            "configuration": name,
            "category": category,
            "images": len(subset),
            "matched_030": int(subset["matched_030"].sum()),
            "matched_050": int(subset["matched_050"].sum()),
            "average_best_iou": float(subset["best_iou"].mean()),
        })

    category_df = pd.DataFrame(category_rows)
    category_df.to_csv(CATEGORY_CSV, index=False)

    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump({
            "experiment": "V11.7 Union-and-Rerank",
            "top_k": TOP_K,
            "baseline_pool": BASELINE_POOL,
            "rf_pool": RF_POOL,
            "diversity_weight": DIVERSITY_WEIGHT,
            "results": summary_rows,
            "category_results": category_rows,
        }, file, indent=4)

    print("\n" + "=" * 85)
    print("V11.7 SUMMARY")
    print("=" * 85)

    print(
        f"{'Configuration':<22}"
        f"{'Recall@.30':>15}"
        f"{'Recall@.50':>15}"
        f"{'Avg IoU':>14}"
    )

    for row in summary_rows:
        print(
            f"{row['configuration']:<22}"
            f"{row['recall_030'] * 100:>14.1f}%"
            f"{row['recall_050'] * 100:>14.1f}%"
            f"{row['average_best_iou']:>14.3f}"
        )

    print("\nSaved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(SUMMARY_JSON)

    print("\nV11.7 EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
