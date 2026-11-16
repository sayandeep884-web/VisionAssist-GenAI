import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from prepare_v110_proposal_dataset import extract_features

from evaluate_v104_topk_selection import (
    generate_candidate_pool,
    calculate_saliency_map,
    calculate_iou,
    select_diversity_aware,
)

from evaluate_v114_hybrid_selection import (
    create_model,
    select_hybrid,
    FEATURES,
    TOP_K,
)


# =====================================================
# CONFIGURATION
# =====================================================

DEV_CSV = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

IMAGE_DIR = Path("datasets/v9_development/images")

GT_CSV = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v123_feature_ablation")

RESULTS_CSV = OUTPUT_DIR / "v123_feature_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v123_feature_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v123_feature_category.csv"
FOLD_CSV = OUTPUT_DIR / "v123_feature_folds.csv"

PREVIOUS_CV_CSV = Path(
    "runs/v123_dev_cv/v123_cv_results.csv"
)

N_SPLITS = 5
RANDOM_STATE = 42

RF6_FEATURES = list(FEATURES)

RF9_FEATURES = RF6_FEATURES + [
    "area_ratio",
    "width_ratio",
    "height_ratio",
]

METHODS = [
    "baseline_only",
    "rf_6",
    "rf_9",
    "hybrid_6",
    "hybrid_9",
]


# =====================================================
# DATA VALIDATION
# =====================================================

def validate_data(dev, gt):

    required_dev = set(RF9_FEATURES) | {
        "image",
        "label_030",
    }

    required_gt = {
        "image",
        "label",
        "x1",
        "y1",
        "x2",
        "y2",
    }

    if not required_dev.issubset(dev.columns):
        raise ValueError(
            f"Missing development columns: "
            f"{required_dev - set(dev.columns)}"
        )

    if not required_gt.issubset(gt.columns):
        raise ValueError(
            f"Missing annotation columns: "
            f"{required_gt - set(gt.columns)}"
        )

    if len(gt) != 20 or gt["image"].nunique() != 20:
        raise ValueError(
            "Expected 20 unique development images."
        )

    if set(dev["image"]) != set(gt["image"]):
        raise ValueError(
            "Feature CSV and annotations contain "
            "different image sets."
        )

    counts = gt["label"].value_counts()

    if len(counts) != 4 or not (counts == 5).all():
        raise ValueError(
            "Expected five images per category."
        )

    if TOP_K != 5:
        raise ValueError("Expected TOP_K=5.")

    if len(RF6_FEATURES) != 6:
        raise ValueError(
            "Original RF model must use six features."
        )

    if len(RF9_FEATURES) != 9:
        raise ValueError(
            "Experimental RF model must use nine features."
        )

    if not np.isfinite(
        dev[RF9_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Development features contain non-finite values."
        )

    print("Dataset verification passed.")
    print(f"Development images: {len(gt)}")
    print(f"Proposals: {len(dev)}")
    print(f"RF-6 features: {len(RF6_FEATURES)}")
    print(f"RF-9 features: {len(RF9_FEATURES)}")


# =====================================================
# TRAIN RF MODELS
# =====================================================

def train_models(train_dev):

    labels = train_dev["label_030"].astype(int)

    models = {}

    for name, features in [
        ("rf_6", RF6_FEATURES),
        ("rf_9", RF9_FEATURES),
    ]:

        model = create_model()

        model.fit(
            train_dev[features],
            labels
        )

        if 1 not in model.classes_:
            raise RuntimeError(
                f"No positive training labels for {name}."
            )

        positive_index = list(
            model.classes_
        ).index(1)

        models[name] = (
            model,
            features,
            positive_index
        )

    return models


# =====================================================
# GENERATE CANDIDATES AND FEATURES
# =====================================================

def prepare_image(image):

    candidates = generate_candidate_pool(image)

    if len(candidates) < TOP_K:
        raise RuntimeError(
            "Insufficient candidate proposals."
        )

    saliency_map = calculate_saliency_map(image)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edge_map = cv2.Canny(
        blurred,
        50,
        150
    )

    rows = []

    for proposal_id, box in enumerate(candidates):

        features = extract_features(
            box,
            image.shape,
            saliency_map,
            edge_map,
            gray
        )

        rows.append({
            "proposal_id": proposal_id,
            **features,
        })

    proposal_df = pd.DataFrame(rows)

    baseline_boxes = select_diversity_aware(
        candidates,
        saliency_map,
        image.shape,
        len(candidates)
    )

    box_to_id = {
        tuple(map(int, box)): proposal_id
        for proposal_id, box in enumerate(candidates)
    }

    baseline_ranking = [
        box_to_id[tuple(map(int, box))]
        for box in baseline_boxes
    ]

    return (
        candidates,
        proposal_df,
        baseline_ranking,
    )


# =====================================================
# RF RANKING
# =====================================================

def get_rf_ranking(
    proposal_df,
    model,
    features,
    positive_index
):

    probabilities = model.predict_proba(
        proposal_df[features]
    )[:, positive_index]

    ranking_df = proposal_df[
        ["proposal_id"]
    ].copy()

    ranking_df["rf_score"] = probabilities

    return (
        ranking_df.sort_values(
            ["rf_score", "proposal_id"],
            ascending=[False, True],
            kind="stable"
        )["proposal_id"]
        .astype(int)
        .tolist()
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
    models
):

    start = time.perf_counter()

    (
        candidates,
        proposal_df,
        baseline_ranking
    ) = prepare_image(image)

    rf_rankings = {}

    for name, (
        model,
        features,
        positive_index
    ) in models.items():

        rf_rankings[name] = get_rf_ranking(
            proposal_df,
            model,
            features,
            positive_index
        )

    selections = {
        "baseline_only": baseline_ranking[:TOP_K],

        "rf_6": rf_rankings["rf_6"][:TOP_K],

        "rf_9": rf_rankings["rf_9"][:TOP_K],

        "hybrid_6": select_hybrid(
            baseline_ranking,
            rf_rankings["rf_6"],
            4,
            1,
            top_k=TOP_K
        ),

        "hybrid_9": select_hybrid(
            baseline_ranking,
            rf_rankings["rf_9"],
            4,
            1,
            top_k=TOP_K
        ),
    }

    rows = []

    for method, selected_ids in selections.items():

        if len(selected_ids) != TOP_K:
            raise RuntimeError(
                f"Invalid selection count: {method}"
            )

        best_iou = max(
            calculate_iou(
                candidates[proposal_id],
                gt_box
            )
            for proposal_id in selected_ids
        )

        rows.append({
            "fold": fold,
            "image": filename,
            "category": category,
            "method": method,
            "best_iou": float(best_iou),
            "matched_030": int(best_iou >= 0.30),
            "matched_050": int(best_iou >= 0.50),
            "selected_proposal_ids": json.dumps(
                selected_ids
            ),
        })

    elapsed = time.perf_counter() - start

    for row in rows:
        row["shared_processing_time"] = elapsed

    return rows


# =====================================================
# REPRODUCIBILITY CHECK
# =====================================================

def verify_previous_cv(results_df):

    if not PREVIOUS_CV_CSV.exists():
        raise FileNotFoundError(
            PREVIOUS_CV_CSV
        )

    previous = pd.read_csv(
        PREVIOUS_CV_CSV
    )

    mapping = {
        "baseline_only": "baseline_only",
        "rf_6": "rf_only",
        "hybrid_6": "hybrid_4_1",
    }

    for new_method, old_method in mapping.items():

        new = results_df[
            results_df["method"] == new_method
        ][["image", "fold", "best_iou"]]

        old = previous[
            previous["configuration"] == old_method
        ][["image", "fold", "best_iou"]]

        merged = new.merge(
            old,
            on=["image", "fold"],
            suffixes=("_new", "_old"),
            validate="one_to_one"
        )

        if len(merged) != 20:
            raise RuntimeError(
                f"Comparison incomplete: {new_method}"
            )

        if not np.allclose(
            merged["best_iou_new"],
            merged["best_iou_old"],
            rtol=0,
            atol=1e-9
        ):
            raise RuntimeError(
                f"Reproducibility failed: {new_method}"
            )

        print(
            f"Reproduced original CV: {new_method}"
        )


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 60)
    print("VISIONASSIST V12.3 FEATURE ABLATION")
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
        random_state=RANDOM_STATE
    )

    all_results = []

    total_start = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(
            gt["image"],
            gt["label"]
        ),
        start=1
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

        models = train_models(train_dev)

        print(f"\nFold {fold}/{N_SPLITS}")

        for _, annotation in val_gt.iterrows():

            filename = annotation["image"]

            image_path = IMAGE_DIR / filename

            image = cv2.imread(
                str(image_path)
            )

            if image is None:
                raise FileNotFoundError(
                    image_path
                )

            gt_box = tuple(
                int(float(annotation[key]))
                for key in (
                    "x1", "y1", "x2", "y2"
                )
            )

            rows = evaluate_image(
                image,
                filename,
                annotation["label"],
                gt_box,
                fold,
                models
            )

            all_results.extend(rows)

            print(
                f"  {filename} | "
                f"5 methods evaluated"
            )

    results_df = pd.DataFrame(
        all_results
    )

    if len(results_df) != 100:
        raise RuntimeError(
            "Expected 100 result rows."
        )

    verify_previous_cv(results_df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        RESULTS_CSV,
        index=False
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
        index=False
    )

    category_summary = (
        results_df.groupby(
            ["method", "category"]
        )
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
        index=False
    )

    fold_summary = (
        results_df.groupby(
            ["fold", "method"]
        )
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
        index=False
    )

    elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 60)
    print("V12.3 FEATURE ABLATION COMPLETE")
    print("=" * 60)

    print(
        f"\nTotal runtime: {elapsed:.2f}s"
    )

    print("\nOVERALL RESULTS")
    print(summary.to_string(index=False))

    print("\nCATEGORY RESULTS")
    print(category_summary.to_string(index=False))

    print("\nFOLD RESULTS")
    print(fold_summary.to_string(index=False))

    print("\nSaved files:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(FOLD_CSV)


if __name__ == "__main__":
    main()
