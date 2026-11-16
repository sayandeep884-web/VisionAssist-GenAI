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

OUTPUT_DIR = Path("runs/v124_allocation_ablation")

RESULTS_CSV = OUTPUT_DIR / "v124_allocation_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v124_allocation_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v124_allocation_category.csv"
FOLD_CSV = OUTPUT_DIR / "v124_allocation_folds.csv"

PREVIOUS_CV_CSV = Path(
    "runs/v123_feature_ablation/v123_feature_results.csv"
)

N_SPLITS = 5
RANDOM_STATE = 42

RF9_FEATURES = list(FEATURES) + [
    "area_ratio",
    "width_ratio",
    "height_ratio",
]

METHODS = [
    "baseline_5_0",
    "hybrid_4_1",
    "hybrid_3_2",
    "hybrid_2_3",
    "rf_0_5",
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
            "Missing development columns: "
            f"{required_dev - set(dev.columns)}"
        )

    if not required_gt.issubset(gt.columns):
        raise ValueError(
            "Missing annotation columns: "
            f"{required_gt - set(gt.columns)}"
        )

    if len(gt) != 20 or gt["image"].nunique() != 20:
        raise ValueError(
            "Expected exactly 20 unique development images."
        )

    if dev["image"].nunique() != 20:
        raise ValueError(
            "Expected 20 images in the proposal feature CSV."
        )

    if set(dev["image"]) != set(gt["image"]):
        raise ValueError(
            "Development feature images and annotations differ."
        )

    category_counts = gt["label"].value_counts()

    if len(category_counts) != 4:
        raise ValueError(
            "Expected four development categories."
        )

    if not (category_counts == 5).all():
        raise ValueError(
            "Expected five images per category."
        )

    if TOP_K != 5:
        raise ValueError(
            "Expected TOP_K=5."
        )

    if len(RF9_FEATURES) != 9:
        raise ValueError(
            "RF-9 must contain exactly nine features."
        )

    if len(set(RF9_FEATURES)) != 9:
        raise ValueError(
            "RF-9 contains duplicate feature names."
        )

    if not np.isfinite(
        dev[RF9_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Development features contain non-finite values."
        )

    if not dev["label_030"].isin([0, 1]).all():
        raise ValueError(
            "Training labels must be binary."
        )

    print("Dataset verification passed.")
    print(f"Development images: {len(gt)}")
    print(f"Proposals: {len(dev)}")
    print(f"RF-9 features: {len(RF9_FEATURES)}")
    print(f"Allocation strategies: {len(METHODS)}")


# =====================================================
# TRAIN RF-9
# =====================================================

def train_rf9(train_dev):

    labels = train_dev["label_030"].astype(int)

    model = create_model()

    model.fit(
        train_dev[RF9_FEATURES],
        labels
    )

    if 1 not in model.classes_:
        raise RuntimeError(
            "No positive training proposals."
        )

    positive_index = list(
        model.classes_
    ).index(1)

    return model, positive_index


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

    if len(set(baseline_ranking)) < TOP_K:
        raise RuntimeError(
            "Insufficient unique baseline proposals."
        )

    return (
        candidates,
        proposal_df,
        baseline_ranking,
    )


# =====================================================
# RF-9 RANKING
# =====================================================

def get_rf9_ranking(
    proposal_df,
    model,
    positive_index
):

    probabilities = model.predict_proba(
        proposal_df[RF9_FEATURES]
    )[:, positive_index]

    ranking_df = proposal_df[
        ["proposal_id"]
    ].copy()

    ranking_df["rf_score"] = probabilities

    ranking = (
        ranking_df.sort_values(
            ["rf_score", "proposal_id"],
            ascending=[False, True],
            kind="stable"
        )["proposal_id"]
        .astype(int)
        .tolist()
    )

    return ranking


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
    positive_index
):

    start = time.perf_counter()

    (
        candidates,
        proposal_df,
        baseline_ranking
    ) = prepare_image(image)

    rf_ranking = get_rf9_ranking(
        proposal_df,
        model,
        positive_index
    )

    allocations = {
        "baseline_5_0": (5, 0),
        "hybrid_4_1": (4, 1),
        "hybrid_3_2": (3, 2),
        "hybrid_2_3": (2, 3),
        "rf_0_5": (0, 5),
    }

    rows = []

    for method, (
        baseline_count,
        rf_count
    ) in allocations.items():

        selected_ids = select_hybrid(
            baseline_ranking,
            rf_ranking,
            baseline_count,
            rf_count,
            top_k=TOP_K
        )

        if len(selected_ids) != TOP_K:
            raise RuntimeError(
                f"Invalid proposal count: {method}"
            )

        if len(set(selected_ids)) != TOP_K:
            raise RuntimeError(
                f"Duplicate selected proposals: {method}"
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

    comparisons = [
        ("baseline_5_0", "baseline_only"),
        ("hybrid_4_1", "hybrid_9"),
        ("rf_0_5", "rf_9"),
    ]

    for new_method, old_method in comparisons:

        new_rows = results_df[
            results_df["method"] == new_method
        ][["image", "fold", "best_iou"]]

        old_rows = previous[
            previous["method"] == old_method
        ][["image", "fold", "best_iou"]]

        merged = new_rows.merge(
            old_rows,
            on=["image", "fold"],
            suffixes=("_new", "_old"),
            validate="one_to_one"
        )

        if len(merged) != 20:
            raise RuntimeError(
                "Reproducibility comparison incomplete: "
                f"{new_method}"
            )

        if not np.allclose(
            merged["best_iou_new"],
            merged["best_iou_old"],
            rtol=0,
            atol=1e-9
        ):
            raise RuntimeError(
                "V12.4 reproducibility failed: "
                f"{new_method}"
            )

        print(
            f"Reproduced V12.3: {new_method}"
        )


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 60)
    print("VISIONASSIST V12.4 ALLOCATION ABLATION")
    print("=" * 60)

    if not DEV_CSV.exists():
        raise FileNotFoundError(DEV_CSV)

    if not GT_CSV.exists():
        raise FileNotFoundError(GT_CSV)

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

        if len(train_images) != 16 or len(val_images) != 4:
            raise RuntimeError(
                "Expected 16 training and 4 validation images."
            )

        train_dev = dev[
            dev["image"].isin(train_images)
        ].copy()

        if train_dev["image"].nunique() != 16:
            raise RuntimeError(
                "Incomplete training proposal dataset."
            )

        training_start = time.perf_counter()

        model, positive_index = train_rf9(
            train_dev
        )

        training_time = (
            time.perf_counter() - training_start
        )

        print(f"\nFold {fold}/{N_SPLITS}")
        print("Training images: 16")
        print("Validation images: 4")
        print(
            f"RF-9 training time: {training_time:.3f}s"
        )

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

            image_results = evaluate_image(
                image=image,
                filename=filename,
                category=annotation["label"],
                gt_box=gt_box,
                fold=fold,
                model=model,
                positive_index=positive_index
            )

            all_results.extend(
                image_results
            )

            print(
                f"  {filename} | "
                f"{annotation['label']} | "
                f"5 methods evaluated"
            )

    # =================================================
    # VERIFY RESULTS
    # =================================================

    results_df = pd.DataFrame(
        all_results
    )

    expected_rows = (
        20 * len(METHODS)
    )

    if len(results_df) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} result rows."
        )

    for method in METHODS:

        method_df = results_df[
            results_df["method"] == method
        ]

        if len(method_df) != 20:
            raise RuntimeError(
                f"Incomplete evaluation: {method}"
            )

        if method_df["image"].nunique() != 20:
            raise RuntimeError(
                f"Duplicate or missing images: {method}"
            )

    verify_previous_cv(
        results_df
    )

    # =================================================
    # SAVE RESULTS
    # =================================================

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

    elapsed = (
        time.perf_counter() - total_start
    )

    # =================================================
    # FINAL OUTPUT
    # =================================================

    print("\n" + "=" * 60)
    print("V12.4 ALLOCATION ABLATION COMPLETE")
    print("=" * 60)

    print(
        f"\nTotal runtime: {elapsed:.2f}s"
    )

    print("\nOVERALL RESULTS")
    print(
        summary.to_string(index=False)
    )

    print("\nCATEGORY RESULTS")
    print(
        category_summary.to_string(index=False)
    )

    print("\nFOLD RESULTS")
    print(
        fold_summary.to_string(index=False)
    )

    print("\nSaved files:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(FOLD_CSV)


if __name__ == "__main__":
    main()
