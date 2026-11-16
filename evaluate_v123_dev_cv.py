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

OUTPUT_DIR = Path("runs/v123_dev_cv")

RESULTS_CSV = OUTPUT_DIR / "v123_cv_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v123_cv_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v123_cv_category_results.csv"
FOLD_CSV = OUTPUT_DIR / "v123_cv_fold_results.csv"
SPLITS_CSV = OUTPUT_DIR / "v123_cv_splits.csv"

N_SPLITS = 5
RANDOM_STATE = 42

CONFIGURATIONS = {
    "baseline_only": (5, 0),
    "rf_only": (0, 5),
    "hybrid_4_1": (4, 1),
}


# =====================================================
# DATA VALIDATION
# =====================================================

def validate_data(dev, gt):

    required_gt = {
        "image", "label", "x1", "y1", "x2", "y2"
    }

    required_dev = set(FEATURES) | {
        "image", "label_030"
    }

    if not required_gt.issubset(gt.columns):
        raise ValueError(
            f"Missing annotation columns: "
            f"{required_gt - set(gt.columns)}"
        )

    if not required_dev.issubset(dev.columns):
        raise ValueError(
            f"Missing feature columns: "
            f"{required_dev - set(dev.columns)}"
        )

    if TOP_K != 5:
        raise ValueError("Expected TOP_K=5.")

    if len(gt) != 20 or gt["image"].nunique() != 20:
        raise ValueError(
            "Expected exactly 20 annotated development images."
        )

    if dev["image"].nunique() != 20:
        raise ValueError(
            "Expected 20 images in feature CSV."
        )

    if set(gt["image"]) != set(dev["image"]):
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

    if dev[FEATURES].isna().any().any():
        raise ValueError(
            "Feature CSV contains missing feature values."
        )

    if not np.isfinite(
        dev[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Feature CSV contains non-finite values."
        )

    print("Development dataset verified.")
    print("Images: 20")
    print(f"Proposals: {len(dev)}")
    print("Categories: 4")
    print("Cross-validation folds: 5")


# =====================================================
# GENERATE PROPOSAL RANKINGS
# =====================================================

def generate_rankings(image, model, positive_index):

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

    feature_rows = []

    for proposal_id, box in enumerate(candidates):

        features = extract_features(
            box,
            image.shape,
            saliency_map,
            edge_map,
            gray
        )

        feature_rows.append({
            "proposal_id": proposal_id,
            **features
        })

    proposal_df = pd.DataFrame(feature_rows)

    probabilities = model.predict_proba(
        proposal_df[FEATURES]
    )[:, positive_index]

    proposal_df["rf_score"] = probabilities

    rf_ranking = (
        proposal_df.sort_values(
            ["rf_score", "proposal_id"],
            ascending=[False, True],
            kind="stable"
        )["proposal_id"]
        .astype(int)
        .tolist()
    )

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
            "Baseline ranking contains insufficient unique proposals."
        )

    return candidates, baseline_ranking, rf_ranking


# =====================================================
# EVALUATE ONE IMAGE
# =====================================================

def evaluate_image(
    image,
    gt_box,
    filename,
    category,
    fold,
    model,
    positive_index
):

    start = time.perf_counter()

    (
        candidates,
        baseline_ranking,
        rf_ranking
    ) = generate_rankings(
        image,
        model,
        positive_index
    )

    results = []

    for method, (
        baseline_count,
        rf_count
    ) in CONFIGURATIONS.items():

        selected_ids = select_hybrid(
            baseline_ranking,
            rf_ranking,
            baseline_count,
            rf_count,
            top_k=TOP_K
        )

        selected_boxes = [
            candidates[proposal_id]
            for proposal_id in selected_ids
        ]

        best_iou = max(
            calculate_iou(box, gt_box)
            for box in selected_boxes
        )

        results.append({
            "fold": fold,
            "image": filename,
            "category": category,
            "configuration": method,
            "best_iou": float(best_iou),
            "matched_030": int(best_iou >= 0.30),
            "matched_050": int(best_iou >= 0.50),
            "selected_proposal_ids": json.dumps(
                selected_ids
            ),
        })

    elapsed = time.perf_counter() - start

    for result in results:
        result["shared_processing_time"] = elapsed

    return results


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 60)
    print("VISIONASSIST V12.3 DEVELOPMENT CROSS-VALIDATION")
    print("=" * 60)

    if not DEV_CSV.exists():
        raise FileNotFoundError(DEV_CSV)

    if not GT_CSV.exists():
        raise FileNotFoundError(GT_CSV)

    dev = pd.read_csv(DEV_CSV)
    gt = pd.read_csv(GT_CSV)

    validate_data(dev, gt)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    gt = gt.sort_values("image").reset_index(drop=True)

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    all_results = []
    split_records = []

    total_start = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(gt["image"], gt["label"]),
        start=1
    ):

        train_images = set(
            gt.iloc[train_idx]["image"]
        )

        val_annotations = gt.iloc[val_idx]

        val_images = set(
            val_annotations["image"]
        )

        if train_images & val_images:
            raise RuntimeError(
                "Training/validation image leakage."
            )

        if len(train_images) != 16 or len(val_images) != 4:
            raise RuntimeError(
                "Incorrect fold image counts."
            )

        for filename in train_images:
            split_records.append({
                "fold": fold,
                "image": filename,
                "split": "train"
            })

        for filename in val_images:
            split_records.append({
                "fold": fold,
                "image": filename,
                "split": "validation"
            })

        train_dev = dev[
            dev["image"].isin(train_images)
        ].copy()

        if train_dev["image"].nunique() != 16:
            raise RuntimeError(
                "Training feature dataset is incomplete."
            )

        model = create_model()

        training_labels = train_dev[
            "label_030"
        ].astype(int)

        model.fit(
            train_dev[FEATURES],
            training_labels
        )

        if 1 not in model.classes_:
            raise RuntimeError(
                "No positive training proposals."
            )

        positive_index = list(
            model.classes_
        ).index(1)

        print(f"\nFold {fold}/{N_SPLITS}")
        print("Training images: 16")
        print("Validation images: 4")

        for _, annotation in val_annotations.iterrows():

            filename = annotation["image"]

            image_path = IMAGE_DIR / filename

            image = cv2.imread(str(image_path))

            if image is None:
                raise FileNotFoundError(image_path)

            gt_box = tuple(
                int(float(annotation[key]))
                for key in ("x1", "y1", "x2", "y2")
            )

            image_results = evaluate_image(
                image=image,
                gt_box=gt_box,
                filename=filename,
                category=annotation["label"],
                fold=fold,
                model=model,
                positive_index=positive_index
            )

            all_results.extend(image_results)

            print(
                f"  {filename} | "
                f"{annotation['label']} | "
                f"3 methods evaluated"
            )

    # ---------------------------------------------
    # VERIFY RESULTS
    # ---------------------------------------------

    results_df = pd.DataFrame(all_results)

    if len(results_df) != 60:
        raise RuntimeError(
            "Expected 60 evaluation rows "
            "(20 images x 3 methods)."
        )

    for method in CONFIGURATIONS:

        method_df = results_df[
            results_df["configuration"] == method
        ]

        if method_df["image"].nunique() != 20:
            raise RuntimeError(
                f"Incomplete evaluation: {method}"
            )

    # ---------------------------------------------
    # SAVE RESULTS
    # ---------------------------------------------

    results_df.to_csv(
        RESULTS_CSV,
        index=False
    )

    pd.DataFrame(split_records).sort_values(
        ["fold", "split", "image"]
    ).to_csv(
        SPLITS_CSV,
        index=False
    )

    summary = (
        results_df.groupby("configuration")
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
            ["configuration", "category"]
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
            ["fold", "configuration"]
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

    total_time = time.perf_counter() - total_start

    # ---------------------------------------------
    # FINAL OUTPUT
    # ---------------------------------------------

    print("\n" + "=" * 60)
    print("V12.3 DEVELOPMENT CROSS-VALIDATION COMPLETE")
    print("=" * 60)

    print(f"\nTotal runtime: {total_time:.2f}s")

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
    print(SPLITS_CSV)


if __name__ == "__main__":
    main()