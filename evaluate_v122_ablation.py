import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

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

TEST_DIR = Path("datasets/v122_balanced_frozen")

IMAGE_DIR = TEST_DIR / "images"

GT_CSV = TEST_DIR / "annotations/ground_truth.csv"

OUTPUT_DIR = Path("runs/v122_ablation")

RESULTS_CSV = OUTPUT_DIR / "v122_ablation_results.csv"

SUMMARY_CSV = OUTPUT_DIR / "v122_ablation_summary.csv"

CATEGORY_CSV = (
    OUTPUT_DIR / "v122_ablation_category_results.csv"
)

ORIGINAL_RESULTS_CSV = Path(
    "runs/v122_independent/v122_original_results.csv"
)

CONFIGURATIONS = {
    "baseline_only": (5, 0),
    "rf_only": (0, 5),
    "hybrid_4_1": (4, 1),
}


# =====================================================
# VERIFY DATASET
# =====================================================

def verify_dataset(dev, gt_df):

    if dev["image"].nunique() != 20:
        raise ValueError(
            "Expected 20 development images."
        )

    if len(gt_df) != 60:
        raise ValueError(
            "Expected 60 test annotations."
        )

    if gt_df["image"].nunique() != 60:
        raise ValueError(
            "Expected 60 unique test images."
        )

    if TOP_K != 5:
        raise ValueError(
            "Original Hybrid 4:1 requires TOP_K=5."
        )

    required_dev = set(FEATURES) | {
        "image",
        "label_030",
    }

    missing_dev = required_dev - set(dev.columns)

    if missing_dev:
        raise ValueError(
            f"Missing development columns: {missing_dev}"
        )

    required_gt = {
        "image",
        "label",
        "x1",
        "y1",
        "x2",
        "y2",
    }

    missing_gt = required_gt - set(gt_df.columns)

    if missing_gt:
        raise ValueError(
            f"Missing annotation columns: {missing_gt}"
        )

    overlap = (
        set(dev["image"])
        & set(gt_df["image"])
    )

    if overlap:
        raise RuntimeError(
            f"Development/test filename overlap: {overlap}"
        )

    print("Dataset verification passed.")
    print("Development images: 20")
    print("Independent test images: 60")


# =====================================================
# TRAIN RANDOM FOREST
# =====================================================

def train_random_forest(dev):

    print("\nTraining Random Forest...")

    model = create_model()

    labels = dev["label_030"].astype(int)

    start = time.perf_counter()

    model.fit(
        dev[FEATURES],
        labels
    )

    training_time = time.perf_counter() - start

    if 1 not in model.classes_:
        raise RuntimeError(
            "No positive labels in development dataset."
        )

    positive_index = list(
        model.classes_
    ).index(1)

    print(
        f"Training completed in "
        f"{training_time:.3f}s"
    )

    return model, positive_index, training_time


# =====================================================
# GENERATE RANKINGS
# =====================================================

def generate_rankings(
    image,
    model,
    positive_index
):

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

    # ---------------------------------------------
    # EXTRACT ORIGINAL V11 FEATURES
    # ---------------------------------------------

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
            **features,
        })

    proposal_df = pd.DataFrame(feature_rows)

    # ---------------------------------------------
    # RANDOM FOREST RANKING
    # ---------------------------------------------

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

    # ---------------------------------------------
    # BASELINE RANKING
    # ---------------------------------------------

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
        baseline_ranking,
        rf_ranking,
    )


# =====================================================
# EVALUATE CONFIGURATIONS
# =====================================================

def evaluate_configurations(
    candidates,
    baseline_ranking,
    rf_ranking,
    gt_box,
    filename,
    category
):

    image_results = []

    for config_name, (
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

        image_results.append({
            "image": filename,
            "category": category,
            "configuration": config_name,
            "best_iou": float(best_iou),
            "matched_030": int(best_iou >= 0.30),
            "matched_050": int(best_iou >= 0.50),
            "selected_proposal_ids": json.dumps(
                selected_ids
            ),
        })

    return image_results


# =====================================================
# VERIFY ORIGINAL HYBRID RESULTS
# =====================================================

def verify_hybrid_results(results_df):

    if not ORIGINAL_RESULTS_CSV.exists():
        raise FileNotFoundError(
            ORIGINAL_RESULTS_CSV
        )

    original = pd.read_csv(
        ORIGINAL_RESULTS_CSV
    )

    hybrid = results_df[
        results_df["configuration"] == "hybrid_4_1"
    ].copy()

    if len(original) != 60 or len(hybrid) != 60:
        raise RuntimeError(
            "Expected 60 original and 60 hybrid results."
        )

    comparison = hybrid.merge(
        original[
            ["image", "best_iou"]
        ],
        on="image",
        suffixes=("_ablation", "_original"),
        validate="one_to_one"
    )

    if len(comparison) != 60:
        raise RuntimeError(
            "Hybrid comparison does not contain 60 images."
        )

    if not np.allclose(
        comparison["best_iou_ablation"],
        comparison["best_iou_original"],
        rtol=0,
        atol=1e-9
    ):
        mismatches = comparison[
            ~np.isclose(
                comparison["best_iou_ablation"],
                comparison["best_iou_original"],
                rtol=0,
                atol=1e-9
            )
        ]

        print("\nHYBRID MISMATCHES:")
        print(
            mismatches[
                [
                    "image",
                    "best_iou_ablation",
                    "best_iou_original",
                ]
            ].to_string(index=False)
        )

        raise RuntimeError(
            "Hybrid 4:1 results differ from "
            "the original independent evaluation."
        )

    print(
        "\nOriginal Hybrid 4:1 results "
        "reproduced successfully."
    )


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 60)
    print("VISIONASSIST V12.2 POST-TEST ABLATION")
    print("=" * 60)

    # ---------------------------------------------
    # LOAD DEVELOPMENT AND TEST DATA
    # ---------------------------------------------

    if not DEV_CSV.exists():
        raise FileNotFoundError(DEV_CSV)

    if not GT_CSV.exists():
        raise FileNotFoundError(GT_CSV)

    dev = pd.read_csv(DEV_CSV)

    gt_df = pd.read_csv(GT_CSV)

    verify_dataset(dev, gt_df)

    # ---------------------------------------------
    # TRAIN ON DEVELOPMENT DATA ONLY
    # ---------------------------------------------

    model, positive_index, training_time = (
        train_random_forest(dev)
    )

    results = []
    processing_times = []

    print("\nStarting independent test evaluation...\n")

    # ---------------------------------------------
    # PROCESS ALL 60 TEST IMAGES
    # ---------------------------------------------

    for index, annotation in enumerate(
        gt_df.to_dict("records"),
        start=1
    ):

        filename = annotation["image"]

        image_path = IMAGE_DIR / filename

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        gt_box = tuple(
            int(float(annotation[key]))
            for key in ("x1", "y1", "x2", "y2")
        )

        start = time.perf_counter()

        (
            candidates,
            baseline_ranking,
            rf_ranking,
        ) = generate_rankings(
            image,
            model,
            positive_index
        )

        image_results = evaluate_configurations(
            candidates,
            baseline_ranking,
            rf_ranking,
            gt_box,
            filename,
            annotation["label"]
        )

        elapsed = time.perf_counter() - start

        processing_times.append(elapsed)

        results.extend(image_results)

        print(
            f"[{index:02d}/60] {filename} | "
            f"3 configurations evaluated | "
            f"Time={elapsed:.3f}s"
        )

    # ---------------------------------------------
    # VERIFY REPRODUCIBILITY BEFORE SAVING
    # ---------------------------------------------

    results_df = pd.DataFrame(results)

    if len(results_df) != 180:
        raise RuntimeError(
            "Expected 180 result rows "
            "(60 images x 3 configurations)."
        )

    verify_hybrid_results(results_df)

    # ---------------------------------------------
    # SAVE RESULTS
    # ---------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        RESULTS_CSV,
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

    # ---------------------------------------------
    # FINAL OUTPUT
    # ---------------------------------------------

    print("\n" + "=" * 60)
    print("V12.2 POST-TEST ABLATION COMPLETE")
    print("=" * 60)

    print(
        f"\nRandom Forest training time: "
        f"{training_time:.3f}s"
    )

    print(
        f"Mean processing time per image: "
        f"{np.mean(processing_times):.3f}s"
    )

    print("\nOVERALL RESULTS")
    print(summary.to_string(index=False))

    print("\nPER-CATEGORY RESULTS")
    print(category_summary.to_string(index=False))

    print("\nResults saved to:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)


if __name__ == "__main__":
    main()
