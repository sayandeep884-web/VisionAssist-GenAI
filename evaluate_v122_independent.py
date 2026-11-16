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
# FROZEN CONFIGURATION
# =====================================================

DEV_CSV = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

TEST_DIR = Path("datasets/v122_balanced_frozen")
IMAGE_DIR = TEST_DIR / "images"
GT_CSV = TEST_DIR / "annotations/ground_truth.csv"

OUTPUT_DIR = Path("runs/v122_independent")
RESULTS_CSV = OUTPUT_DIR / "v122_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v122_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v122_category_results.csv"

BASELINE_COUNT = 4
RF_COUNT = 1


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # =================================================
    # TRAIN ONLY ON DEVELOPMENT DATA
    # =================================================

    dev = pd.read_csv(DEV_CSV)

    assert dev["image"].nunique() == 20
    assert TOP_K == 5

    model = create_model()

    start = time.perf_counter()
    model.fit(
        dev[FEATURES],
        dev["label_030"].astype(int)
    )
    training_time = time.perf_counter() - start

    if 1 not in model.classes_:
        raise RuntimeError("No positive training labels.")

    positive_index = list(model.classes_).index(1)

    print(f"Development images: {dev['image'].nunique()}")
    print(f"Training time: {training_time:.3f}s")

    # =================================================
    # LOAD FROZEN TEST DATA
    # =================================================

    gt_df = pd.read_csv(GT_CSV)

    if len(gt_df) != 60:
        raise ValueError("Expected exactly 60 annotations.")

    if gt_df["image"].nunique() != 60:
        raise ValueError("Expected 60 unique test images.")

    overlap = set(dev["image"]) & set(gt_df["image"])

    if overlap:
        raise RuntimeError(
            f"Development/test filename overlap: {overlap}"
        )

    results = []

    # =================================================
    # INDEPENDENT EVALUATION
    # =================================================

    for index, annotation in enumerate(
        gt_df.to_dict("records"), start=1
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

        candidates = generate_candidate_pool(image)

        if len(candidates) < TOP_K:
            raise RuntimeError(
                f"{filename}: insufficient proposals"
            )

        saliency_map = calculate_saliency_map(image)

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            gray, (5, 5), 0
        )

        edge_map = cv2.Canny(
            blurred, 50, 150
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

        selected_ids = select_hybrid(
            baseline_ranking,
            rf_ranking,
            BASELINE_COUNT,
            RF_COUNT,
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

        elapsed = time.perf_counter() - start

        results.append({
            "image": filename,
            "category": annotation["label"],
            "best_iou": float(best_iou),
            "matched_030": int(best_iou >= 0.30),
            "matched_050": int(best_iou >= 0.50),
            "inference_time": elapsed,
            "selected_proposal_ids": json.dumps(
                selected_ids
            ),
        })

        print(
            f"[{index:02d}/60] {filename} | "
            f"IoU={best_iou:.4f} | "
            f"Time={elapsed:.3f}s"
        )

    # =================================================
    # SAVE RESULTS
    # =================================================

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_CSV, index=False)

    summary = pd.DataFrame([{
        "images": len(results_df),
        "recall_030": results_df["matched_030"].mean(),
        "recall_050": results_df["matched_050"].mean(),
        "mean_iou": results_df["best_iou"].mean(),
        "mean_inference_time": results_df["inference_time"].mean(),
        "training_time": training_time,
    }])

    summary.to_csv(SUMMARY_CSV, index=False)

    category_summary = (
        results_df.groupby("category")
        .agg(
            images=("image", "count"),
            recall_030=("matched_030", "mean"),
            recall_050=("matched_050", "mean"),
            mean_iou=("best_iou", "mean"),
        )
        .reset_index()
    )

    category_summary.to_csv(CATEGORY_CSV, index=False)

    print("\nV12.2 INDEPENDENT EVALUATION COMPLETE")
    print(summary.to_string(index=False))
    print("\nPer-category results:")
    print(category_summary.to_string(index=False))


if __name__ == "__main__":
    main()
