import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from evaluate_v104_topk_selection import (
    generate_candidate_pool,
    calculate_saliency_map,
    calculate_iou,
)

from prepare_v110_proposal_dataset import extract_features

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

IMAGE_DIR = Path("datasets/v118_validation/images")

ANNOTATION_CSV = Path(
    "datasets/v118_validation/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v118_validation")

RESULTS_CSV = OUTPUT_DIR / "v118_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v118_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "v118_summary.json"


# =====================================================
# FEATURE GENERATION
# =====================================================

def generate_proposal_dataframe(image):

    candidates = generate_candidate_pool(image)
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
            "x1": int(box[0]),
            "y1": int(box[1]),
            "x2": int(box[2]),
            "y2": int(box[3]),
            **features,
        })

    return pd.DataFrame(rows)


# =====================================================
# EVALUATION
# =====================================================

def evaluate_selection(proposal_df, selected_ids, gt):

    best_iou = 0.0

    for proposal_id in selected_ids:

        row = proposal_df.iloc[int(proposal_id)]

        box = (
            int(row["x1"]),
            int(row["y1"]),
            int(row["x2"]),
            int(row["y2"]),
        )

        iou = calculate_iou(box, gt)
        best_iou = max(best_iou, iou)

    return {
        "best_iou": float(best_iou),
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

    print("\nVISIONASSIST V11.8 INDEPENDENT VALIDATION")
    print("=" * 65)

    # -------------------------------------------------
    # LOAD TRAINING DATA
    # -------------------------------------------------

    train_df = pd.read_csv(TRAIN_CSV)

    required = set(FEATURES) | {"label_030", "image"}

    missing = required - set(train_df.columns)

    if missing:
        raise ValueError(
            f"Missing training columns: {sorted(missing)}"
        )

    # Ensure independent validation images are not
    # accidentally present in the training dataset.

    with ANNOTATION_CSV.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        annotations = list(csv.DictReader(file))

    validation_names = {
        row["image"] for row in annotations
    }

    training_names = set(train_df["image"])

    overlap = training_names & validation_names

    if overlap:
        raise RuntimeError(
            f"Training/validation filename overlap: {overlap}"
        )

    # -------------------------------------------------
    # TRAIN FROZEN V11.4 CONFIGURATION
    # -------------------------------------------------

    print("\nTraining Random Forest on V9 data only...")

    model = create_model()

    model.fit(
        train_df[FEATURES],
        train_df["label_030"].astype(int)
    )

    if 1 not in model.classes_:
        raise RuntimeError(
            "Training data contains no positive class."
        )

    positive_index = list(model.classes_).index(1)

    print("Training complete.")
    print(f"Training proposals: {len(train_df)}")
    print(f"Validation images: {len(annotations)}")

    # -------------------------------------------------
    # VALIDATION
    # -------------------------------------------------

    results = []

    for index, annotation in enumerate(
        annotations,
        start=1
    ):

        filename = annotation["image"]
        category = annotation["label"]

        image = cv2.imread(
            str(IMAGE_DIR / filename)
        )

        if image is None:
            raise FileNotFoundError(
                IMAGE_DIR / filename
            )

        gt = tuple(
            int(float(annotation[key]))
            for key in ("x1", "y1", "x2", "y2")
        )

        start = time.perf_counter()

        proposal_df = generate_proposal_dataframe(image)

        if len(proposal_df) < TOP_K:
            raise RuntimeError(
                f"Not enough proposals for {filename}"
            )

        # Original baseline ranking
        baseline_ranking = get_baseline_ranking(
            image,
            proposal_df
        )

        # Original RF ranking
        probabilities = model.predict_proba(
            proposal_df[FEATURES]
        )[:, positive_index]

        rf_ranking = np.argsort(
            -probabilities,
            kind="stable"
        ).tolist()

        # Original V11.4 hybrid selection
        baseline_ids = baseline_ranking[:TOP_K]

        hybrid_ids = select_hybrid(
            baseline_ranking,
            rf_ranking,
            baseline_count=4,
            rf_count=1,
            top_k=TOP_K
        )

        baseline_metrics = evaluate_selection(
            proposal_df,
            baseline_ids,
            gt
        )

        hybrid_metrics = evaluate_selection(
            proposal_df,
            hybrid_ids,
            gt
        )

        elapsed = time.perf_counter() - start

        for method, metrics in [
            ("baseline_only", baseline_metrics),
            ("hybrid_4_1", hybrid_metrics),
        ]:

            results.append({
                "image": filename,
                "category": category,
                "method": method,
                "proposals": len(proposal_df),
                "best_iou": metrics["best_iou"],
                "hit_030": metrics["hit_030"],
                "hit_050": metrics["hit_050"],
                "evaluation_time": elapsed,
            })

        print(
            f"\n[{index}/{len(annotations)}] {filename}"
        )

        print(
            f"  Baseline IoU: "
            f"{baseline_metrics['best_iou']:.4f}"
        )

        print(
            f"  Hybrid IoU:   "
            f"{hybrid_metrics['best_iou']:.4f}"
        )

    # -------------------------------------------------
    # SAVE RESULTS
    # -------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_CSV,
        index=False
    )

    summary_df = (
        results_df.groupby("method", as_index=False)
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

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary_df.to_dict(orient="records"),
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("V11.8 VALIDATION SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nResults saved:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(SUMMARY_JSON)


if __name__ == "__main__":
    main()
