import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from evaluate_v124_allocation_ablation import (
    DEV_CSV,
    IMAGE_DIR,
    GT_CSV,
    RF9_FEATURES,
    validate_data,
    prepare_image,
    get_rf9_ranking,
)

from evaluate_v104_topk_selection import calculate_iou


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v129_feature_ablation")

RESULTS_CSV = OUTPUT_DIR / "v129_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v129_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v129_category.csv"
FOLDS_CSV = OUTPUT_DIR / "v129_folds.csv"

V124_CSV = Path(
    "runs/v124_allocation_ablation/v124_allocation_results.csv"
)

TOP_K = 5
N_SPLITS = 5
RANDOM_STATE = 42

FEATURE_SETS = {
    "RF9_all": list(RF9_FEATURES),

    "RF6_original": [
        "aspect_ratio",
        "center_x",
        "center_y",
        "saliency",
        "edge_density",
        "contrast",
    ],

    "RF8_no_area": [
        f for f in RF9_FEATURES
        if f != "area_ratio"
    ],

    "RF8_no_center_y": [
        f for f in RF9_FEATURES
        if f != "center_y"
    ],

    "RF7_no_width_height": [
        f for f in RF9_FEATURES
        if f not in ("width_ratio", "height_ratio")
    ],
}


# =====================================================
# TRAIN RANDOM FOREST
# =====================================================

def train_model(train_df, features):

    if "label_030" not in train_df.columns:
        raise RuntimeError(
            "Missing label_030 in training dataset."
        )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train_df[features],
        train_df["label_030"].astype(int),
    )

    classes = list(model.classes_)

    if 1 not in classes:
        raise RuntimeError(
            "No positive training class."
        )

    positive_index = classes.index(1)

    return model, positive_index


# =====================================================
# EVALUATE ONE IMAGE
# =====================================================

def evaluate_image(
    image,
    filename,
    category,
    gt_box,
    fold,
    models,
):

    candidates, proposal_df, _ = prepare_image(image)

    candidate_ious = np.array([
        float(calculate_iou(box, gt_box))
        for box in candidates
    ])

    results = []

    for model_name, (model, positive_index) in models.items():

        features = FEATURE_SETS[model_name]

        scores = model.predict_proba(
            proposal_df[features]
        )[:, positive_index]

        # Stable tie-breaking by proposal ID.
        ranking = sorted(
            range(len(candidates)),
            key=lambda i: (-float(scores[i]), i),
        )

        selected_ids = ranking[:TOP_K]

        best_iou = float(
            max(candidate_ious[i] for i in selected_ids)
        )

        results.append({
            "fold": fold,
            "image": filename,
            "category": category,
            "model": model_name,
            "best_iou": best_iou,
            "matched_030": int(best_iou >= 0.30),
            "matched_050": int(best_iou >= 0.50),
            "selected_proposal_ids": ",".join(
                str(i) for i in selected_ids
            ),
            "candidate_count": len(candidates),
        })

    return results


# =====================================================
# REPRODUCE V12.4 RF-9
# =====================================================

def verify_rf9(results_df):

    if not V124_CSV.exists():
        raise FileNotFoundError(V124_CSV)

    previous = pd.read_csv(V124_CSV)

    old = previous[
        previous["method"] == "rf_0_5"
    ][["image", "fold", "best_iou"]]

    new = results_df[
        results_df["model"] == "RF9_all"
    ][["image", "fold", "best_iou"]]

    merged = new.merge(
        old,
        on=["image", "fold"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )

    if len(merged) != 20:
        raise RuntimeError(
            "Incomplete RF-9 reproducibility check."
        )

    if not np.allclose(
        merged["best_iou_new"],
        merged["best_iou_old"],
        rtol=0,
        atol=1e-9,
    ):
        raise RuntimeError(
            "RF-9 does not reproduce V12.4."
        )

    print("\nRF-9 V12.4 reproducibility check PASSED.")


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 65)
    print("VISIONASSIST V12.9 RF FEATURE ABLATION")
    print("=" * 65)

    dev = pd.read_csv(DEV_CSV)
    gt = pd.read_csv(GT_CSV)

    validate_data(dev, gt)

    gt = gt.sort_values("image").reset_index(drop=True)

    for model_name, features in FEATURE_SETS.items():
        missing = [
            f for f in features
            if f not in dev.columns
        ]

        if missing:
            raise RuntimeError(
                f"{model_name}: Missing features {missing}"
            )

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    all_results = []
    start_time = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(gt["image"], gt["label"]),
        start=1,
    ):

        train_images = set(gt.iloc[train_idx]["image"])
        val_gt = gt.iloc[val_idx]

        if train_images & set(val_gt["image"]):
            raise RuntimeError(
                "Training/validation image leakage."
            )

        train_df = dev[
            dev["image"].isin(train_images)
        ].copy()

        if train_df["image"].nunique() != 16:
            raise RuntimeError(
                "Expected 16 training images."
            )

        models = {}

        for model_name, features in FEATURE_SETS.items():

            model, positive_index = train_model(
                train_df,
                features,
            )

            models[model_name] = (
                model,
                positive_index,
            )

        print(f"\nFold {fold}/{N_SPLITS}")

        for _, annotation in val_gt.iterrows():

            filename = annotation["image"]
            image_path = IMAGE_DIR / filename

            image = cv2.imread(str(image_path))

            if image is None:
                raise FileNotFoundError(image_path)

            gt_box = tuple(
                int(float(annotation[key]))
                for key in ["x1", "y1", "x2", "y2"]
            )

            rows = evaluate_image(
                image=image,
                filename=filename,
                category=annotation["label"],
                gt_box=gt_box,
                fold=fold,
                models=models,
            )

            all_results.extend(rows)

            print(
                f"  {filename} | "
                f"{annotation['label']} | "
                f"{len(rows)} models evaluated"
            )

    results_df = pd.DataFrame(all_results)

    expected = 20 * len(FEATURE_SETS)

    if len(results_df) != expected:
        raise RuntimeError(
            f"Expected {expected} rows."
        )

    verify_rf9(results_df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    # =================================================
    # OVERALL SUMMARY
    # =================================================

    summary = (
        results_df.groupby("model")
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
        index=False,
    )

    # =================================================
    # CATEGORY SUMMARY
    # =================================================

    category_summary = (
        results_df.groupby(["model", "category"])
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
        index=False,
    )

    # =================================================
    # FOLD SUMMARY
    # =================================================

    fold_summary = (
        results_df.groupby(["fold", "model"])
        .agg(
            images=("image", "count"),
            recall_030=("matched_030", "mean"),
            recall_050=("matched_050", "mean"),
            mean_iou=("best_iou", "mean"),
        )
        .reset_index()
    )

    fold_summary.to_csv(
        FOLDS_CSV,
        index=False,
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("V12.9 FEATURE ABLATION COMPLETE")
    print("=" * 65)

    print(f"\nTotal runtime: {elapsed:.2f}s")

    print("\nOVERALL RESULTS")
    print(summary.to_string(index=False))

    print("\nCATEGORY RESULTS")
    print(category_summary.to_string(index=False))

    print("\nFLAT-MARKING RESULTS")
    print(
        category_summary[
            category_summary["category"] == "flat_marking"
        ].to_string(index=False)
    )

    print("\nSaved files:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(FOLDS_CSV)


if __name__ == "__main__":
    main()