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
    train_rf9,
    get_rf9_ranking,
)

from evaluate_v104_topk_selection import calculate_iou


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v1210_category_balancing")

RESULTS_CSV = OUTPUT_DIR / "v1210_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v1210_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v1210_category.csv"
WEIGHTS_CSV = OUTPUT_DIR / "v1210_training_weights.csv"

V124_CSV = Path(
    "runs/v124_allocation_ablation/v124_allocation_results.csv"
)

TOP_K = 5
N_SPLITS = 5
RANDOM_STATE = 42

MODEL_NAMES = [
    "RF9_control",
    "RF9_category_balanced",
    "RF9_positive_category_balanced",
]


# =====================================================
# RANDOM FOREST FACTORY
# =====================================================

def create_rf():

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


# =====================================================
# TRAINING WEIGHTS
# =====================================================

def calculate_weights(train_df, mode):

    weights = np.ones(len(train_df), dtype=float)

    if mode == "RF9_control":
        return weights

    if mode == "RF9_category_balanced":

        # Equal total sample-weight contribution
        # from each category.
        category_counts = train_df[
            "category"
        ].value_counts()

        for category, count in category_counts.items():
            mask = (
                train_df["category"].to_numpy()
                == category
            )

            weights[mask] = len(train_df) / (
                len(category_counts) * count
            )

    elif mode == "RF9_positive_category_balanced":

        # Equalize the total positive sample-weight
        # contribution from each category.
        positive_mask = (
            train_df["label_030"].to_numpy() == 1
        )

        positive_df = train_df.loc[positive_mask]

        positive_counts = positive_df[
            "category"
        ].value_counts()

        if len(positive_counts) != 4:
            raise RuntimeError(
                "All four categories need positive "
                "training proposals."
            )

        total_positives = len(positive_df)

        for category, count in positive_counts.items():

            mask = (
                (train_df["category"].to_numpy() == category)
                & positive_mask
            )

            weights[mask] = (
                total_positives /
                (len(positive_counts) * count)
            )

    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Normalize weights to mean 1.
    weights = weights / weights.mean()

    return weights


# =====================================================
# TRAIN MODEL
# =====================================================

def train_weighted_rf(train_df, mode):

    if mode == "RF9_control":
        return train_rf9(train_df)

    weights = calculate_weights(train_df, mode)

    model = create_rf()

    model.fit(
        train_df[RF9_FEATURES],
        train_df["label_030"].astype(int),
        sample_weight=weights,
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

    rows = []

    for model_name, (model, positive_index) in models.items():

        ranking = get_rf9_ranking(
            proposal_df,
            model,
            positive_index,
        )

        selected_ids = ranking[:TOP_K]

        best_iou = float(
            max(candidate_ious[i] for i in selected_ids)
        )

        rows.append({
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
        })

    return rows


# =====================================================
# VERIFY CONTROL
# =====================================================

def verify_control(results_df):

    if not V124_CSV.exists():
        raise FileNotFoundError(V124_CSV)

    previous = pd.read_csv(V124_CSV)

    old = previous[
        previous["method"] == "rf_0_5"
    ][["image", "fold", "best_iou"]]

    new = results_df[
        results_df["model"] == "RF9_control"
    ][["image", "fold", "best_iou"]]

    merged = new.merge(
        old,
        on=["image", "fold"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )

    if len(merged) != 20:
        raise RuntimeError(
            "Incomplete control comparison."
        )

    if not np.allclose(
        merged["best_iou_new"],
        merged["best_iou_old"],
        rtol=0,
        atol=1e-9,
    ):
        raise RuntimeError(
            "RF9 control does not reproduce V12.4."
        )

    print("\nRF9 control reproducibility PASSED.")


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 65)
    print("VISIONASSIST V12.10 CATEGORY BALANCING")
    print("=" * 65)

    dev = pd.read_csv(DEV_CSV)
    gt = pd.read_csv(GT_CSV)

    validate_data(dev, gt)

    gt = gt.sort_values("image").reset_index(drop=True)

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    all_results = []
    all_weights = []

    start_time = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(gt["image"], gt["label"]),
        start=1,
    ):

        train_images = set(
            gt.iloc[train_idx]["image"]
        )

        val_gt = gt.iloc[val_idx]

        if train_images & set(val_gt["image"]):
            raise RuntimeError(
                "Training/validation leakage."
            )

        train_df = dev[
            dev["image"].isin(train_images)
        ].copy()

        if train_df["image"].nunique() != 16:
            raise RuntimeError(
                "Expected 16 training images."
            )

        models = {}

        for model_name in MODEL_NAMES:

            model, positive_index = train_weighted_rf(
                train_df,
                model_name,
            )

            models[model_name] = (
                model,
                positive_index,
            )

            weights = calculate_weights(
                train_df,
                model_name,
            )

            for category in sorted(
                train_df["category"].unique()
            ):

                mask = (
                    train_df["category"].to_numpy()
                    == category
                )

                positive_mask = (
                    train_df["label_030"].to_numpy()
                    == 1
                )

                all_weights.append({
                    "fold": fold,
                    "model": model_name,
                    "category": category,
                    "samples": int(mask.sum()),
                    "positives": int(
                        (mask & positive_mask).sum()
                    ),
                    "total_weight": float(
                        weights[mask].sum()
                    ),
                    "positive_weight": float(
                        weights[
                            mask & positive_mask
                        ].sum()
                    ),
                })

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

    if len(results_df) != 20 * len(MODEL_NAMES):
        raise RuntimeError(
            "Unexpected result count."
        )

    verify_control(results_df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    weights_df = pd.DataFrame(all_weights)

    weights_df.to_csv(
        WEIGHTS_CSV,
        index=False,
    )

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

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("V12.10 CATEGORY BALANCING COMPLETE")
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
    print(WEIGHTS_CSV)


if __name__ == "__main__":
    main()
