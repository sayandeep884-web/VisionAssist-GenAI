import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from evaluate_v124_allocation_ablation import (
    DEV_CSV,
    IMAGE_DIR,
    GT_CSV,
    validate_data,
    train_rf9,
    prepare_image,
    get_rf9_ranking,
)

from evaluate_v104_topk_selection import calculate_iou


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v1211_diversity_reranking")

RESULTS_CSV = OUTPUT_DIR / "v1211_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "v1211_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v1211_category.csv"
CHANGES_CSV = OUTPUT_DIR / "v1211_changes.csv"

V124_CSV = Path(
    "runs/v124_allocation_ablation/v124_allocation_results.csv"
)

TOP_K = 5
N_SPLITS = 5
RANDOM_STATE = 42

METHODS = {
    "RF9_control": None,
    "RF9_NMS_030": 0.30,
    "RF9_NMS_050": 0.50,
    "RF9_NMS_070": 0.70,
}


# =====================================================
# DIVERSITY-AWARE SELECTION
# =====================================================

def select_with_nms(candidates, ranking, threshold, k=5):
    """
    Greedy NMS using the existing RF-9 ranking.

    Candidates with IoU greater than threshold
    against any selected box are suppressed.

    If fewer than k survive, suppressed proposals
    are added back in original ranking order.
    """

    selected = []
    suppressed = []

    for proposal_id in ranking:

        if len(selected) >= k:
            break

        box = candidates[proposal_id]

        too_similar = any(
            calculate_iou(box, candidates[chosen]) > threshold
            for chosen in selected
        )

        if too_similar:
            suppressed.append(proposal_id)
        else:
            selected.append(proposal_id)

    # Preserve the five-proposal budget.
    if len(selected) < k:
        for proposal_id in ranking:
            if proposal_id not in selected:
                selected.append(proposal_id)

            if len(selected) == k:
                break

    return selected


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
    positive_index,
):

    candidates, proposal_df, _ = prepare_image(image)

    ranking = get_rf9_ranking(
        proposal_df,
        model,
        positive_index,
    )

    candidate_ious = np.array([
        float(calculate_iou(box, gt_box))
        for box in candidates
    ])

    rows = []

    for method, threshold in METHODS.items():

        if threshold is None:
            selected = ranking[:TOP_K]
        else:
            selected = select_with_nms(
                candidates,
                ranking,
                threshold,
                TOP_K,
            )

        if len(selected) != TOP_K:
            raise RuntimeError(
                f"{filename}: Expected {TOP_K} proposals."
            )

        best_iou = float(
            max(candidate_ious[i] for i in selected)
        )

        rows.append({
            "fold": fold,
            "image": filename,
            "category": category,
            "method": method,
            "best_iou": best_iou,
            "matched_030": int(best_iou >= 0.30),
            "matched_050": int(best_iou >= 0.50),
            "selected_proposal_ids": ",".join(
                str(i) for i in selected
            ),
            "candidate_count": len(candidates),
        })

    return rows


# =====================================================
# CONTROL REPRODUCIBILITY
# =====================================================

def verify_control(results_df):

    if not V124_CSV.exists():
        raise FileNotFoundError(V124_CSV)

    previous = pd.read_csv(V124_CSV)

    old = previous[
        previous["method"] == "rf_0_5"
    ][["image", "fold", "best_iou"]]

    new = results_df[
        results_df["method"] == "RF9_control"
    ][["image", "fold", "best_iou"]]

    merged = new.merge(
        old,
        on=["image", "fold"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )

    if len(merged) != 20:
        raise RuntimeError(
            "Incomplete RF-9 control verification."
        )

    if not np.allclose(
        merged["best_iou_new"],
        merged["best_iou_old"],
        rtol=0,
        atol=1e-9,
    ):
        raise RuntimeError(
            "RF-9 control does not reproduce V12.4."
        )

    print("\nRF-9 V12.4 reproducibility PASSED.")


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n" + "=" * 65)
    print("VISIONASSIST V12.11 DIVERSITY-AWARE RERANKING")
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
                "Training/validation image leakage."
            )

        train_df = dev[
            dev["image"].isin(train_images)
        ].copy()

        if train_df["image"].nunique() != 16:
            raise RuntimeError(
                "Expected 16 training images."
            )

        model, positive_index = train_rf9(train_df)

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
                model=model,
                positive_index=positive_index,
            )

            all_results.extend(rows)

            print(
                f"  {filename} | "
                f"{annotation['label']} | "
                f"{len(rows)} methods evaluated"
            )

    results_df = pd.DataFrame(all_results)

    expected_rows = 20 * len(METHODS)

    if len(results_df) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rows."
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

    # =================================================
    # OVERALL SUMMARY
    # =================================================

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
        index=False,
    )

    # =================================================
    # CATEGORY SUMMARY
    # =================================================

    category_summary = (
        results_df.groupby(["method", "category"])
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
    # IMAGE-LEVEL CHANGES
    # =================================================

    pivot = results_df.pivot(
        index=["image", "category"],
        columns="method",
        values="best_iou",
    ).reset_index()

    for method in METHODS:
        if method != "RF9_control":
            pivot[f"{method}_delta"] = (
                pivot[method] - pivot["RF9_control"]
            )

    pivot.to_csv(
        CHANGES_CSV,
        index=False,
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("V12.11 RERANKING COMPLETE")
    print("=" * 65)

    print(f"\nRuntime: {elapsed:.2f}s")

    print("\nOVERALL RESULTS")
    print(summary.to_string(index=False))

    print("\nCATEGORY RESULTS")
    print(category_summary.to_string(index=False))

    print("\nIMAGE-LEVEL CHANGES")
    print(pivot.to_string(index=False))

    print("\nSaved files:")
    print(RESULTS_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(CHANGES_CSV)


if __name__ == "__main__":
    main()
