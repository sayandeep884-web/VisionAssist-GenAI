import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from evaluate_v104_topk_selection import calculate_iou
from evaluate_v114_hybrid_selection import (
    create_model,
    get_baseline_ranking,
    select_hybrid,
    FEATURES,
    TOP_K,
)
from evaluate_v118_independent import generate_proposal_dataframe


TRAIN_CSV = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

IMAGE_DIR = Path("datasets/v118_validation/images")

ANNOTATION_CSV = Path(
    "datasets/v118_validation/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v119_ranking_diagnostic")


def ranking_position(ranking, proposal_id):
    return ranking.index(proposal_id) + 1


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV)

    model = create_model()
    model.fit(
        train_df[FEATURES],
        train_df["label_030"].astype(int)
    )

    positive_index = list(model.classes_).index(1)

    with ANNOTATION_CSV.open(
        newline="",
        encoding="utf-8-sig"
    ) as f:
        annotations = list(csv.DictReader(f))

    rows = []

    print("\nVISIONASSIST V11.9 RANKING DIAGNOSTIC")
    print("=" * 65)

    for annotation in annotations:
        filename = annotation["image"]
        image = cv2.imread(str(IMAGE_DIR / filename))

        if image is None:
            raise FileNotFoundError(filename)

        gt = tuple(
            int(float(annotation[k]))
            for k in ("x1", "y1", "x2", "y2")
        )

        proposals = generate_proposal_dataframe(image)

        ious = []

        for _, proposal in proposals.iterrows():
            box = tuple(
                int(proposal[k])
                for k in ("x1", "y1", "x2", "y2")
            )
            ious.append(calculate_iou(box, gt))

        oracle_id = int(np.argmax(ious))
        oracle_iou = float(ious[oracle_id])

        baseline_ranking = get_baseline_ranking(
            image, proposals
        )

        probabilities = model.predict_proba(
            proposals[FEATURES]
        )[:, positive_index]

        rf_ranking = np.argsort(
            -probabilities,
            kind="stable"
        ).tolist()

        hybrid_ids = select_hybrid(
            baseline_ranking,
            rf_ranking,
            baseline_count=4,
            rf_count=1,
            top_k=TOP_K
        )

        baseline_best = max(
            ious[i] for i in baseline_ranking[:TOP_K]
        )

        hybrid_best = max(
            ious[i] for i in hybrid_ids
        )

        oracle_baseline_rank = ranking_position(
            baseline_ranking, oracle_id
        )

        oracle_rf_rank = ranking_position(
            rf_ranking, oracle_id
        )

        row = {
            "image": filename,
            "category": annotation["label"],
            "oracle_id": oracle_id,
            "oracle_iou": oracle_iou,
            "oracle_baseline_rank": oracle_baseline_rank,
            "oracle_rf_rank": oracle_rf_rank,
            "baseline_best_iou": baseline_best,
            "hybrid_best_iou": hybrid_best,
            "hybrid_selected_ids": str(hybrid_ids),
        }

        rows.append(row)

        print(f"\n{filename} ({annotation['label']})")
        print(f"  Oracle IoU:          {oracle_iou:.4f}")
        print(f"  Oracle baseline rank: {oracle_baseline_rank}")
        print(f"  Oracle RF rank:       {oracle_rf_rank}")
        print(f"  Baseline best IoU:    {baseline_best:.4f}")
        print(f"  Hybrid best IoU:      {hybrid_best:.4f}")

    output_csv = OUTPUT_DIR / "v119_ranking_diagnostic.csv"

    pd.DataFrame(rows).to_csv(
        output_csv,
        index=False
    )

    print("\nDiagnostic saved to:")
    print(output_csv)


if __name__ == "__main__":
    main()

