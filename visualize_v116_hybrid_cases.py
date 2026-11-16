import json
from pathlib import Path

import cv2
import pandas as pd


# =====================================================
# CONFIGURATION
# =====================================================

IMAGE_DIR = Path("datasets/v9_development/images")

PROPOSALS_CSV = Path(
    "runs/v11_learned_ranking/v110_proposal_features.csv"
)

RESULTS_CSV = Path(
    "runs/v11_learned_ranking/v114_results.csv"
)

GROUND_TRUTH_CSV = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path(
    "runs/v11_learned_ranking/v116_visualizations"
)

TARGET_IMAGES = [
    "v9_10.jpg",
    "v9_16.jpg",
    "v9_11.jpg",
    "v9_13.jpg",
]

CONFIGURATIONS = [
    "baseline_only",
    "hybrid_4_1",
]


# =====================================================
# DRAW BOXES
# =====================================================

def draw_proposals(image, proposals, selected_ids):

    output = image.copy()

    lookup = proposals.set_index("proposal_id")

    for rank, proposal_id in enumerate(
        selected_ids,
        start=1
    ):

        row = lookup.loc[int(proposal_id)]

        x1, y1, x2, y2 = [
            int(row[col])
            for col in ["x1", "y1", "x2", "y2"]
        ]

        color = (255, 180, 0)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            f"P{rank}",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return output


def draw_ground_truth(image, gt_row):

    output = image.copy()

    x1, y1, x2, y2 = [
        int(gt_row[col])
        for col in ["x1", "y1", "x2", "y2"]
    ]

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    return output


# =====================================================
# MAIN
# =====================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    proposals_df = pd.read_csv(PROPOSALS_CSV)
    results_df = pd.read_csv(RESULTS_CSV)
    gt_df = pd.read_csv(GROUND_TRUTH_CSV)

    for filename in TARGET_IMAGES:

        image_path = IMAGE_DIR / filename

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        image_proposals = proposals_df[
            proposals_df["image"] == filename
        ]

        gt_matches = gt_df[
            gt_df["image"] == filename
        ]

        if len(gt_matches) != 1:
            raise ValueError(
                f"Expected one ground-truth row for {filename}, "
                f"found {len(gt_matches)}"
            )

        gt_row = gt_matches.iloc[0]

        for config in CONFIGURATIONS:

            matches = results_df[
                (results_df["image"] == filename)
                & (results_df["configuration"] == config)
            ]

            if len(matches) != 1:
                raise ValueError(
                    f"Expected one result for {filename}, "
                    f"{config}; found {len(matches)}"
                )

            result = matches.iloc[0]

            selected_ids = json.loads(
                result["selected_proposal_ids"]
            )

            visualization = draw_proposals(
                image,
                image_proposals,
                selected_ids
            )

            visualization = draw_ground_truth(
                visualization,
                gt_row
            )

            label = (
                f"{filename} | {config} | "
                f"Best IoU: {result['best_iou']:.3f}"
            )

            cv2.rectangle(
                visualization,
                (0, 0),
                (visualization.shape[1], 35),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                visualization,
                label,
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            output_path = OUTPUT_DIR / (
                f"{Path(filename).stem}_{config}.jpg"
            )

            if not cv2.imwrite(
                str(output_path),
                visualization
            ):
                raise RuntimeError(
                    f"Could not save {output_path}"
                )

            print(f"Saved: {output_path}")

    print("\nV11.6 VISUALIZATION COMPLETE")


if __name__ == "__main__":
    main()
