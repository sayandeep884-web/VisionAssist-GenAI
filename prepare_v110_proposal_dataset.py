import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from evaluate_v104_topk_selection import (
    IMAGE_DIR,
    ANNOTATION_FILE,
    calculate_iou,
    generate_candidate_pool,
    calculate_saliency_map,
    score_box_saliency,
)


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("runs/v11_learned_ranking")
OUTPUT_CSV = OUTPUT_DIR / "v110_proposal_features.csv"
SUMMARY_JSON = OUTPUT_DIR / "v110_dataset_summary.json"

IOU_THRESHOLDS = [0.30, 0.50]

FEATURE_COLUMNS = [
    "area_ratio",
    "aspect_ratio",
    "center_x",
    "center_y",
    "width_ratio",
    "height_ratio",
    "saliency",
    "edge_density",
    "contrast",
]


# =====================================================
# FEATURE EXTRACTION
# =====================================================

def extract_features(
    box,
    image_shape,
    saliency_map,
    edge_map,
    gray_image
):
    height, width = image_shape[:2]
    x1, y1, x2, y2 = box

    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)

    area_ratio = (
        box_width * box_height
    ) / (width * height)

    aspect_ratio = box_width / box_height

    center_x = (
        (x1 + x2) / 2
    ) / width

    center_y = (
        (y1 + y2) / 2
    ) / height

    width_ratio = box_width / width
    height_ratio = box_height / height

    saliency = score_box_saliency(
        box,
        saliency_map
    )

    edge_patch = edge_map[y1:y2, x1:x2]
    gray_patch = gray_image[y1:y2, x1:x2]

    edge_density = (
        float(np.count_nonzero(edge_patch))
        / edge_patch.size
        if edge_patch.size else 0.0
    )

    contrast = (
        float(np.std(gray_patch)) / 255.0
        if gray_patch.size else 0.0
    )

    return {
        "area_ratio": float(area_ratio),
        "aspect_ratio": float(aspect_ratio),
        "center_x": float(center_x),
        "center_y": float(center_y),
        "width_ratio": float(width_ratio),
        "height_ratio": float(height_ratio),
        "saliency": float(saliency),
        "edge_density": float(edge_density),
        "contrast": float(contrast),
    }


# =====================================================
# MAIN
# =====================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with ANNOTATION_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        annotations = list(csv.DictReader(file))

    if len(annotations) != 20:
        raise ValueError(
            f"Expected 20 annotations, found {len(annotations)}"
        )

    all_rows = []
    image_summaries = []

    print("\nVISIONASSIST V11.0 PROPOSAL DATASET")
    print("=" * 85)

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

        best_iou = 0.0
        positive_030 = 0
        positive_050 = 0

        for proposal_id, box in enumerate(
            candidates
        ):

            features = extract_features(
                box,
                image.shape,
                saliency_map,
                edge_map,
                gray
            )

            iou = calculate_iou(box, gt)

            best_iou = max(best_iou, iou)

            label_030 = int(iou >= 0.30)
            label_050 = int(iou >= 0.50)

            positive_030 += label_030
            positive_050 += label_050

            row = {
                "image": filename,
                "category": category,
                "proposal_id": proposal_id,
                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],
                **features,
                "iou": round(iou, 6),
                "label_030": label_030,
                "label_050": label_050,
            }

            all_rows.append(row)

        elapsed = time.perf_counter() - start

        image_summaries.append({
            "image": filename,
            "category": category,
            "proposals": len(candidates),
            "positive_030": positive_030,
            "positive_050": positive_050,
            "best_iou": round(best_iou, 4),
            "processing_time": round(elapsed, 4),
        })

        print(
            f"[{index:02d}/20] {filename} | "
            f"Proposals={len(candidates):3d} | "
            f"Positive@.30={positive_030:3d} | "
            f"Positive@.50={positive_050:3d} | "
            f"BestIoU={best_iou:.3f}"
        )

    # =================================================
    # SAVE DATASET
    # =================================================

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(all_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # =================================================
    # DATASET SUMMARY
    # =================================================

    total_proposals = len(all_rows)

    total_positive_030 = sum(
        row["label_030"] for row in all_rows
    )

    total_positive_050 = sum(
        row["label_050"] for row in all_rows
    )

    summary = {
        "total_images": len(annotations),
        "total_proposals": total_proposals,
        "feature_columns": FEATURE_COLUMNS,
        "positive_030": total_positive_030,
        "positive_050": total_positive_050,
        "positive_rate_030": round(
            total_positive_030 / total_proposals,
            4
        ),
        "positive_rate_050": round(
            total_positive_050 / total_proposals,
            4
        ),
        "images_with_match_030": sum(
            item["best_iou"] >= 0.30
            for item in image_summaries
        ),
        "images_with_match_050": sum(
            item["best_iou"] >= 0.50
            for item in image_summaries
        ),
        "image_summaries": image_summaries,
    }

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 85)
    print("V11.0 DATASET SUMMARY")
    print("=" * 85)

    print("Images:", len(annotations))
    print("Total proposals:", total_proposals)
    print("Features per proposal:", len(FEATURE_COLUMNS))

    print(
        "Positive proposals @ IoU 0.30:",
        total_positive_030
    )

    print(
        "Positive proposals @ IoU 0.50:",
        total_positive_050
    )

    print(
        "Positive rate @ IoU 0.30:",
        f"{summary['positive_rate_030'] * 100:.2f}%"
    )

    print(
        "Positive rate @ IoU 0.50:",
        f"{summary['positive_rate_050'] * 100:.2f}%"
    )

    print("\nSaved:")
    print(OUTPUT_CSV)
    print(SUMMARY_JSON)

    print("\nV11.0 DATASET PREPARATION COMPLETE")


if __name__ == "__main__":
    main()