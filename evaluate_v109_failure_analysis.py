import csv
import json
from pathlib import Path

import cv2

from evaluate_v104_topk_selection import (
    IMAGE_DIR,
    ANNOTATION_FILE,
    calculate_iou,
    generate_candidate_pool,
    calculate_saliency_map,
    score_box_saliency,
    select_diversity_aware,
)

OUTPUT_DIR = Path("runs/v10_region_proposals")
VISUAL_DIR = OUTPUT_DIR / "v109_diagnostics"

RESULTS_CSV = OUTPUT_DIR / "v109_failure_analysis.csv"
SUMMARY_JSON = OUTPUT_DIR / "v109_summary.json"

TOP_K = 5
IOU_THRESHOLD = 0.30


def box_features(box, saliency_map, image_shape):
    height, width = image_shape[:2]
    x1, y1, x2, y2 = box

    area_ratio = (
        max(0, x2 - x1) * max(0, y2 - y1)
    ) / (height * width)

    return {
        "area_ratio": float(area_ratio),
        "saliency": score_box_saliency(box, saliency_map),
        "center_y": ((y1 + y2) / 2) / height,
    }


def draw_panel(image, gt, boxes, title, best_iou):
    panel = image.copy()

    x1, y1, x2, y2 = gt
    cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 0, 255), 3)

    for rank, box in enumerate(boxes, 1):
        x1, y1, x2, y2 = box
        cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            panel, str(rank),
            (x1 + 3, max(18, y1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 0), 2
        )

    cv2.rectangle(
        panel, (0, 0),
        (panel.shape[1], 34),
        (25, 25, 25), -1
    )
    cv2.putText(
        panel,
        f"{title} | IoU={best_iou:.3f}",
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 2
    )

    return panel


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)

    with ANNOTATION_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        annotations = list(csv.DictReader(file))

    if len(annotations) != 20:
        raise ValueError(
            f"Expected 20 annotations, found {len(annotations)}"
        )

    rows = []
    failure_counts = {
        "generation_failure": 0,
        "selection_failure": 0,
        "matched": 0,
    }

    print("\nVISIONASSIST V10.9 FAILURE ANALYSIS")
    print("=" * 85)

    for index, annotation in enumerate(annotations, 1):
        filename = annotation["image"]
        category = annotation["label"]

        image = cv2.imread(str(IMAGE_DIR / filename))
        if image is None:
            raise FileNotFoundError(IMAGE_DIR / filename)

        gt = tuple(
            int(float(annotation[key]))
            for key in ("x1", "y1", "x2", "y2")
        )

        pool = generate_candidate_pool(image)
        saliency_map = calculate_saliency_map(image)

        selected = select_diversity_aware(
            pool, saliency_map, image.shape, TOP_K
        )

        best_pool_box = max(
            pool,
            key=lambda box: calculate_iou(box, gt),
            default=None
        )

        best_selected_box = max(
            selected,
            key=lambda box: calculate_iou(box, gt),
            default=None
        )

        pool_iou = (
            calculate_iou(best_pool_box, gt)
            if best_pool_box is not None else 0.0
        )
        selected_iou = (
            calculate_iou(best_selected_box, gt)
            if best_selected_box is not None else 0.0
        )

        if selected_iou >= IOU_THRESHOLD:
            status = "matched"
        elif pool_iou < IOU_THRESHOLD:
            status = "generation_failure"
        else:
            status = "selection_failure"

        failure_counts[status] += 1

        pool_features = (
            box_features(best_pool_box, saliency_map, image.shape)
            if best_pool_box is not None else {}
        )
        selected_features = (
            box_features(best_selected_box, saliency_map, image.shape)
            if best_selected_box is not None else {}
        )

        row = {
            "image": filename,
            "category": category,
            "status": status,
            "pool_count": len(pool),
            "pool_best_iou": round(pool_iou, 4),
            "top5_best_iou": round(selected_iou, 4),
            "iou_gap": round(pool_iou - selected_iou, 4),
            "pool_area_ratio": pool_features.get("area_ratio", 0),
            "selected_area_ratio": selected_features.get("area_ratio", 0),
            "pool_saliency": pool_features.get("saliency", 0),
            "selected_saliency": selected_features.get("saliency", 0),
            "pool_center_y": pool_features.get("center_y", 0),
            "selected_center_y": selected_features.get("center_y", 0),
            "pool_best_box": json.dumps(best_pool_box),
            "top5_best_box": json.dumps(best_selected_box),
            "selected_boxes": json.dumps(selected),
        }
        rows.append(row)

        if status != "matched":
            panel_original = draw_panel(
                image, gt, [], "Ground truth", 1.0
            )
            panel_pool = draw_panel(
                image, gt,
                [best_pool_box] if best_pool_box else [],
                "Best full-pool", pool_iou
            )
            panel_selected = draw_panel(
                image, gt, selected,
                "Selected Top-5", selected_iou
            )

            comparison = cv2.hconcat([
                panel_original,
                panel_pool,
                panel_selected
            ])

            cv2.imwrite(
                str(VISUAL_DIR / filename),
                comparison
            )

        print(
            f"[{index:02d}/20] {filename} | "
            f"Pool={pool_iou:.3f} | "
            f"Top5={selected_iou:.3f} | "
            f"Gap={pool_iou - selected_iou:.3f} | "
            f"{status}"
        )

    with RESULTS_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    failures = [
        row for row in rows
        if row["status"] != "matched"
    ]

    summary = {
        "total_images": len(rows),
        "iou_threshold": IOU_THRESHOLD,
        "failure_counts": failure_counts,
        "average_iou_gap_all": round(
            sum(row["iou_gap"] for row in rows) / len(rows), 4
        ),
        "average_iou_gap_failures": round(
            sum(row["iou_gap"] for row in failures) / len(failures), 4
        ) if failures else 0.0,
        "failures": failures,
    }

    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 85)
    print("V10.9 SUMMARY")
    print("=" * 85)

    for status, count in failure_counts.items():
        print(f"{status:<24}: {count}")

    print(
        f"\nAverage IoU gap (all): "
        f"{summary['average_iou_gap_all']:.4f}"
    )
    print(
        f"Average IoU gap (failures): "
        f"{summary['average_iou_gap_failures']:.4f}"
    )

    print("\nResults saved:")
    print(RESULTS_CSV)
    print(SUMMARY_JSON)
    print("Visualizations:", VISUAL_DIR)

    print("\nV10.9 EVALUATION COMPLETE")


if __name__ == "__main__":
    main()