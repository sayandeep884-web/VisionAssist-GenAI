import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2

from evaluate_v104_topk_selection import (
    IMAGE_DIR,
    ANNOTATION_FILE,
    calculate_iou,
    sliding_window_proposals,
    contour_proposals,
    non_maximum_suppression,
    calculate_saliency_map,
    select_diversity_aware,
    NMS_THRESHOLD,
)

OUTPUT_DIR = Path("runs/v10_region_proposals")
VISUAL_DIR = OUTPUT_DIR / "v105_diagnostics"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = OUTPUT_DIR / "v105_results.csv"
SUMMARY_JSON = OUTPUT_DIR / "v105_summary.json"

THRESHOLDS = [0.30, 0.50]


def box_area(box):
    return max(0, box[2] - box[0]) * max(
        0, box[3] - box[1]
    )


def best_match(proposals, ground_truth):
    if not proposals:
        return 0.0, None

    box = max(
        proposals,
        key=lambda b: calculate_iou(b, ground_truth)
    )

    return calculate_iou(box, ground_truth), box


def classify_failure(pool_iou, shortlist_iou, top5_iou, threshold):
    if top5_iou >= threshold:
        return "matched"

    if pool_iou < threshold:
        return "generation_failure"

    if shortlist_iou < threshold:
        return "shortlist_failure"

    return "top5_ranking_failure"


def draw_box(image, box, color, label):
    if box is None:
        return

    x1, y1, x2, y2 = box

    cv2.rectangle(
        image, (x1, y1), (x2, y2), color, 2
    )

    cv2.putText(
        image,
        label,
        (x1 + 3, max(18, y1 + 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


with ANNOTATION_FILE.open(
    "r", newline="", encoding="utf-8-sig"
) as file:
    annotations = list(csv.DictReader(file))


results = []

print("\nVISIONASSIST V10.5 FAILURE DIAGNOSIS")
print("=" * 76)

for index, annotation in enumerate(annotations, start=1):

    filename = annotation["image"]
    category = annotation["label"]

    image = cv2.imread(str(IMAGE_DIR / filename))

    if image is None:
        raise FileNotFoundError(IMAGE_DIR / filename)

    ground_truth = tuple(
        int(float(annotation[key]))
        for key in ("x1", "y1", "x2", "y2")
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)

    windows = sliding_window_proposals(image)
    contours = contour_proposals(image, edges)

    pool = non_maximum_suppression(
        windows + contours,
        NMS_THRESHOLD
    )

    # Same area-based ordering used in V10.4.
    pool.sort(key=box_area, reverse=True)

    shortlist = pool[:20]

    saliency_map = calculate_saliency_map(image)

    top5 = select_diversity_aware(
        shortlist,
        saliency_map,
        image.shape,
        5
    )

    pool_iou, pool_box = best_match(
        pool, ground_truth
    )

    shortlist_iou, shortlist_box = best_match(
        shortlist, ground_truth
    )

    top5_iou, top5_box = best_match(
        top5, ground_truth
    )

    row = {
        "image": filename,
        "category": category,
        "pool_candidates": len(pool),
        "pool_best_iou": round(pool_iou, 4),
        "top20_best_iou": round(shortlist_iou, 4),
        "top5_best_iou": round(top5_iou, 4),
        "failure_030": classify_failure(
            pool_iou, shortlist_iou, top5_iou, 0.30
        ),
        "failure_050": classify_failure(
            pool_iou, shortlist_iou, top5_iou, 0.50
        ),
    }

    results.append(row)

    # Visualization: three panels, each showing the
    # best candidate from one selection stage.
    panels = []

    for title, box, iou in [
        ("Full candidate pool", pool_box, pool_iou),
        ("Top-20 shortlist", shortlist_box, shortlist_iou),
        ("Diversity Top-5", top5_box, top5_iou),
    ]:

        panel = image.copy()

        draw_box(
            panel, ground_truth, (0, 0, 255), "GT"
        )

        draw_box(
            panel, box, (0, 255, 0), "Best"
        )

        cv2.putText(
            panel,
            f"{title} | IoU={iou:.3f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            3
        )

        cv2.putText(
            panel,
            f"{title} | IoU={iou:.3f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            1
        )

        panels.append(panel)

    visualization = cv2.hconcat(panels)

    cv2.imwrite(
        str(VISUAL_DIR / filename),
        visualization
    )

    print(
        f"[{index:02d}/{len(annotations)}] "
        f"{filename} | "
        f"Pool={pool_iou:.3f} | "
        f"Top20={shortlist_iou:.3f} | "
        f"Top5={top5_iou:.3f} | "
        f"Failure@.30={row['failure_030']}"
    )


# =====================================================
# SAVE RESULTS
# =====================================================

with RESULTS_CSV.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)


summary = {
    "total_images": len(results),
    "thresholds": {},
    "category_results": {},
}

for threshold in THRESHOLDS:

    suffix = "030" if threshold == 0.30 else "050"
    key = f"failure_{suffix}"

    counts = defaultdict(int)

    for row in results:
        counts[row[key]] += 1

    summary["thresholds"][str(threshold)] = dict(counts)

for category in sorted(
    set(row["category"] for row in results)
):

    subset = [
        row for row in results
        if row["category"] == category
    ]

    summary["category_results"][category] = {
        "images": len(subset),
        "pool_recall_030": sum(
            row["pool_best_iou"] >= 0.30
            for row in subset
        ),
        "top20_recall_030": sum(
            row["top20_best_iou"] >= 0.30
            for row in subset
        ),
        "top5_recall_030": sum(
            row["top5_best_iou"] >= 0.30
            for row in subset
        ),
    }

with SUMMARY_JSON.open(
    "w", encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)


print("\n" + "=" * 76)
print("V10.5 SUMMARY")
print("=" * 76)

for threshold, counts in summary["thresholds"].items():

    print(f"\nIoU threshold: {threshold}")

    for status in [
        "matched",
        "generation_failure",
        "shortlist_failure",
        "top5_ranking_failure",
    ]:
        print(
            f"  {status:<23}: {counts.get(status, 0)}"
        )

print("\nCategory-wise recall @ IoU 0.30")

for category, item in summary["category_results"].items():

    print(
        f"  {category:<15} "
        f"Pool={item['pool_recall_030']}/5 | "
        f"Top20={item['top20_recall_030']}/5 | "
        f"Top5={item['top5_recall_030']}/5"
    )

print("\nResults saved:")
print(RESULTS_CSV)
print(SUMMARY_JSON)
print("Visualizations:", VISUAL_DIR)
print("\nV10.5 EVALUATION COMPLETE")