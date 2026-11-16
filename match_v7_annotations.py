import csv
from pathlib import Path

from computer_vision.detector import detect_objects


IMAGE_DIR = Path("datasets/navigation_test_v5/images")

ANNOTATION_CSV = Path(
    "datasets/navigation_test_v5/annotations/labels_instances.csv"
)

OUTPUT_DIR = Path("runs/v7_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "matched_annotations.csv"

IMAGES = [
    "outdoor_02.jpg",
    "outdoor_04.jpg",
    "outdoor_23.jpg",
    "outdoor_27.jpg",
]


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def main():
    with ANNOTATION_CSV.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        annotations = list(csv.DictReader(f))

    results = []
    unmatched = []

    for image_name in IMAGES:
        image_annotations = [
            row for row in annotations
            if row["image"] == image_name
        ]

        detections = detect_objects(
            str(IMAGE_DIR / image_name),
            confidence=0.25
        )

        used_annotations = set()

        for index, detection in enumerate(
            detections, start=1
        ):
            candidates = []

            for ann_index, ann in enumerate(
                image_annotations
            ):
                if ann_index in used_annotations:
                    continue

                if ann["object"] != detection["object"]:
                    continue

                ann_box = [
                    float(ann["x1"]),
                    float(ann["y1"]),
                    float(ann["x2"]),
                    float(ann["y2"]),
                ]

                iou = calculate_iou(
                    detection["box"], ann_box
                )

                candidates.append((iou, ann_index, ann))

            if not candidates:
                unmatched.append(
                    (image_name, detection["object"], index)
                )
                continue

            best_iou, best_index, best_ann = max(
                candidates,
                key=lambda item: item[0]
            )

            if best_iou < 0.50:
                unmatched.append(
                    (image_name, detection["object"], index)
                )
                continue

            used_annotations.add(best_index)

            results.append({
                "image": image_name,
                "detection_index": index,
                "object": detection["object"],
                "instance_id": best_ann["instance_id"],
                "ground_truth": best_ann["relevance_label"],
                "iou": round(best_iou, 4),
            })

        for ann_index, ann in enumerate(image_annotations):
            if ann_index not in used_annotations:
                unmatched.append((
                    image_name,
                    ann["object"],
                    f"annotation:{ann['instance_id']}"
                ))

    if results:
        with OUTPUT_CSV.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(results[0].keys())
            )
            writer.writeheader()
            writer.writerows(results)

    print("\nV7 Annotation Matching")
    print("=" * 50)
    print("Matched instances:", len(results))
    print("Unmatched records:", len(unmatched))

    for item in unmatched:
        print("UNMATCHED:", item)

    print("Saved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
