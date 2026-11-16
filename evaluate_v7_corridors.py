import csv
import json
from pathlib import Path

import cv2
import numpy as np

from computer_vision.detector import detect_objects


IMAGE_DIR = Path("datasets/navigation_test_v5/images")
ANNOTATION_DIR = Path(
    "datasets/navigation_test_v5/corridor_annotations"
)

OUTPUT_DIR = Path("runs/v7_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGES = [
    "outdoor_02.jpg",
    "outdoor_04.jpg",
    "outdoor_23.jpg",
    "outdoor_27.jpg",
]


def calculate_overlap(box, mask):
    height, width = mask.shape

    x1, y1, x2, y2 = box

    x1 = max(0, min(width, int(np.floor(x1))))
    x2 = max(0, min(width, int(np.ceil(x2))))
    y1 = max(0, min(height, int(np.floor(y1))))
    y2 = max(0, min(height, int(np.ceil(y2))))

    if x2 <= x1 or y2 <= y1:
        return 0.0

    region = mask[y1:y2, x1:x2]

    return float(np.count_nonzero(region) / region.size)


def bottom_center_inside(box, mask):
    height, width = mask.shape

    x1, y1, x2, y2 = box

    cx = max(
        0, min(width - 1, int((x1 + x2) / 2))
    )
    cy = max(
        0, min(height - 1, int(y2) - 1)
    )

    return bool(mask[cy, cx] > 0)


def main():
    results = []

    for image_name in IMAGES:
        image_path = IMAGE_DIR / image_name
        annotation_path = (
            ANNOTATION_DIR / f"{Path(image_name).stem}.json"
        )

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        height, width = image.shape[:2]

        with annotation_path.open(
            "r", encoding="utf-8"
        ) as f:
            annotation = json.load(f)

        if (
            annotation["image_width"] != width
            or annotation["image_height"] != height
        ):
            raise ValueError(
                f"Annotation size mismatch: {image_name}"
            )

        points = np.array(
            annotation["points"], dtype=np.int32
        )

        mask = np.zeros(
            (height, width), dtype=np.uint8
        )

        cv2.fillPoly(mask, [points], 255)

        detections = detect_objects(
            str(image_path),
            confidence=0.25
        )

        print(f"\n{image_name}")
        print("-" * 65)

        for index, detection in enumerate(
            detections, start=1
        ):
            overlap = calculate_overlap(
                detection["box"], mask
            )

            contact = bottom_center_inside(
                detection["box"], mask
            )

            row = {
                "image": image_name,
                "detection_index": index,
                "object": detection["object"],
                "confidence": round(
                    detection["confidence"], 4
                ),
                "corridor_overlap": round(overlap, 4),
                "bottom_center_inside": contact,
            }

            results.append(row)

            print(
                f"{detection['object']:<16} "
                f"overlap={overlap:.4f} "
                f"contact={contact}"
            )

    output_path = (
        OUTPUT_DIR / "corridor_feature_results.csv"
    )

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 65)
    print("Total detections:", len(results))
    print("Bottom-center inside:", sum(
        row["bottom_center_inside"] for row in results
    ))
    print("Bottom-center outside:", sum(
        not row["bottom_center_inside"] for row in results
    ))
    print("Results saved:", output_path)


if __name__ == "__main__":
    main()