import csv
from pathlib import Path
from collections import defaultdict

import cv2

BASE = Path("datasets/navigation_test_v5")
IMAGE_DIR = BASE / "images"
ANNOTATION_FILE = BASE / "annotations/labels_instances.csv"
OUTPUT_DIR = BASE / "visualizations/numbered"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with ANNOTATION_FILE.open(
    "r", newline="", encoding="utf-8"
) as f:
    rows = list(csv.DictReader(f))

grouped = defaultdict(list)

for row in rows:
    grouped[row["image"]].append(row)

for image_name, detections in grouped.items():

    image_path = IMAGE_DIR / image_name
    image = cv2.imread(str(image_path))

    if image is None:
        print("Unable to read:", image_name)
        continue

    for row in detections:
        x1 = int(float(row["x1"]))
        y1 = int(float(row["y1"]))
        x2 = int(float(row["x2"]))
        y2 = int(float(row["y2"]))

        label = (
            f'{row["object"]} #{row["instance_id"]}'
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            2
        )

        text_y = max(20, y1 - 8)

        cv2.putText(
            image,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2
        )

    output_path = OUTPUT_DIR / image_name

    cv2.imwrite(str(output_path), image)

    print(
        image_name,
        "| Numbered detections:",
        len(detections)
    )

print("\nNumbered visualizations completed.")
print("Output folder:", OUTPUT_DIR)