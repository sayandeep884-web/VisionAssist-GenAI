import csv
from pathlib import Path

import cv2

IMAGE_DIR = Path("datasets/v8_validation/images")
GT_CSV = Path("datasets/v8_validation/annotations/ground_truth.csv")
OUTPUT_DIR = Path("runs/v8_validation/error_crops")

ERROR_IMAGES = {
    "validation_08.jpg",
    "validation_09.jpg",
    "validation_13.jpg",
    "validation_14.jpg",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with GT_CSV.open("r", newline="", encoding="utf-8") as f:
    annotations = list(csv.DictReader(f))

for row in annotations:

    image_name = row["image"]

    if image_name not in ERROR_IMAGES:
        continue

    image = cv2.imread(str(IMAGE_DIR / image_name))

    if image is None:
        print("Could not read:", image_name)
        continue

    height, width = image.shape[:2]

    x1 = int(row["x1"])
    y1 = int(row["y1"])
    x2 = int(row["x2"])
    y2 = int(row["y2"])

    box_width = x2 - x1
    box_height = y2 - y1

    # Same 100% padding as frozen V8 analyzer
    pad_x = max(20, int(box_width * 1.00))
    pad_y = max(20, int(box_height * 1.00))

    left = max(0, x1 - pad_x)
    top = max(0, y1 - pad_y)
    right = min(width, x2 + pad_x)
    bottom = min(height, y2 + pad_y)

    crop = image[top:bottom, left:right]

    if crop.size == 0:
        print("Empty crop:", image_name)
        continue

    output_path = OUTPUT_DIR / image_name

    cv2.imwrite(str(output_path), crop)

    print("Saved:", output_path)
    print("Crop dimensions:", crop.shape[1], "x", crop.shape[0])

print("\nV8 error crop visualization completed.")
