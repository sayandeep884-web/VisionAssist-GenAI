import csv
import cv2
from pathlib import Path
from ultralytics import YOLO

IMAGE_DIR = Path("datasets/coco_eval/images/val")
CSV_FILE = Path("runs/runtime_threshold_comparison.csv")
OUTPUT_DIR = Path("runs/changed_cases_visual")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO("models/yolo11n.pt")

# Find images where navigation directions differ
data = {}

with open(CSV_FILE, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        image = row["image"]
        threshold = float(row["threshold"])

        data.setdefault(image, {})[threshold] = row

changed_images = [
    image for image, results in data.items()
    if results[0.25]["direction"] != results[0.50]["direction"]
]

print("Changed images:", len(changed_images))

for image_name in changed_images:

    image_path = IMAGE_DIR / image_name

    result_025 = model.predict(
        source=str(image_path),
        conf=0.25,
        verbose=False
    )[0]

    result_050 = model.predict(
        source=str(image_path),
        conf=0.50,
        verbose=False
    )[0]

    panel_025 = result_025.plot()
    panel_050 = result_050.plot()

    height = min(panel_025.shape[0], panel_050.shape[0])

    def resize_height(img, target_height):
        width = int(img.shape[1] * target_height / img.shape[0])
        return cv2.resize(img, (width, target_height))

    panel_025 = resize_height(panel_025, height)
    panel_050 = resize_height(panel_050, height)

    combined = cv2.hconcat([panel_025, panel_050])

    cv2.putText(
        combined,
        "CONFIDENCE 0.25",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    offset = panel_025.shape[1]

    cv2.putText(
        combined,
        "CONFIDENCE 0.50",
        (offset + 15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    output_path = OUTPUT_DIR / image_name

    cv2.imwrite(str(output_path), combined)

    print("Saved:", output_path)

print("\nVisual comparison completed.")
