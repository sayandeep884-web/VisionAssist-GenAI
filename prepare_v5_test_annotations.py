import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


IMAGE_DIR = Path("datasets/navigation_test_v5/images")
ANNOTATION_DIR = Path("datasets/navigation_test_v5/annotations")
VISUALIZATION_DIR = Path("datasets/navigation_test_v5/visualizations")

MODEL_PATH = "models/yolo11n.pt"
CONFIDENCE = 0.25

ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)

images = sorted(IMAGE_DIR.glob("*.jpg"))

if not images:
    raise RuntimeError("No test images found.")

rows = []

for index, image_path in enumerate(images, start=1):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Skipping unreadable image:", image_path.name)
        continue

    results = model.predict(
        source=image,
        conf=CONFIDENCE,
        verbose=False
    )

    result = results[0]
    annotated = result.plot()

    output_path = (
        VISUALIZATION_DIR /
        f"{image_path.stem}_detections.jpg"
    )

    cv2.imwrite(str(output_path), annotated)

    class_counts = {}

    for box in result.boxes:

        class_id = int(box.cls.item())
        class_name = model.names[class_id]

        class_counts[class_name] = (
            class_counts.get(class_name, 0) + 1
        )

        instance_id = class_counts[class_name]

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        rows.append({
            "image": image_path.name,
            "object": class_name,
            "instance_id": instance_id,
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2),
            "confidence": round(float(box.conf.item()), 4),
            "relevance_label": "",
            "review_status": "pending"
        })

    print(
        f"[{index}/{len(images)}]",
        image_path.name,
        "| Detections:",
        len(result.boxes)
    )


OUTPUT_CSV = ANNOTATION_DIR / "labels_instances.csv"

fieldnames = [
    "image",
    "object",
    "instance_id",
    "x1", "y1", "x2", "y2",
    "confidence",
    "relevance_label",
    "review_status"
]

with OUTPUT_CSV.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)


print("\nPreparation completed.")
print("Images:", len(images))
print("YOLO detections:", len(rows))
print("Annotation CSV:", OUTPUT_CSV)
print("Visualizations:", VISUALIZATION_DIR)
