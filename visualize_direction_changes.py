import cv2
from pathlib import Path
from ultralytics import YOLO
import numpy as np

model = YOLO("models/yolo11n.pt")

IMAGE_DIR = Path("datasets/coco_eval/images/val")
LABEL_DIR = Path("datasets/coco_eval/labels/val")
OUTPUT_DIR = Path("runs/direction_change_visuals")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_NAMES = [
    "000000039405.jpg",
    "000000137727.jpg",
    "000000477805.jpg",
]

CLASS_THRESHOLDS = {
    "person": 0.35,
    "chair": 0.25,
    "backpack": 0.30,
    "suitcase": 0.30,
    "bottle": 0.30,
    "couch": 0.30,
}

BASELINE_THRESHOLD = 0.50
PREDICTION_THRESHOLD = 0.01
IOU_THRESHOLD = 0.50


def draw_box(image, box, color, label, thickness=2):
    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


def create_panels(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not load: {image_path}")
        return None

    height, width = image.shape[:2]

    results = model.predict(
        source=image,
        conf=PREDICTION_THRESHOLD,
        verbose=False
    )

    baseline_image = image.copy()
    custom_image = image.copy()
    ground_truth_image = image.copy()

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            coordinates = box.xyxy[0].tolist()

            # Baseline: global confidence 0.50
            if confidence >= BASELINE_THRESHOLD:
                draw_box(
                    baseline_image,
                    coordinates,
                    (0, 0, 255),
                    f"{class_name} {confidence:.2f}"
                )

            # Class-specific confidence
            threshold = CLASS_THRESHOLDS.get(
                class_name,
                BASELINE_THRESHOLD
            )

            if confidence >= threshold:
                draw_box(
                    custom_image,
                    coordinates,
                    (255, 0, 0),
                    f"{class_name} {confidence:.2f}"
                )

    # Draw ground-truth boxes in green
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            values = line.split()

            if len(values) < 5:
                continue

            class_id = int(values[0])
            cx, cy, bw, bh = map(float, values[1:5])

            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height

            class_name = model.names[class_id]

            draw_box(
                ground_truth_image,
                [x1, y1, x2, y2],
                (0, 180, 0),
                f"GT: {class_name}"
            )

    panels = []

    for panel, title in [
        (baseline_image, "Baseline 0.50"),
        (custom_image, "Class-specific"),
        (ground_truth_image, "Ground truth"),
    ]:
        cv2.putText(
            panel,
            title,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 0),
            2
        )
        panels.append(panel)

    combined = np.hstack(panels)

    # Resize for easier viewing
    combined = cv2.resize(
        combined,
        (1800, int(combined.shape[0] * 1800 / combined.shape[1]))
    )

    output_path = OUTPUT_DIR / f"{image_path.stem}_comparison.jpg"
    cv2.imwrite(str(output_path), combined)

    print(f"Saved: {output_path}")


for name in IMAGE_NAMES:
    create_panels(IMAGE_DIR / name)

print("\nVisual comparisons completed.")