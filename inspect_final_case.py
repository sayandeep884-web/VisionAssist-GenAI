from ultralytics import YOLO
from pathlib import Path

model = YOLO("models/yolo11n.pt")

image_path = Path(
    "datasets/coco_eval/images/val/000000477805.jpg"
)

for confidence in [0.25, 0.50]:

    print(f"\nCONFIDENCE: {confidence}")
    print("-" * 40)

    result = model.predict(
        source=str(image_path),
        conf=confidence,
        verbose=False
    )[0]

    if len(result.boxes) == 0:
        print("No detections")
        continue

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        score = float(box.conf[0])
        coordinates = box.xyxy[0].tolist()

        print(
            f"{class_name}: "
            f"{score:.3f}, "
            f"box={coordinates}"
        )