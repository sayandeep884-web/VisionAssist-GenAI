import csv
from pathlib import Path

import cv2

BASE = Path("datasets/v1355_hazard_collection")
STAGE = BASE / "staging/downloads/v1666"
OUTPUT = BASE / "staging/annotations_pending_review/raised_object/v1666_chair_boxes.csv"

IMAGE_IDS = ["CH027", "CH028"]
OBJECT_CLASS = "chair"

annotations = []

for image_id in IMAGE_IDS:
    image_path = STAGE / f"{image_id}.jpg"

    if not image_path.is_file():
        print(f"Missing image: {image_path}")
        raise SystemExit(1)

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Cannot open {image_path}")

    height, width = image.shape[:2]

    # Resize display only. Original image is unchanged.
    scale = min(1.0, 1000 / width, 700 / height)
    display = cv2.resize(
        image,
        (round(width * scale), round(height * scale))
    )

    print(f"\nAnnotating {image_id}")
    print("Draw a box around the chair.")
    print("Press ENTER or SPACE to confirm the selection.")
    print("Press C to cancel and redraw.")

    window = f"VisionAssist V16.66 - {image_id}"

    x, y, w, h = cv2.selectROI(
        window,
        display,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w <= 0 or h <= 0:
        print(f"No valid box selected for {image_id}")
        raise SystemExit(1)

    # Convert display coordinates to original resolution.
    x1 = max(0, round(x / scale))
    y1 = max(0, round(y / scale))
    x2 = min(width, round((x + w) / scale))
    y2 = min(height, round((y + h) / scale))

    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid box for {image_id}")

    annotations.append({
        "image_id": image_id,
        "object_class": OBJECT_CLASS,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2
    })

    print(f"Saved in memory: {image_id} -> {(x1, y1, x2, y2)}")

# Never overwrite an existing annotation file.
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "x", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_id", "object_class",
            "x1", "y1", "x2", "y2"
        ]
    )
    writer.writeheader()
    writer.writerows(annotations)

print("\n" + "=" * 50)
print("V16.66 CHAIR ANNOTATION COMPLETE")
print("=" * 50)
print("Images annotated:", len(annotations))
print("Bounding boxes:", len(annotations))
print("Annotation file:", OUTPUT)
print("Main dataset modified: NO")
print("Import authorized: NO")
