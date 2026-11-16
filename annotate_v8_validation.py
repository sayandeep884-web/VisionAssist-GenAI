import cv2
import csv
from pathlib import Path

IMAGE_DIR = Path("datasets/v8_validation/images")
OUTPUT_CSV = Path(
    "datasets/v8_validation/annotations/ground_truth.csv"
)

# Labels must be assigned before running Moondream.
# "uncertain" is used for the shadow/puddle examples,
# which are outside the raised-object / painted-marking pair.
EXPECTED_LABELS = {
    "validation_01.jpg": "raised_object",
    "validation_02.jpg": "raised_object",
    "validation_03.jpg": "raised_object",
    "validation_04.jpg": "raised_object",
    "validation_05.jpg": "raised_object",
    "validation_06.jpg": "raised_object",
    "validation_07.jpg": "flat_marking",
    "validation_08.jpg": "flat_marking",
    "validation_09.jpg": "flat_marking",
    "validation_10.jpg": "raised_object",
    "validation_11.jpg": "raised_object",
    "validation_12.jpg": "raised_object",
    "validation_13.jpg": "uncertain",
    "validation_14.jpg": "uncertain",
    "validation_15.jpg": "raised_object",
}

DISPLAY_MAX_W = 1100
DISPLAY_MAX_H = 750

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

existing = {}

if OUTPUT_CSV.exists():
    with OUTPUT_CSV.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            existing[row["image"]] = row


def save_annotations():
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image", "label",
                "x1", "y1", "x2", "y2"
            ]
        )
        writer.writeheader()

        for name in sorted(existing):
            writer.writerow(existing[name])


for image_name, label in EXPECTED_LABELS.items():

    if image_name in existing:
        print(f"Skipping already annotated: {image_name}")
        continue

    path = IMAGE_DIR / image_name
    image = cv2.imread(str(path))

    if image is None:
        print(f"Could not open: {path}")
        continue

    height, width = image.shape[:2]

    scale = min(
        DISPLAY_MAX_W / width,
        DISPLAY_MAX_H / height,
        1.0
    )

    display_w = round(width * scale)
    display_h = round(height * scale)

    display = cv2.resize(
        image,
        (display_w, display_h)
    )

    print(f"\nImage: {image_name}")
    print(f"Expected label: {label}")
    print("Draw a box around the intended target.")
    print("Press ENTER or SPACE to confirm.")
    print("Press C to cancel the selection.")

    roi = cv2.selectROI(
        "V8 Ground Truth Annotation",
        display,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    x, y, w, h = roi

    if w == 0 or h == 0:
        print("No box selected. Stopping.")
        break

    x1 = max(0, round(x / scale))
    y1 = max(0, round(y / scale))
    x2 = min(width, round((x + w) / scale))
    y2 = min(height, round((y + h) / scale))

    existing[image_name] = {
        "image": image_name,
        "label": label,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }

    save_annotations()

    print(f"Saved: {image_name} -> {label}")
    print(f"Bounding box: ({x1}, {y1}, {x2}, {y2})")

print("\nAnnotation session finished.")
print(f"Saved annotations: {len(existing)}/15")
print(f"CSV: {OUTPUT_CSV}")
