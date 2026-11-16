import csv
from pathlib import Path

import cv2

# =====================================================
# CONFIGURATION
# =====================================================

IMAGE_DIR = Path("datasets/v9_development/images")

ANNOTATION_DIR = Path(
    "datasets/v9_development/annotations"
)

CSV_PATH = ANNOTATION_DIR / "ground_truth.csv"

MAX_DISPLAY_WIDTH = 1100
MAX_DISPLAY_HEIGHT = 750

ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# EXPECTED CATEGORIES
# =====================================================

LABELS = {
    **{f"v9_{i:02d}.jpg": "raised_object"
       for i in range(1, 6)},

    **{f"v9_{i:02d}.jpg": "flat_marking"
       for i in range(6, 11)},

    **{f"v9_{i:02d}.jpg": "shadow"
       for i in range(11, 16)},

    **{f"v9_{i:02d}.jpg": "ground_hazard"
       for i in range(16, 21)},
}

FIELDS = [
    "image",
    "label",
    "x1",
    "y1",
    "x2",
    "y2",
]

# =====================================================
# LOAD EXISTING ANNOTATIONS
# =====================================================

annotations = {}

if CSV_PATH.exists():
    with CSV_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f):
            annotations[row["image"]] = row

print("\nVISIONASSIST V9 ANNOTATION")
print("=" * 55)
print("Existing annotations:", len(annotations))
print("Total images:", len(LABELS))
print("=" * 55)

# =====================================================
# ANNOTATION LOOP
# =====================================================

for index, (filename, label) in enumerate(
    LABELS.items(), start=1
):

    if filename in annotations:
        print(f"[{index}/20] Skipping {filename}")
        continue

    image_path = IMAGE_DIR / filename

    image = cv2.imread(str(image_path))

    if image is None:
        print("Cannot read:", image_path)
        continue

    height, width = image.shape[:2]

    scale = min(
        MAX_DISPLAY_WIDTH / width,
        MAX_DISPLAY_HEIGHT / height,
        1.0
    )

    display_width = max(1, int(width * scale))
    display_height = max(1, int(height * scale))

    display = cv2.resize(
        image,
        (display_width, display_height)
    )

    window_name = f"V9 Annotation: {filename}"

    print(f"\n[{index}/20] {filename}")
    print("Expected category:", label)
    print("Draw a box around the target region.")
    print("Press ENTER or SPACE to confirm.")
    print("Press C to cancel and retry.")

    while True:

        roi = cv2.selectROI(
            window_name,
            display,
            showCrosshair=True,
            fromCenter=False
        )

        x, y, w, h = roi

        if w > 0 and h > 0:
            break

        print("No region selected. Try again.")

    cv2.destroyWindow(window_name)

    # Convert display coordinates back to
    # original-image pixel coordinates.

    x1 = max(0, round(x / scale))
    y1 = max(0, round(y / scale))

    x2 = min(width, round((x + w) / scale))
    y2 = min(height, round((y + h) / scale))

    annotations[filename] = {
        "image": filename,
        "label": label,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }

    # Save after every image.
    # This allows annotation to resume later.

    with CSV_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        writer.writeheader()

        for name in LABELS:
            if name in annotations:
                writer.writerow(annotations[name])

    print("Saved bounding box:", x1, y1, x2, y2)

cv2.destroyAllWindows()

print("\n" + "=" * 55)
print("V9 ANNOTATION COMPLETED")
print("Annotated images:", len(annotations))
print("Ground truth saved:", CSV_PATH)
print("=" * 55)
