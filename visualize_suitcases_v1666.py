import csv
import cv2
from pathlib import Path

BASE = Path("datasets/v1355_hazard_collection")

STAGE = BASE / "staging/downloads/v1666"

ANNOTATIONS = BASE / (
    "staging/annotations_pending_review/"
    "raised_object/v1666_suitcase_boxes.csv"
)

OUTPUT = STAGE / "suitcase_annotation_preview.jpg"

MAX_WIDTH = 420
MAX_HEIGHT = 500

with ANNOTATIONS.open(
    newline="", encoding="utf-8-sig"
) as file:
    rows = list(csv.DictReader(file))

expected_ids = {"SC027", "SC028", "SC029"}

if len(rows) != 3 or {
    row["image_id"] for row in rows
} != expected_ids:
    raise ValueError("Expected exactly three suitcase annotations")

previews = []

for row in rows:

    image_id = row["image_id"]

    image_path = STAGE / f"{image_id}_preview.jpg"

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    height, width = image.shape[:2]

    x1, y1, x2, y2 = [
        int(row[key])
        for key in ("x1", "y1", "x2", "y2")
    ]

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise ValueError(f"Invalid box for {image_id}")

    # Draw bounding box at original resolution
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        5
    )

    cv2.putText(
        image,
        image_id + " | suitcase",
        (max(5, x1), max(30, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        3
    )

    # Resize for contact sheet
    scale = min(
        MAX_WIDTH / width,
        MAX_HEIGHT / height
    )

    resized = cv2.resize(
        image,
        (
            round(width * scale),
            round(height * scale)
        ),
        interpolation=cv2.INTER_AREA
    )

    # Consistent preview panel
    panel = 255 * __import__("numpy").ones(
        (550, 460, 3),
        dtype="uint8"
    )

    px = (460 - resized.shape[1]) // 2
    py = 15

    panel[
        py:py + resized.shape[0],
        px:px + resized.shape[1]
    ] = resized

    cv2.putText(
        panel,
        image_id,
        (20, 535),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

    previews.append(panel)

contact_sheet = cv2.hconcat(previews)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preview already exists: {OUTPUT}"
    )

if not cv2.imwrite(str(OUTPUT), contact_sheet):
    raise RuntimeError("Failed to save preview")

print("=" * 55)
print("V16.66 SUITCASE ANNOTATION PREVIEW")
print("=" * 55)
print("Images:", len(rows))
print("Preview:", OUTPUT)
print("Main dataset modified: NO")
print("Status: PENDING VISUAL REVIEW")
