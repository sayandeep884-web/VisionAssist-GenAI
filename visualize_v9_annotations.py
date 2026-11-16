import csv
from pathlib import Path

import cv2
import numpy as np

IMAGE_DIR = Path("datasets/v9_development/images")
CSV_PATH = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)
OUTPUT_PATH = Path(
    "runs/v9_development/annotated_contact_sheet.jpg"
)

CELL_W = 400
CELL_H = 320
HEADER_H = 65

COLS = 4
ROWS = 5

COLORS = {
    "raised_object": (0, 180, 0),
    "flat_marking": (255, 100, 0),
    "shadow": (180, 0, 180),
    "ground_hazard": (0, 0, 255),
}

with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
    annotations = sorted(
        csv.DictReader(f),
        key=lambda row: row["image"]
    )

if len(annotations) != 20:
    raise ValueError(
        f"Expected 20 annotations, found {len(annotations)}"
    )

sheet = np.full(
    (
        ROWS * (CELL_H + HEADER_H),
        COLS * CELL_W,
        3
    ),
    245,
    dtype=np.uint8
)

for index, row in enumerate(annotations):

    filename = row["image"]
    label = row["label"]

    image = cv2.imread(str(IMAGE_DIR / filename))

    if image is None:
        raise FileNotFoundError(filename)

    height, width = image.shape[:2]

    x1 = int(row["x1"])
    y1 = int(row["y1"])
    x2 = int(row["x2"])
    y2 = int(row["y2"])

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise ValueError(
            f"Invalid bounding box: {filename}"
        )

    color = COLORS.get(label, (0, 0, 255))

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        max(2, int(min(width, height) / 250))
    )

    scale = min(
        CELL_W / width,
        CELL_H / height
    )

    resized = cv2.resize(
        image,
        (
            max(1, int(width * scale)),
            max(1, int(height * scale))
        )
    )

    grid_row = index // COLS
    grid_col = index % COLS

    base_x = grid_col * CELL_W
    base_y = grid_row * (CELL_H + HEADER_H)

    cv2.putText(
        sheet,
        filename,
        (base_x + 10, base_y + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (20, 20, 20),
        2
    )

    cv2.putText(
        sheet,
        label,
        (base_x + 10, base_y + 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

    image_x = (
        base_x + (CELL_W - resized.shape[1]) // 2
    )
    image_y = (
        base_y + HEADER_H
        + (CELL_H - resized.shape[0]) // 2
    )

    sheet[
        image_y:image_y + resized.shape[0],
        image_x:image_x + resized.shape[1]
    ] = resized

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

if not cv2.imwrite(str(OUTPUT_PATH), sheet):
    raise RuntimeError("Failed to save contact sheet")

print("\nV9 annotation visualization completed.")
print("Images:", len(annotations))
print("Saved:", OUTPUT_PATH)