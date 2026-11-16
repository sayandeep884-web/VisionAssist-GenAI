from pathlib import Path

import cv2
import numpy as np

INPUT_DIR = Path("runs/v8_validation/error_crops")
OUTPUT_PATH = Path("runs/v8_validation/v8_error_contact_sheet.jpg")

CASES = [
    ("validation_08.jpg", "Zebra crossing", "flat_marking"),
    ("validation_09.jpg", "Painted arrow", "flat_marking"),
    ("validation_13.jpg", "Shadow", "uncertain"),
    ("validation_14.jpg", "Puddle", "uncertain"),
]

CELL_WIDTH = 600
CELL_HEIGHT = 450
HEADER_HEIGHT = 85

sheet = np.full(
    (2 * (CELL_HEIGHT + HEADER_HEIGHT), 2 * CELL_WIDTH, 3),
    245,
    dtype=np.uint8
)

for index, (filename, subject, expected) in enumerate(CASES):

    image = cv2.imread(str(INPUT_DIR / filename))

    if image is None:
        raise FileNotFoundError(INPUT_DIR / filename)

    image_height, image_width = image.shape[:2]

    scale = min(
        CELL_WIDTH / image_width,
        CELL_HEIGHT / image_height
    )

    resized = cv2.resize(
        image,
        (
            int(image_width * scale),
            int(image_height * scale)
        )
    )

    row = index // 2
    col = index % 2

    x = col * CELL_WIDTH
    y = row * (CELL_HEIGHT + HEADER_HEIGHT)

    cv2.putText(
        sheet,
        f"{filename} - {subject}",
        (x + 12, y + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (30, 30, 30),
        2
    )

    cv2.putText(
        sheet,
        f"Actual: {expected} | Predicted: raised_object",
        (x + 12, y + 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 0, 180),
        2
    )

    image_x = x + (CELL_WIDTH - resized.shape[1]) // 2
    image_y = y + HEADER_HEIGHT + (
        CELL_HEIGHT - resized.shape[0]
    ) // 2

    sheet[
        image_y:image_y + resized.shape[0],
        image_x:image_x + resized.shape[1]
    ] = resized

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

if not cv2.imwrite(str(OUTPUT_PATH), sheet):
    raise RuntimeError("Failed to save contact sheet")

print("Contact sheet saved:", OUTPUT_PATH)

