import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE = Path("datasets/v122_independent_test")
IMAGE_DIR = BASE / "images"
CSV_PATH = BASE / "v122_category_review.csv"
OUTPUT_DIR = BASE / "review_sheets"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = 4
CELL_WIDTH = 300
IMAGE_HEIGHT = 220
LABEL_HEIGHT = 40
CELL_HEIGHT = IMAGE_HEIGHT + LABEL_HEIGHT
ROWS_PER_PAGE = 4
PER_PAGE = COLUMNS * ROWS_PER_PAGE


def get_images():
    with CSV_PATH.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    return [
        row["image"]
        for row in rows
        if row["status"] == "needs_review"
        and row["predicted_category"] != "raised_object"
    ]


def create_sheet(images, page_number):
    rows = math.ceil(len(images) / COLUMNS)

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, rows * CELL_HEIGHT),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for index, filename in enumerate(images):
        path = IMAGE_DIR / filename

        if not path.exists():
            continue

        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail(
                (CELL_WIDTH - 20, IMAGE_HEIGHT - 20)
            )

            col = index % COLUMNS
            row = index // COLUMNS

            x = col * CELL_WIDTH
            y = row * CELL_HEIGHT

            image_x = x + (CELL_WIDTH - image.width) // 2
            image_y = y + (IMAGE_HEIGHT - image.height) // 2

            sheet.paste(image, (image_x, image_y))

            draw.text(
                (x + 12, y + IMAGE_HEIGHT + 8),
                filename,
                fill="black",
            )

    output = OUTPUT_DIR / (
        f"remaining_categories_review_{page_number:02d}.jpg"
    )

    sheet.save(output, quality=92)
    print("[SAVED]", output)


def main():
    images = get_images()

    print("Images requiring review:", len(images))

    for start in range(0, len(images), PER_PAGE):
        page = start // PER_PAGE + 1

        create_sheet(
            images[start:start + PER_PAGE],
            page,
        )

    print("\nReview sheets created successfully.")


if __name__ == "__main__":
    main()
