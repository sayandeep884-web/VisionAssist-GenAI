import csv
import math
from pathlib import Path
from PIL import Image, ImageDraw

BASE = Path("datasets/v122_independent_test")
IMAGE_DIR = BASE / "images"
GT_CSV = BASE / "annotations" / "ground_truth.csv"
OUTPUT_DIR = BASE / "review_sheets"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = 4
CELL_WIDTH = 320
CELL_HEIGHT = 280
IMAGE_HEIGHT = 235
PER_PAGE = 16


def main():
    with GT_CSV.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        annotations = list(csv.DictReader(f))

    print("Existing annotations:", len(annotations))

    for start in range(0, len(annotations), PER_PAGE):
        batch = annotations[start:start + PER_PAGE]
        page = start // PER_PAGE + 1

        rows = math.ceil(len(batch) / COLUMNS)

        sheet = Image.new(
            "RGB",
            (
                COLUMNS * CELL_WIDTH,
                rows * CELL_HEIGHT,
            ),
            "white",
        )

        draw = ImageDraw.Draw(sheet)

        for index, annotation in enumerate(batch):
            filename = annotation["image"]
            label = annotation["label"]

            path = IMAGE_DIR / filename

            if not path.exists():
                print("[MISSING]", filename)
                continue

            with Image.open(path) as img:
                img = img.convert("RGB")

                try:
                    x1 = int(float(annotation["x1"]))
                    y1 = int(float(annotation["y1"]))
                    x2 = int(float(annotation["x2"]))
                    y2 = int(float(annotation["y2"]))

                    box_draw = ImageDraw.Draw(img)
                    box_draw.rectangle(
                        (x1, y1, x2, y2),
                        outline="red",
                        width=max(3, img.width // 200),
                    )
                except (ValueError, KeyError):
                    pass

                img.thumbnail(
                    (CELL_WIDTH - 20, IMAGE_HEIGHT - 15)
                )

                col = index % COLUMNS
                row = index // COLUMNS

                x = col * CELL_WIDTH
                y = row * CELL_HEIGHT

                image_x = x + (CELL_WIDTH - img.width) // 2
                image_y = y + (IMAGE_HEIGHT - img.height) // 2

                sheet.paste(img, (image_x, image_y))

                draw.text(
                    (x + 10, y + IMAGE_HEIGHT + 5),
                    filename,
                    fill="black",
                )

                draw.text(
                    (x + 10, y + IMAGE_HEIGHT + 22),
                    label,
                    fill="red",
                )

        output = OUTPUT_DIR / (
            f"existing_annotation_audit_{page:02d}.jpg"
        )

        sheet.save(output, quality=92)
        print("[SAVED]", output)

    print("\nAudit sheets generated successfully.")


if __name__ == "__main__":
    main()