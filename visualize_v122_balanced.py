import csv
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path("datasets/v122_balanced_candidate")
IMAGE_DIR = BASE / "images"
GT_PATH = BASE / "annotations" / "ground_truth.csv"
OUTPUT = BASE / "review_sheets"

OUTPUT.mkdir(parents=True, exist_ok=True)

COLUMNS = 3
PER_PAGE = 12
CELL_W = 440
CELL_H = 340
IMAGE_W = 420
IMAGE_H = 285

COLORS = {
    "ground_hazard": "#FF3030",
    "raised_object": "#FF8C00",
    "flat_marking": "#0066FF",
    "shadow": "#AA00DD",
}


def load_annotations():
    with GT_PATH.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def main():
    rows = load_annotations()

    # Sort by category, then filename.
    rows.sort(
        key=lambda row: (
            row["label"],
            row["image"]
        )
    )

    print("\nV12.2 VISUAL ANNOTATION AUDIT")
    print("=" * 50)
    print("Annotations:", len(rows))

    for start in range(0, len(rows), PER_PAGE):
        batch = rows[start:start + PER_PAGE]
        page = start // PER_PAGE + 1

        num_rows = math.ceil(len(batch) / COLUMNS)

        sheet = Image.new(
            "RGB",
            (COLUMNS * CELL_W, num_rows * CELL_H),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for index, row in enumerate(batch):
            col = index % COLUMNS
            grid_row = index // COLUMNS

            ox = col * CELL_W
            oy = grid_row * CELL_H

            filename = row["image"]
            label = row["label"]
            path = IMAGE_DIR / filename

            if not path.exists():
                print("[MISSING]", filename)
                continue

            try:
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(
                        source
                    ).convert("RGB")

                original_w, original_h = image.size

                x1 = int(row["x1"])
                y1 = int(row["y1"])
                x2 = int(row["x2"])
                y2 = int(row["y2"])

                image.thumbnail(
                    (IMAGE_W, IMAGE_H)
                )

                scale_x = image.width / original_w
                scale_y = image.height / original_h

                box = [
                    round(x1 * scale_x),
                    round(y1 * scale_y),
                    round(x2 * scale_x),
                    round(y2 * scale_y),
                ]

                color = COLORS.get(label, "red")

                image_draw = ImageDraw.Draw(image)

                image_draw.rectangle(
                    box,
                    outline=color,
                    width=4
                )

                px = ox + (CELL_W - image.width) // 2
                py = oy + 8

                sheet.paste(image, (px, py))

                # Filename and category below image.
                draw.text(
                    (ox + 10, oy + 295),
                    filename[:52],
                    fill="black"
                )

                draw.text(
                    (ox + 10, oy + 315),
                    label,
                    fill=color
                )

            except Exception as error:
                print("[ERROR]", filename, error)

        output_path = OUTPUT / (
            f"balanced_audit_{page:02d}.jpg"
        )

        sheet.save(output_path, quality=95)
        print("[SAVED]", output_path)

    print("\nVisual review sheets generated.")


if __name__ == "__main__":
    main()