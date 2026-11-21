from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
import pandas as pd
import math

ROOT = Path("datasets/v1355_hazard_collection")
REPORT = ROOT / "staging/metadata/v1467_duplicates.csv"
OUTPUT = ROOT / "staging/review/v1468_openimages"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(REPORT, dtype=str).fillna("")
df = df[df["status"] == "UNIQUE_CANDIDATE"].copy()

TILE_W = 360
IMAGE_H = 260
CAPTION_H = 65
TILE_H = IMAGE_H + CAPTION_H
COLUMNS = 3
ROWS = 3
PER_SHEET = COLUMNS * ROWS

COLORS = {
    "bicycle": "#22c55e",
    "chair": "#3b82f6",
    "suitcase": "#f97316",
    "backpack": "#a855f7",
}

def make_tile(image_path, class_name):
    tile = Image.new("RGB", (TILE_W, TILE_H), "white")

    with Image.open(image_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")

    original_w, original_h = image.size
    image.thumbnail((TILE_W - 16, IMAGE_H - 16))

    scale_x = image.width / original_w
    scale_y = image.height / original_h

    x_offset = (TILE_W - image.width) // 2
    y_offset = (IMAGE_H - image.height) // 2

    tile.paste(image, (x_offset, y_offset))

    draw = ImageDraw.Draw(tile)

    label_path = (
        image_path.parent.parent.parent
        / "labels"
        / "val"
        / (image_path.stem + ".txt")
    )

    box_count = 0

    if label_path.exists():
        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():

            values = line.strip().split()

            if len(values) != 5:
                continue

            _, xc, yc, bw, bh = map(float, values)

            x1 = (xc - bw / 2) * original_w
            y1 = (yc - bh / 2) * original_h
            x2 = (xc + bw / 2) * original_w
            y2 = (yc + bh / 2) * original_h

            box = [
                x_offset + x1 * scale_x,
                y_offset + y1 * scale_y,
                x_offset + x2 * scale_x,
                y_offset + y2 * scale_y,
            ]

            draw.rectangle(
                box,
                outline=COLORS.get(class_name, "red"),
                width=4
            )

            box_count += 1

    draw.text(
        (10, IMAGE_H + 7),
        f"Class: {class_name.upper()}",
        fill="black"
    )

    draw.text(
        (10, IMAGE_H + 25),
        f"File: {image_path.name}",
        fill="black"
    )

    draw.text(
        (10, IMAGE_H + 43),
        f"Bounding boxes: {box_count}",
        fill="black"
    )

    return tile

print("\nV14.68 - OPEN IMAGES VISUAL REVIEW")
print("=" * 60)

rows = list(df.to_dict("records"))

for start in range(0, len(rows), PER_SHEET):

    batch = rows[start:start + PER_SHEET]

    sheet = Image.new(
        "RGB",
        (TILE_W * COLUMNS, TILE_H * ROWS),
        "#dddddd"
    )

    for index, record in enumerate(batch):

        image_path = Path(record["image"])

        class_name = image_path.parts[
            image_path.parts.index("openimages") + 1
        ]

        tile = make_tile(image_path, class_name)

        x = (index % COLUMNS) * TILE_W
        y = (index // COLUMNS) * TILE_H

        sheet.paste(tile, (x, y))

    sheet_number = start // PER_SHEET + 1

    output_path = OUTPUT / (
        f"contact_sheet_{sheet_number:02d}.jpg"
    )

    sheet.save(output_path, quality=92)

    print("Created:", output_path)

print("\nUnique candidates:", len(rows))
print("Contact sheets:", math.ceil(len(rows) / PER_SHEET))
print("Output directory:", OUTPUT)
print("Original images unchanged.")
print("Manifest unchanged.")
