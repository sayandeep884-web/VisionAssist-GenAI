import csv
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE = Path("datasets/v1668_yolo_export")
REPORT = BASE / "export_manifest.csv"
OUTPUT = BASE / "visual_review_v1669.jpg"

THUMB_W = 300
THUMB_H = 250
COLUMNS = 4

with REPORT.open(
    newline="", encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

if len(rows) != 51:
    raise ValueError("Expected exactly 51 records")

ROWS = math.ceil(len(rows) / COLUMNS)

sheet = Image.new(
    "RGB",
    (COLUMNS * THUMB_W, ROWS * THUMB_H),
    "white"
)

draw_sheet = ImageDraw.Draw(sheet)
font = ImageFont.load_default()

for index, row in enumerate(rows):
    image_id = row["image_id"]
    subtype = row["subtype"]

    image_path = BASE / "images" / row["image_filename"]
    label_path = BASE / "labels" / f"{image_id}.txt"

    with Image.open(image_path) as original:
        image = original.convert("RGB")

    width, height = image.size
    draw = ImageDraw.Draw(image)

    lines = label_path.read_text(
        encoding="utf-8"
    ).strip().splitlines()

    for line in lines:
        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Invalid label: {image_id}")

        _, xc, yc, bw, bh = map(float, parts)

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="red",
            width=max(3, min(width, height) // 150)
        )

    image.thumbnail(
        (THUMB_W - 16, THUMB_H - 45)
    )

    col = index % COLUMNS
    row_index = index // COLUMNS

    left = col * THUMB_W
    top = row_index * THUMB_H

    x = left + (THUMB_W - image.width) // 2
    y = top + 5

    sheet.paste(image, (x, y))

    draw_sheet.text(
        (left + 8, top + THUMB_H - 35),
        f"{image_id} | {subtype}",
        fill="black",
        font=font
    )

sheet.save(OUTPUT, quality=90)

print("=" * 60)
print("V16.69 VISUAL ANNOTATION REVIEW")
print("=" * 60)
print("Images processed:", len(rows))
print("Contact sheet:", OUTPUT)
print("Original images modified: NO")
print("Original labels modified: NO")
print("FINAL RESULT: PASS")
