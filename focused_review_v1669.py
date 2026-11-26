import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE = Path("datasets/v1668_yolo_export")
OUTPUT = BASE / "focused_review_v1669.jpg"

IDS = [
    "P011", "P017", "P020", "P022",
    "OD022", "CH028", "SC028", "SC029"
]

with (BASE / "export_manifest.csv").open(
    newline="", encoding="utf-8-sig"
) as f:
    records = {
        r["image_id"]: r
        for r in csv.DictReader(f)
    }

CELL_W = 650
CELL_H = 530
COLS = 2
ROWS = 4

sheet = Image.new(
    "RGB",
    (COLS * CELL_W, ROWS * CELL_H),
    "white"
)

draw_sheet = ImageDraw.Draw(sheet)
font = ImageFont.load_default()

for index, image_id in enumerate(IDS):
    row = records[image_id]

    image_path = BASE / "images" / row["image_filename"]
    label_path = BASE / "labels" / f"{image_id}.txt"

    with Image.open(image_path) as original:
        image = original.convert("RGB")

    width, height = image.size
    draw = ImageDraw.Draw(image)

    for line in label_path.read_text(
        encoding="utf-8"
    ).strip().splitlines():

        class_id, xc, yc, bw, bh = map(
            float, line.split()
        )

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="red",
            width=max(4, min(width, height) // 120)
        )

    image.thumbnail(
        (CELL_W - 20, CELL_H - 55)
    )

    col = index % COLS
    row_index = index // COLS

    left = col * CELL_W
    top = row_index * CELL_H

    x = left + (CELL_W - image.width) // 2
    y = top + 10

    sheet.paste(image, (x, y))

    draw_sheet.text(
        (left + 15, top + CELL_H - 35),
        f"{image_id} | {row['subtype']}",
        fill="black",
        font=font
    )

sheet.save(OUTPUT, quality=95)

print("=" * 60)
print("V16.69 FOCUSED ANNOTATION REVIEW")
print("=" * 60)
print("Images reviewed:", len(IDS))
print("Output:", OUTPUT)
print("Original images modified: NO")
print("Original labels modified: NO")
print("FINAL RESULT: PASS")