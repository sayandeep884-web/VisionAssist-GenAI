import csv
import math
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

IMAGE_DIR = Path("datasets/v8_validation/images")
CSV_PATH = Path("datasets/v8_validation/annotations/ground_truth.csv")
OUTPUT = Path("runs/v8_validation/annotated_contact_sheet.jpg")

CELL_W = 400
CELL_H = 340
IMAGE_W = 380
IMAGE_H = 285
COLUMNS = 3

with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
    annotations = list(csv.DictReader(f))

rows = math.ceil(len(annotations) / COLUMNS)

sheet = Image.new(
    "RGB",
    (COLUMNS * CELL_W, rows * CELL_H),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, ann in enumerate(annotations):

    path = IMAGE_DIR / ann["image"]

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    original_w, original_h = image.size

    scale = min(
        IMAGE_W / original_w,
        IMAGE_H / original_h
    )

    display_w = round(original_w * scale)
    display_h = round(original_h * scale)

    resized = image.resize((display_w, display_h))

    col = i % COLUMNS
    row = i // COLUMNS

    offset_x = col * CELL_W + (CELL_W - display_w) // 2
    offset_y = row * CELL_H

    sheet.paste(resized, (offset_x, offset_y))

    x1 = int(ann["x1"])
    y1 = int(ann["y1"])
    x2 = int(ann["x2"])
    y2 = int(ann["y2"])

    box = [
        offset_x + round(x1 * scale),
        offset_y + round(y1 * scale),
        offset_x + round(x2 * scale),
        offset_y + round(y2 * scale)
    ]

    draw.rectangle(box, outline="red", width=4)

    draw.text(
        (col * CELL_W + 10, offset_y + IMAGE_H + 8),
        ann["image"],
        fill="black"
    )

    draw.text(
        (col * CELL_W + 10, offset_y + IMAGE_H + 25),
        ann["label"],
        fill="black"
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT, quality=95)

print("Annotated contact sheet created:")
print(OUTPUT)
print("Annotations visualized:", len(annotations))
