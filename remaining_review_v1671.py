import csv
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE = Path("datasets/v1668_yolo_export")
REVIEW = Path(
    "datasets/v1670_annotation_review/"
    "annotation_review_v1670.csv"
)

OUTPUT_DIR = Path(
    "datasets/v1671_visual_review"
)

def read_csv(path):
    with path.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))

exported = read_csv(BASE / "export_manifest.csv")
reviewed = {
    r["image_id"]
    for r in read_csv(REVIEW)
}

remaining = [
    r for r in exported
    if r["image_id"] not in reviewed
]

if len(exported) != 51 or len(remaining) != 43:
    raise ValueError("Unexpected review counts")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Review directory already exists: {OUTPUT_DIR}"
    )

# Smaller batches make visual inspection easier.
BATCH_SIZE = 12
CELL_W = 550
CELL_H = 440
COLS = 2

OUTPUT_DIR.mkdir(parents=True)

for start in range(0, len(remaining), BATCH_SIZE):
    batch = remaining[start:start + BATCH_SIZE]
    rows = math.ceil(len(batch) / COLS)

    sheet = Image.new(
        "RGB",
        (COLS * CELL_W, rows * CELL_H),
        "white"
    )

    draw_sheet = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for index, record in enumerate(batch):
        image_id = record["image_id"]

        image_path = (
            BASE / "images" / record["image_filename"]
        )

        label_path = (
            BASE / "labels" / f"{image_id}.txt"
        )

        with Image.open(image_path) as original:
            image = original.convert("RGB")

        width, height = image.size
        draw = ImageDraw.Draw(image)

        for line in label_path.read_text(
            encoding="utf-8"
        ).strip().splitlines():

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid annotation: {image_id}"
                )

            _, xc, yc, bw, bh = map(float, parts)

            x1 = (xc - bw / 2) * width
            y1 = (yc - bh / 2) * height
            x2 = (xc + bw / 2) * width
            y2 = (yc + bh / 2) * height

            draw.rectangle(
                (x1, y1, x2, y2),
                outline="red",
                width=max(
                    4,
                    min(width, height) // 120
                )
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
            (left + 12, top + CELL_H - 35),
            f"{image_id} | {record['subtype']}",
            fill="black",
            font=font
        )

    batch_number = start // BATCH_SIZE + 1

    output = OUTPUT_DIR / (
        f"review_batch_{batch_number:02d}.jpg"
    )

    sheet.save(output, quality=95)

    print(
        f"Batch {batch_number}: "
        f"{len(batch)} images -> {output}"
    )

print("\n" + "=" * 60)
print("V16.71 REMAINING IMAGE REVIEW")
print("=" * 60)
print("Previously reviewed:", len(reviewed))
print("Remaining images:", len(remaining))
print("Review sheets:", math.ceil(
    len(remaining) / BATCH_SIZE
))
print("Original dataset modified: NO")
print("YOLO labels modified: NO")
print("FINAL RESULT: PASS")
