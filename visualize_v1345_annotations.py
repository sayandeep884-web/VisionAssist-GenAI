
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import pandas as pd
import math

ROOT = Path("datasets/v1338_hazard_expansion")
OUTPUT = Path("runs/v1345_annotation_quality")
OUTPUT.mkdir(parents=True, exist_ok=True)

annotations = pd.read_csv(
    ROOT / "ground_hazard_annotations.csv"
)

CELL_W = 500
IMAGE_H = 360
TEXT_H = 75

COLS = 2
ROWS = math.ceil(len(annotations) / COLS)

sheet = Image.new(
    "RGB",
    (COLS * CELL_W, ROWS * (IMAGE_H + TEXT_H)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, row in enumerate(
    annotations.itertuples(index=False)
):

    folder = (
        ROOT / "images"
        / row.category
        / row.subtype
    )

    matches = [
        p for p in folder.iterdir()
        if p.is_file()
        and p.stem == row.pilot_id
        and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Image missing: {row.pilot_id}"
        )

    with Image.open(matches[0]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    original_w, original_h = image.size

    if (original_w, original_h) != (
        row.image_width, row.image_height
    ):
        raise RuntimeError(
            f"Dimension mismatch: {row.pilot_id}"
        )

    scale = min(
        (CELL_W - 20) / original_w,
        (IMAGE_H - 20) / original_h
    )

    display_w = round(original_w * scale)
    display_h = round(original_h * scale)

    image = image.resize((display_w, display_h))

    image_draw = ImageDraw.Draw(image)

    box = (
        round(row.x1 * scale),
        round(row.y1 * scale),
        round(row.x2 * scale),
        round(row.y2 * scale)
    )

    image_draw.rectangle(
        box,
        outline="red",
        width=4
    )

    col = index % COLS
    grid_row = index // COLS

    x = col * CELL_W
    y = grid_row * (IMAGE_H + TEXT_H)

    image_x = x + (CELL_W - display_w) // 2
    image_y = y + (IMAGE_H - display_h) // 2

    sheet.paste(image, (image_x, image_y))

    draw.text(
        (x + 10, y + IMAGE_H),
        f"{row.pilot_id} | {row.subtype}",
        fill="black"
    )

    draw.text(
        (x + 10, y + IMAGE_H + 25),
        f"Box: ({row.x1}, {row.y1}, {row.x2}, {row.y2})",
        fill="black"
    )

path = OUTPUT / "annotated_contact_sheet.jpg"

sheet.save(path, quality=95)

print("\nV13.45 ANNOTATION QUALITY VISUALIZATION")
print("=" * 65)
print("Images visualized:", len(annotations))
print("Contact sheet:", path)
print("Original images unchanged.")
