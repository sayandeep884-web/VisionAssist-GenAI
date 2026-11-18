from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import pandas as pd
import math

ROOT = Path("datasets/v1338_hazard_expansion")
OUTPUT = Path("runs/v1342_ground_pilot")
OUTPUT.mkdir(parents=True, exist_ok=True)

pilot = pd.read_csv(ROOT / "pilot_batch.csv")

ground = pilot[
    pilot["category"] == "ground_hazard"
].copy()

CELL_W = 420
IMAGE_H = 300
TEXT_H = 65
COLS = 2
ROWS = math.ceil(len(ground) / COLS)

sheet = Image.new(
    "RGB",
    (COLS * CELL_W, ROWS * (IMAGE_H + TEXT_H)),
    "white",
)

draw = ImageDraw.Draw(sheet)

for index, row in enumerate(ground.itertuples(index=False)):

    folder = ROOT / "images" / row.category / row.subtype

    matches = [
        p for p in folder.iterdir()
        if p.is_file()
        and p.stem == row.pilot_id
        and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one image for {row.pilot_id}"
        )

    path = matches[0]

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    original_size = image.size

    image.thumbnail((CELL_W - 20, IMAGE_H - 20))

    col = index % COLS
    grid_row = index // COLS

    x = col * CELL_W
    y = grid_row * (IMAGE_H + TEXT_H)

    image_x = x + (CELL_W - image.width) // 2
    image_y = y + (IMAGE_H - image.height) // 2

    sheet.paste(image, (image_x, image_y))

    draw.text(
        (x + 12, y + IMAGE_H),
        f"{row.pilot_id} | {row.subtype}",
        fill="black",
    )

    draw.text(
        (x + 12, y + IMAGE_H + 25),
        f"Resolution: {original_size[0]}x{original_size[1]}",
        fill="black",
    )

output_path = OUTPUT / "ground_pilot_contact_sheet.jpg"
sheet.save(output_path, quality=95)

print("\nV13.42 GROUND PILOT VISUAL INSPECTION")
print("=" * 65)
print("Images:", len(ground))
print("Contact sheet:", output_path)
print("Original images unchanged.")