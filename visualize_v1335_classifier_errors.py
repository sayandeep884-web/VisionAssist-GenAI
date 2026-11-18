from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import math

PREDICTIONS = Path(
    "runs/v1333_mobilenet_classifier/loocv_predictions.csv"
)

MANIFEST = Path(
    "datasets/v1324_hazard_crops/crop_manifest.csv"
)

OUTPUT = Path("runs/v1335_classifier_errors")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PREDICTIONS)
manifest = pd.read_csv(MANIFEST)

errors = df[
    df["label"] != df["predicted"]
].copy()

errors = errors.merge(
    manifest[["image", "split", "crop_path"]],
    on="image",
    how="left",
    validate="one_to_one",
)

assert len(errors) == 7
assert errors["crop_path"].notna().all()
assert (errors["split"] == "train").all()

CELL_W = 360
IMAGE_H = 260
TEXT_H = 90
CELL_H = IMAGE_H + TEXT_H

COLS = 2
ROWS = math.ceil(len(errors) / COLS)

sheet = Image.new(
    "RGB",
    (COLS * CELL_W, ROWS * CELL_H),
    "white",
)

draw = ImageDraw.Draw(sheet)

for index, row in enumerate(errors.itertuples(index=False)):

    col = index % COLS
    grid_row = index // COLS

    x = col * CELL_W
    y = grid_row * CELL_H

    with Image.open(row.crop_path) as source:
        image = source.convert("RGB")

    image.thumbnail((CELL_W - 20, IMAGE_H - 20))

    image_x = x + (CELL_W - image.width) // 2
    image_y = y + (IMAGE_H - image.height) // 2

    sheet.paste(image, (image_x, image_y))

    draw.text(
        (x + 10, y + IMAGE_H),
        row.image,
        fill="black",
    )

    draw.text(
        (x + 10, y + IMAGE_H + 25),
        f"Actual: {row.label}",
        fill="green",
    )

    draw.text(
        (x + 10, y + IMAGE_H + 50),
        f"Predicted: {row.predicted}",
        fill="red",
    )

path = OUTPUT / "error_contact_sheet.jpg"

sheet.save(path, quality=95)

print("\nV13.35 CLASSIFIER ERROR VISUALIZATION")
print("=" * 65)
print("Misclassified images:", len(errors))
print("Contact sheet:", path)
print("Validation images used: 0")
print("Frozen V12 images used: 0")
