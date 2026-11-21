from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/bicycle_symbol/P014.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1431_p014_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "323325074c9e5d528b9c859b12b5e29d8454909202a1fcedeed55848d757665a"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
rows = df[df["image_id"] == "P014"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P014 record")

row = rows.iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "bicycle_symbol":
    raise ValueError("Incorrect subtype")

if row["status"] != "pending_visual_review":
    raise ValueError("Unexpected review status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

with Image.open(IMAGE) as img:
    img.verify()

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Unexpected image hash")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest hash mismatch")

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

# Resize preview only; original remains unchanged
preview = ImageOps.contain(
    original,
    (850, 1050)
)

canvas = Image.new("RGB", (950, 1150), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V14.31 - P014 BICYCLE SYMBOL VISUAL REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {width} x {height}",
    fill="black"
)

canvas.paste(
    preview,
    (
        (950 - preview.width) // 2,
        80
    )
)

preview_path = OUTPUT / "p014_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV14.31 - P014 BICYCLE SYMBOL VISUAL REVIEW")
print("=" * 60)
print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")