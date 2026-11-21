from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/pedestrian_crossing/P011.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1411_p011_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
rows = df[df["image_id"] == "P011"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P011 record")

row = rows.iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "pedestrian_crossing":
    raise ValueError("Incorrect subtype")

if row["status"] != "pending_visual_review":
    raise ValueError("Unexpected P011 status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

with Image.open(IMAGE) as img:
    img.verify()

image_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if image_hash != row["sha256"]:
    raise ValueError("SHA-256 mismatch")

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

# Resize preview only; preserve original image
preview = ImageOps.contain(
    original,
    (950, 750)
)

canvas = Image.new("RGB", (1050, 850), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V14.11 - P011 PEDESTRIAN CROSSING VISUAL REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {width} x {height}",
    fill="black"
)

canvas.paste(
    preview,
    ((1050 - preview.width) // 2, 80)
)

preview_path = OUTPUT / "p011_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV14.11 - P011 PEDESTRIAN CROSSING VISUAL REVIEW")
print("=" * 60)
print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")