from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/pole_shadow/P018.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1450_p018_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "506a69d6f2f784198195600f25a9026b188f45b02a261b53be837803e25a47c1"
)

print("\nV14.50 - P018 POLE SHADOW VISUAL REVIEW")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
rows = df[df["image_id"] == "P018"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P018 record")

row = rows.iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "pole_shadow":
    raise ValueError("Subtype mismatch")

if row["status"] != "pending_visual_review":
    raise ValueError("Unexpected status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image SHA-256 mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest SHA-256 mismatch")

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

canvas = Image.new(
    "RGB",
    (max(width + 50, 700), height + 110),
    "white"
)

draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V14.50 - P018 POLE SHADOW VISUAL REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {width} x {height}",
    fill="black"
)

canvas.paste(original, (25, 85))

preview_path = OUTPUT / "p018_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")