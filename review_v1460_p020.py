from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/vehicle_shadow/P020.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1460_p020_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "ba520d9f50099f7412959a83bc796931"
    "36fd97f667f30622a0ead1b49750c35b"
)

print("\nV14.60 - P020 VEHICLE SHADOW VISUAL REVIEW")
print("=" * 60)

# Verify manifest
df = pd.read_csv(MANIFEST, dtype=str).fillna("")

rows = df[df["image_id"] == "P020"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P020 record")

row = rows.iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "vehicle_shadow":
    raise ValueError("Subtype mismatch")

if row["status"] != "pending_visual_review":
    raise ValueError("Unexpected status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

# Verify image integrity
with Image.open(IMAGE) as img:
    img.verify()

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image SHA-256 mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest SHA-256 mismatch")

# Create preview
with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

preview = ImageOps.contain(
    original,
    (1200, 800)
)

canvas_width = max(1250, preview.width + 50)
canvas_height = preview.height + 110

canvas = Image.new(
    "RGB",
    (canvas_width, canvas_height),
    "white"
)

draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V14.60 - P020 VEHICLE SHADOW VISUAL REVIEW",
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
        (canvas_width - preview.width) // 2,
        85
    )
)

preview_path = OUTPUT / "p020_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")