from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/raised_object/chair/P010.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1404_p010_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

rows = df[df["image_id"] == "P010"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P010 record")

row = rows.iloc[0]

if row["status"] != "pending_visual_review":
    raise ValueError("Unexpected P010 status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

# Verify image integrity
with Image.open(IMAGE) as img:
    img.verify()

# Verify SHA-256
image_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if image_hash != row["sha256"]:
    raise ValueError("Image SHA-256 mismatch")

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
    "V14.04 - P010 CHAIR VISUAL REVIEW",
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

preview_path = OUTPUT / "p010_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV14.04 - P010 CHAIR VISUAL REVIEW")
print("=" * 60)
print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")
