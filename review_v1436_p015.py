from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")

IMAGE = ROOT / "images/flat_marking/painted_text/P015.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1436_p015_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "b05b2046f693d7c2c07659284316f8ed53774cabbfef10a63d1d60a16d30f7ab"
)

print("\nV14.36 - P015 PAINTED TEXT VISUAL REVIEW")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

rows = df[df["image_id"] == "P015"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P015 record")

row = rows.iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "painted_text":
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
    raise ValueError("Image hash mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest hash mismatch")

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

preview = ImageOps.contain(
    original,
    (900, 750)
)

canvas_width = max(950, preview.width + 50)
canvas_height = preview.height + 110

canvas = Image.new(
    "RGB",
    (canvas_width, canvas_height),
    "white"
)

draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V14.36 - P015 PAINTED TEXT VISUAL REVIEW",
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

preview_path = OUTPUT / "p015_visual_review.jpg"

canvas.save(preview_path, quality=95)

print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")