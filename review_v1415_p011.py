from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/pedestrian_crossing/P011.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1415_p011_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "84655adabbd6fbc10959a90f5991b9af1f3713d4b136bc1190970b7240aae2b6"
)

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

preview = ImageOps.contain(
    original,
    (950, 750)
)

canvas = Image.new("RGB", (1050, 850), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V14.15 - P011 REPLACEMENT VISUAL REVIEW",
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

preview_path = OUTPUT / "p011_replacement_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV14.15 - P011 REPLACEMENT VISUAL REVIEW")
print("=" * 60)
print("Original resolution:", (width, height))
print("SHA-256: MATCH")
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")
