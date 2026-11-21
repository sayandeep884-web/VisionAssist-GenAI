from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/raised_object/traffic_cone/P008.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1392_p008_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

rows = df[df["image_id"] == "P008"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P008 record")

if rows.iloc[0]["status"] != "pending_visual_review":
    raise ValueError("Unexpected P008 status")

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

# Resize only the preview, not the original image
preview = ImageOps.contain(
    original,
    (950, 750)
)

canvas = Image.new("RGB", (1050, 850), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V13.92 - P008 TRAFFIC CONE VISUAL REVIEW",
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

preview_path = OUTPUT / "p008_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV13.92 - P008 TRAFFIC CONE VISUAL REVIEW")
print("=" * 60)
print("Original resolution:", (width, height))
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")
