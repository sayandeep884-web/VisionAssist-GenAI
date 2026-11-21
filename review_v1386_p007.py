from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/raised_object/bollard/P007.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1386_p007_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
rows = df[df["image_id"] == "P007"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P007 record")

if rows.iloc[0]["status"] != "pending_visual_review":
    raise ValueError("Unexpected P007 status")

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

preview = ImageOps.contain(
    original,
    (950, 950)
)

canvas = Image.new("RGB", (1050, 1050), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V13.86 - P007 BOLLARD VISUAL REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {width} x {height}",
    fill="black"
)

canvas.paste(
    preview,
    ((1050 - preview.width) // 2, 85)
)

preview_path = OUTPUT / "p007_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV13.86 - P007 BOLLARD VISUAL REVIEW")
print("=" * 55)
print("Original resolution:", (width, height))
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")
