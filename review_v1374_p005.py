from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

IMAGE = Path(
    "datasets/v1355_hazard_collection/"
    "images/ground_hazard/water_or_puddle/P005.jpg"
)

OUTPUT = Path("runs/v1374_p005_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

width, height = original.size

preview = ImageOps.contain(
    original,
    (1000, 750)
)

canvas = Image.new("RGB", (1100, 850), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V13.74 - P005 WATER/PUDDLE VISUAL REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {width} x {height}",
    fill="black"
)

canvas.paste(
    preview,
    ((1100 - preview.width) // 2, 80)
)

preview_path = OUTPUT / "p005_visual_review.jpg"

canvas.save(preview_path, quality=95)

print("\nV13.74 - P005 VISUAL REVIEW")
print("=" * 55)
print("Original resolution:", (width, height))
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
