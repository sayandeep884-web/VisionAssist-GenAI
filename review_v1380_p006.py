from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

IMAGE = Path(
    "datasets/v1355_hazard_collection/"
    "images/raised_object/bicycle/P006.jpg"
)

OUTPUT = Path("runs/v1380_p006_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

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
    "V13.80 - P006 BICYCLE VISUAL REVIEW",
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

preview_path = OUTPUT / "p006_visual_review.jpg"

canvas.save(preview_path, quality=95)

print("\nV13.80 - P006 BICYCLE VISUAL REVIEW")
print("=" * 55)
print("Original resolution:", (width, height))
print("Preview saved:", preview_path)
print("Status: pending_visual_review")
print("Manifest unchanged.")
