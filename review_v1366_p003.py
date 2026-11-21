from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

IMAGE = Path(
    "datasets/v1355_hazard_collection/"
    "images/ground_hazard/uneven_bricks/P003.jpg"
)

OUTPUT = Path("runs/v1366_p003_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

with Image.open(IMAGE) as img:
    original = ImageOps.exif_transpose(img).convert("RGB")

    width, height = original.size

    preview = ImageOps.contain(
        original,
        (850, 900)
    )

canvas = Image.new("RGB", (950, 1000), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V13.66 - P003 UNEVEN BRICKS REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {width} x {height}",
    fill="black"
)

canvas.paste(
    preview,
    ((950 - preview.width) // 2, 80)
)

preview_path = OUTPUT / "p003_visual_review.jpg"

canvas.save(preview_path, quality=95)

print("\nV13.66 - P003 VISUAL REVIEW")
print("=" * 55)
print("Original resolution:", (width, height))
print("Preview saved:", preview_path)
print("Status: pending_visual_review")

