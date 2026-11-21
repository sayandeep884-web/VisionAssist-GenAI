from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import hashlib

NEW = Path(
    "datasets/v1355_hazard_collection/"
    "images/shadow/person_shadow/P016.jpg"
)

OLD = Path("datasets/v9_development/images/v9_11.jpg")

OUTPUT = Path("runs/v1440a_p016_duplicate_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "cabb862ae1d0a230b9edb7b0b41737b512165b3d8b27af56857c2098b6a22981"
)

if not NEW.is_file():
    raise FileNotFoundError(NEW)

if not OLD.is_file():
    raise FileNotFoundError(OLD)

new_hash = hashlib.sha256(NEW.read_bytes()).hexdigest()
old_hash = hashlib.sha256(OLD.read_bytes()).hexdigest()

if new_hash != EXPECTED_HASH:
    raise ValueError("P016 hash mismatch")

with Image.open(NEW) as img:
    new_image = ImageOps.exif_transpose(img).convert("RGB")

with Image.open(OLD) as img:
    old_image = ImageOps.exif_transpose(img).convert("RGB")

def prepare(image):
    return ImageOps.contain(image, (550, 700))

left = prepare(new_image)
right = prepare(old_image)

canvas = Image.new("RGB", (1160, 800), "white")
draw = ImageDraw.Draw(canvas)

draw.text((25, 20), "NEW: P016 PERSON SHADOW", fill="black")
draw.text((605, 20), "OLD: v9_11.jpg", fill="black")

canvas.paste(left, (25, 60))
canvas.paste(right, (605, 60))

output_file = OUTPUT / "p016_duplicate_comparison.jpg"
canvas.save(output_file, quality=95)

print("\nV14.40A - P016 DUPLICATE VISUAL COMPARISON")
print("=" * 60)
print("P016 resolution:", new_image.size)
print("Old image resolution:", old_image.size)
print("Exact SHA-256 match:", new_hash == old_hash)
print("Comparison saved:", output_file)
print("Manifest unchanged.")
print("Original images unchanged.")
