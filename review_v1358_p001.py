from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/pothole/P001.png"
OUTPUT = Path("runs/v1358_p001_review")
OUTPUT.mkdir(parents=True, exist_ok=True)

def dhash(path):
    with Image.open(path) as im:
        gray = ImageOps.grayscale(im)
        gray = gray.resize((9, 8))
        pixels = list(gray.getdata())

    value = 0
    for y in range(8):
        for x in range(8):
            left = pixels[y * 9 + x]
            right = pixels[y * 9 + x + 1]
            value = (value << 1) | int(left > right)
    return value

def hamming(a, b):
    return (a ^ b).bit_count()

target_hash = dhash(IMAGE)
matches = []

extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

for path in Path("datasets").rglob("*"):
    if not path.is_file() or path.suffix.lower() not in extensions:
        continue
    if path.resolve() == IMAGE.resolve():
        continue

    try:
        distance = hamming(target_hash, dhash(path))
        if distance <= 5:
            matches.append({
                "path": str(path),
                "dhash_distance": distance
            })
    except Exception as e:
        print("Skipped:", path, e)

matches.sort(key=lambda x: x["dhash_distance"])

pd.DataFrame(
    matches,
    columns=["path", "dhash_distance"]
).to_csv(OUTPUT / "near_duplicates.csv", index=False)

with Image.open(IMAGE) as im:
    original = im.convert("RGB")
    preview = ImageOps.contain(original, (900, 600))

canvas = Image.new(
    "RGB",
    (960, 700),
    "white"
)

draw = ImageDraw.Draw(canvas)
draw.text(
    (25, 20),
    "V13.58 - P001 POTHOLE VISUAL REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Original resolution: {original.width} x {original.height}",
    fill="black"
)

canvas.paste(
    preview,
    ((960 - preview.width) // 2, 85)
)

preview_path = OUTPUT / "p001_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV13.58 - P001 REVIEW")
print("=" * 55)
print("Original resolution:", original.size)
print("Near-duplicate candidates:", len(matches))

for match in matches[:10]:
    print(
        match["dhash_distance"],
        match["path"]
    )

print("Visual preview:", preview_path)
print("Duplicate report:", OUTPUT / "near_duplicates.csv")
print("Manifest status unchanged.")
