from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/broken_pavement/P002.jpg"
OUTPUT = Path("runs/v1362_p002_review")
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
    if not path.is_file():
        continue

    if path.resolve() == IMAGE.resolve():
        continue

    if path.suffix.lower() not in extensions:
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
).to_csv(
    OUTPUT / "near_duplicates.csv",
    index=False
)

with Image.open(IMAGE) as im:
    original = im.convert("RGB")
    preview = ImageOps.contain(original, (850, 900))

canvas = Image.new("RGB", (950, 1000), "white")
draw = ImageDraw.Draw(canvas)

draw.text(
    (25, 20),
    "V13.62 - P002 BROKEN PAVEMENT REVIEW",
    fill="black"
)

draw.text(
    (25, 50),
    f"Resolution: {original.width} x {original.height}",
    fill="black"
)

canvas.paste(
    preview,
    ((950 - preview.width) // 2, 80)
)

preview_path = OUTPUT / "p002_visual_review.jpg"
canvas.save(preview_path, quality=95)

print("\nV13.62 - P002 REVIEW")
print("=" * 55)
print("Resolution:", original.size)
print("Near-duplicate candidates:", len(matches))

for match in matches[:10]:
    print(
        match["dhash_distance"],
        match["path"]
    )

print("Visual preview:", preview_path)
print("Duplicate report:", OUTPUT / "near_duplicates.csv")
print("Manifest status unchanged.")
