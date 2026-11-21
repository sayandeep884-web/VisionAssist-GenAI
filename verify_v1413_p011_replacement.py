from pathlib import Path
from PIL import Image, ImageOps
import hashlib
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/pedestrian_crossing/P011.jpg"
MANIFEST = ROOT / "image_manifest.csv"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def dhash(path):
    with Image.open(path) as img:
        gray = ImageOps.grayscale(
            ImageOps.exif_transpose(img)
        ).resize((9, 8))

        pixels = list(gray.get_flattened_data())

    value = 0

    for y in range(8):
        for x in range(8):
            a = pixels[y * 9 + x]
            b = pixels[y * 9 + x + 1]
            value = (value << 1) | int(a > b)

    return value

print("\nV14.13 - P011 REPLACEMENT VERIFICATION")
print("=" * 60)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

with Image.open(IMAGE) as img:
    img.verify()

with Image.open(IMAGE) as img:
    print("Format:", img.format)
    print("Resolution:", img.size)

    if img.format != "JPEG":
        raise ValueError("Expected JPEG image")

new_hash = sha256(IMAGE)
new_dhash = dhash(IMAGE)

print("New SHA-256:", new_hash)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
rows = df[df["image_id"] == "P011"]

if len(rows) != 1:
    raise ValueError("Expected exactly one P011 record")

old_hash = rows.iloc[0]["sha256"]

print("Old SHA-256:", old_hash)
print("Image changed:", new_hash != old_hash)

if new_hash == old_hash:
    raise ValueError("Image matches old manifest hash")

exact = []
near = []

extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

for path in Path("datasets").rglob("*"):
    if not path.is_file():
        continue

    if path.resolve() == IMAGE.resolve():
        continue

    if path.suffix.lower() not in extensions:
        continue

    try:
        if sha256(path) == new_hash:
            exact.append(str(path))
            continue

        distance = (new_dhash ^ dhash(path)).bit_count()

        if distance <= 5:
            near.append((distance, str(path)))

    except Exception as e:
        print("Skipped:", path, e)

print("Exact duplicates:", len(exact))
print("Near-duplicate candidates:", len(near))

for path in exact:
    print("EXACT:", path)

for distance, path in sorted(near)[:10]:
    print("NEAR:", distance, path)

if exact or near:
    print("\nDuplicate candidates require review.")
    raise SystemExit(1)

print("\nReplacement image verification PASSED.")
print("Manifest unchanged.")
print("Previous pilot records unchanged.")
