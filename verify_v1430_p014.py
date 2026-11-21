
from pathlib import Path
from PIL import Image, ImageOps
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/bicycle_symbol/P014.jpg"
MANIFEST = ROOT / "image_manifest.csv"

SOURCE = (
    "https://commons.wikimedia.org/wiki/"
    "File:Bicycle_lane_in_Helsinki,_Finland,_2023_May.jpg"
)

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

print("\nV14.30 - P014 BICYCLE SYMBOL VERIFICATION")
print("=" * 60)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

with Image.open(IMAGE) as img:
    img.verify()

with Image.open(IMAGE) as img:
    image_format = img.format
    resolution = img.size

if image_format != "JPEG":
    raise ValueError("Expected JPEG image")

print("Format:", image_format)
print("Resolution:", resolution)

image_hash = sha256(IMAGE)
target_hash = dhash(IMAGE)

print("SHA-256:", image_hash)

exact = []
near = []
skipped = []

extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

for path in Path("datasets").rglob("*"):
    if not path.is_file():
        continue

    if path.resolve() == IMAGE.resolve():
        continue

    if path.suffix.lower() not in extensions:
        continue

    try:
        if sha256(path) == image_hash:
            exact.append(str(path))
            continue

        distance = (target_hash ^ dhash(path)).bit_count()

        if distance <= 5:
            near.append((distance, str(path)))

    except Exception as e:
        skipped.append((str(path), str(e)))

near.sort()

print("Exact duplicates:", len(exact))
print("Near-duplicate candidates:", len(near))
print("Files skipped during screening:", len(skipped))

for path in exact:
    print("EXACT:", path)

for distance, path in near[:10]:
    print("NEAR:", distance, path)

for path, error in skipped[:5]:
    print("SKIPPED:", path, error)

if exact or near:
    raise SystemExit(
        "Duplicate candidates require review. Manifest unchanged."
    )

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

if "P014" in df["image_id"].values:
    raise ValueError("P014 already registered")

record = {
    "image_id": "P014",
    "category": "flat_marking",
    "subtype": "bicycle_symbol",
    "filename": str(IMAGE),
    "source_page_url": SOURCE,
    "photographer": "Henry Söderlund",
    "license": "CC BY 2.0",
    "license_url": "https://creativecommons.org/licenses/by/2.0/",
    "scene_group": "",
    "sha256": image_hash,
    "x1": "",
    "y1": "",
    "x2": "",
    "y2": "",
    "status": "pending_visual_review"
}

df = pd.concat(
    [df, pd.DataFrame([record])],
    ignore_index=True
)

# Preserve the existing manifest schema
temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nP014 registered successfully.")
print("Status: pending_visual_review")
print("Manifest:", MANIFEST)
print("Previous datasets unchanged.")
