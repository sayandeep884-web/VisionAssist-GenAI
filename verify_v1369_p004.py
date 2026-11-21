from pathlib import Path
from PIL import Image, ImageOps
import hashlib
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/open_drain/P004.jpg"
MANIFEST = ROOT / "image_manifest.csv"

SOURCE = (
    "https://commons.wikimedia.org/wiki/"
    "File:The_open_storm_drain_in_Peasenhall_-_"
    "geograph.org.uk_-_4369601.jpg"
)

LICENSE_URL = "https://creativecommons.org/licenses/by-sa/2.0/"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def dhash(path):
    with Image.open(path) as im:
        gray = ImageOps.grayscale(im).resize((9, 8))
        pixels = list(gray.get_flattened_data())

    value = 0

    for y in range(8):
        for x in range(8):
            a = pixels[y * 9 + x]
            b = pixels[y * 9 + x + 1]
            value = (value << 1) | int(a > b)

    return value

print("\nV13.69 - P004 VERIFICATION")
print("=" * 55)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

with Image.open(IMAGE) as img:
    img.verify()

with Image.open(IMAGE) as img:
    print("Format:", img.format)
    print("Resolution:", img.size)

    if img.format != "JPEG":
        raise ValueError("Expected JPEG image")

image_hash = sha256(IMAGE)
target_dhash = dhash(IMAGE)

print("SHA-256:", image_hash)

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
        if sha256(path) == image_hash:
            exact.append(str(path))
            continue

        distance = (target_dhash ^ dhash(path)).bit_count()

        if distance <= 5:
            near.append((distance, str(path)))

    except Exception as e:
        print("Skipped:", path, e)

near.sort()

print("Exact duplicates:", len(exact))
print("Near-duplicate candidates:", len(near))

for path in exact:
    print("EXACT:", path)

for distance, path in near[:10]:
    print("NEAR:", distance, path)

if exact or near:
    print("\nReview duplicate candidates before registration.")
    raise SystemExit(1)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

if "P004" in df["image_id"].values:
    raise ValueError("P004 already registered")

record = {
    "image_id": "P004",
    "category": "ground_hazard",
    "subtype": "open_drain",
    "filename": str(IMAGE),
    "source_page_url": SOURCE,
    "photographer": "Adrian S Pye",
    "license": "CC BY-SA 2.0",
    "license_url": LICENSE_URL,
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

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nP004 registered successfully.")
print("Status: pending_visual_review")
print("Manifest:", MANIFEST)
print("Previous datasets unchanged.")
