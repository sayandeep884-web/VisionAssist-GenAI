from pathlib import Path
from PIL import Image, ImageOps
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/building_shadow/P019.jpg"
MANIFEST = ROOT / "image_manifest.csv"

SOURCE = (
    "https://commons.wikimedia.org/wiki/"
    "File:Light_And_Shadow_Bicycles_(18298165).jpeg"
)

PHOTOGRAPHER = "Sascha Kohlmann"
LICENSE = "CC BY-SA 3.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/3.0/"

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

print("\nV14.54 - P019 BUILDING SHADOW VERIFICATION")
print("=" * 60)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

if not MANIFEST.is_file():
    raise FileNotFoundError(MANIFEST)

# Verify image integrity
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

# Duplicate screening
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

if exact or near or skipped:
    raise SystemExit(
        "Screening requires review. Manifest unchanged."
    )

# Load manifest
df = pd.read_csv(MANIFEST, dtype=str).fillna("")

if "P019" in df["image_id"].values:
    raise ValueError("P019 already registered")

record = {
    "image_id": "P019",
    "category": "shadow",
    "subtype": "building_shadow",
    "filename": str(IMAGE),
    "source_page_url": SOURCE,
    "photographer": PHOTOGRAPHER,
    "license": LICENSE,
    "license_url": LICENSE_URL,
    "scene_group": "",
    "sha256": image_hash,
    "x1": "",
    "y1": "",
    "x2": "",
    "y2": "",
    "status": "pending_visual_review",
    "review_notes": (
        "Building shadow visible across pedestrian walkway; "
        "pedestrian and bicycle shadows also present; "
        "qualified pilot candidate pending visual review."
    )
}

df = pd.concat(
    [df, pd.DataFrame([record])],
    ignore_index=True
)

# Atomic manifest update
temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nP019 registered successfully.")
print("Status: pending_visual_review")
print("Manifest:", MANIFEST)
print("Previous image records unchanged.")