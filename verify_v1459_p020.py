from pathlib import Path
from PIL import Image, ImageOps
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/shadow/vehicle_shadow/P020.jpg"
MANIFEST = ROOT / "image_manifest.csv"

SOURCE = (
    "https://commons.wikimedia.org/wiki/"
    "File:My_Beloved_and_my_shadow_(29863323400).jpg"
)

PHOTOGRAPHER = "Clint Budd"
LICENSE = "CC BY 2.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/2.0/"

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

print("\nV14.59 - P020 VEHICLE SHADOW VERIFICATION")
print("=" * 60)

# Check required files
if not IMAGE.is_file():
    raise FileNotFoundError(
        f"Image not found: {IMAGE}\n"
        "Check whether the downloaded file is named P020.jpeg."
    )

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
        "Duplicate screening requires review. "
        "Manifest unchanged."
    )

# Load manifest
df = pd.read_csv(MANIFEST, dtype=str).fillna("")

if "P020" in df["image_id"].values:
    raise ValueError("P020 already registered")

record = {
    "image_id": "P020",
    "category": "shadow",
    "subtype": "vehicle_shadow",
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
        "Cable-car shadow projected onto pavement "
        "in Lisbon, Portugal. "
        "Human and railing shadows also present. "
        "Qualified vehicle-shadow pilot candidate "
        "pending visual review."
    )
}

# Preserve existing manifest columns
unknown_fields = set(record) - set(df.columns)

if unknown_fields:
    raise ValueError(
        f"Missing manifest columns: {unknown_fields}"
    )

df = pd.concat(
    [df, pd.DataFrame([record])],
    ignore_index=True
)

# Atomic manifest update
temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nP020 registered successfully.")
print("Category: shadow")
print("Subtype: vehicle_shadow")
print("Photographer:", PHOTOGRAPHER)
print("License:", LICENSE)
print("Status: pending_visual_review")
print("Manifest:", MANIFEST)
print("Previous image records unchanged.")
