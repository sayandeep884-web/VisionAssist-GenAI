from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/broken_pavement/P002.jpg"
MANIFEST = ROOT / "image_manifest.csv"

SOURCE = "https://commons.wikimedia.org/wiki/File:Cracked_pavement_1.jpg"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

print("\nV13.61 - P002 VERIFICATION")
print("=" * 55)

if not IMAGE.is_file():
    raise FileNotFoundError(f"Image not found: {IMAGE}")

with Image.open(IMAGE) as img:
    img.verify()

with Image.open(IMAGE) as img:
    print("Format:", img.format)
    print("Resolution:", img.size)

    if img.format != "JPEG":
        raise ValueError("Expected a JPEG image")

image_hash = sha256(IMAGE)
print("SHA-256:", image_hash)

# Check exact duplicates in existing datasets.
duplicates = []

for path in Path("datasets").rglob("*"):
    if not path.is_file():
        continue

    if path.resolve() == IMAGE.resolve():
        continue

    if path.suffix.lower() not in {
        ".png", ".jpg", ".jpeg", ".webp", ".bmp"
    }:
        continue

    if sha256(path) == image_hash:
        duplicates.append(str(path))

print("Exact duplicates:", len(duplicates))

for item in duplicates:
    print(" DUPLICATE:", item)

if duplicates:
    print("Registration stopped: exact duplicate detected.")
    raise SystemExit(1)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

if "P002" in df["image_id"].values:
    raise ValueError("P002 already exists in manifest")

record = {
    "image_id": "P002",
    "category": "ground_hazard",
    "subtype": "broken_pavement",
    "filename": str(IMAGE),
    "source_page_url": SOURCE,
    "photographer": "Downtowngal",
    "license": "CC BY-SA 4.0",
    "license_url": LICENSE_URL,
    "scene_group": "",
    "sha256": image_hash,
    "x1": "",
    "y1": "",
    "x2": "",
    "y2": "",
    "status": "pending_visual_review",
}

df = pd.concat(
    [df, pd.DataFrame([record])],
    ignore_index=True
)

# Safe manifest update.
temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nP002 registered successfully.")
print("Status: pending_visual_review")
print("Manifest:", MANIFEST)
print("Previous datasets unchanged.")