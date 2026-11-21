
from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/pothole/P001.png"
MANIFEST = ROOT / "image_manifest.csv"

SOURCE = "https://commons.wikimedia.org/wiki/File:Pothole_N15.png"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

print("\nV13.57 — P001 VERIFICATION")
print("=" * 55)

if not IMAGE.is_file():
    raise FileNotFoundError(f"Image not found: {IMAGE}")

with Image.open(IMAGE) as img:
    img.verify()

with Image.open(IMAGE) as img:
    print("Format:", img.format)
    print("Resolution:", img.size)

    if img.format != "PNG":
        raise ValueError("Expected a PNG image")

image_hash = sha256(IMAGE)
print("SHA-256:", image_hash)

# Exact duplicate audit across existing image datasets.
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

if "P001" in df["image_id"].values:
    raise ValueError("P001 already exists in manifest")

record = {
    "image_id": "P001",
    "category": "ground_hazard",
    "subtype": "pothole",
    "filename": str(IMAGE),
    "source_page_url": SOURCE,
    "photographer": "Pododonnell100",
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

# Write to a temporary file first.
temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nP001 registered successfully.")
print("Status: pending_visual_review")
print("Manifest:", MANIFEST)
print("Previous datasets unchanged.")