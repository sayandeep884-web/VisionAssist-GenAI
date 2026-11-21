from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib
import shutil

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/pedestrian_crossing/P011.jpg"
MANIFEST = ROOT / "image_manifest.csv"

BACKUP = Path("runs/v1414_p011_replacement")
BACKUP.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "84655adabbd6fbc10959a90f5991b9af1f3713d4b136bc1190970b7240aae2b6"
)

OLD_HASH = (
    "efd56f56e6f20738d0c98054c5f73045ed454fa1a2f97bb7a025261d676bec39"
)

SOURCE = (
    "https://commons.wikimedia.org/wiki/"
    "File:ICCK_and_Jhongjheng_4th_Road_zebra_crossing_"
    "(47271298682).jpg"
)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

with Image.open(IMAGE) as img:
    img.verify()

actual_hash = sha256(IMAGE)

if actual_hash != EXPECTED_HASH:
    raise ValueError("Replacement image SHA-256 mismatch")

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P011"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P011 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Unexpected category")

if row["subtype"] != "pedestrian_crossing":
    raise ValueError("Unexpected subtype")

if row["sha256"] != OLD_HASH:
    raise ValueError(
        "Manifest hash differs from expected old image"
    )

# Preserve a copy of the old manifest
backup_path = BACKUP / "image_manifest_before_update.csv"

if backup_path.exists():
    raise FileExistsError(
        "Backup already exists; refusing to overwrite it"
    )

shutil.copy2(MANIFEST, backup_path)

updates = {
    "filename": str(IMAGE),
    "source_page_url": SOURCE,
    "photographer": "玄史生",
    "license": "CC0 1.0",
    "license_url": (
        "https://creativecommons.org/publicdomain/zero/1.0/"
    ),
    "sha256": actual_hash,
    "x1": "",
    "y1": "",
    "x2": "",
    "y2": "",
    "status": "pending_visual_review",
    "review_notes": (
        "Replaced previous P011 image. "
        "Previous bounding box invalidated. "
        "New image awaiting visual review."
    ),
}

for column, value in updates.items():
    if column not in df.columns:
        df[column] = ""
    df.loc[mask, column] = value

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV14.14 - P011 MANIFEST REPLACEMENT")
print("=" * 60)
print("Image ID: P011")
print("Category: flat_marking")
print("Subtype: pedestrian_crossing")
print("New SHA-256:", actual_hash)
print("Status: pending_visual_review")
print("Old bounding box cleared.")
print("Manifest backup:", backup_path)
print("Manifest updated successfully.")
print("P001-P010 records unchanged.")
print("Image file unchanged.")