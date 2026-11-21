from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"

EXPECTED_HASH = (
    "84655adabbd6fbc10959a90f5991b9af1f3713d4b136bc1190970b7240aae2b6"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P011"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P011 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "pedestrian_crossing":
    raise ValueError("Incorrect subtype")

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected review status")

image_path = Path(row["filename"])

if not image_path.is_file():
    raise FileNotFoundError(image_path)

with Image.open(image_path) as img:
    img.verify()

with Image.open(image_path) as img:
    width, height = img.size

actual_hash = hashlib.sha256(
    image_path.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Unexpected image hash")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest hash mismatch")

coords = tuple(
    int(row[k])
    for k in ("x1", "y1", "x2", "y2")
)

x1, y1, x2, y2 = coords

if not (
    0 <= x1 < x2 <= width
    and 0 <= y1 < y2 <= height
):
    raise ValueError("Invalid bounding box")

df.loc[mask, "status"] = "pilot_qualified"

df.loc[mask, "review_notes"] = (
    "Large foreground zebra crossing. "
    "Main visible stripes included. "
    "Smaller crossing excluded. "
    "Perspective causes some surrounding road "
    "to appear inside bounding box. "
    "Accepted as qualified pilot annotation."
)

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV14.17 - P011 REVIEW FINALIZED")
print("=" * 55)
print("Image ID: P011")
print("Category: flat_marking")
print("Subtype: pedestrian_crossing")
print("Status: pilot_qualified")
print("Bounding box:", coords)
print("Manifest updated successfully.")
print("Original image unchanged.")