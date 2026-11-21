from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P010"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P010 record")

row = df.loc[mask].iloc[0]

if row["category"] != "raised_object":
    raise ValueError("Incorrect category")

if row["subtype"] != "chair":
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

image_hash = hashlib.sha256(
    image_path.read_bytes()
).hexdigest()

if image_hash != row["sha256"]:
    raise ValueError("SHA-256 mismatch")

coords = tuple(
    int(row[k])
    for k in ("x1", "y1", "x2", "y2")
)

expected = (66, 400, 318, 628)

if coords != expected:
    raise ValueError(
        "Bounding box differs from reviewed annotation"
    )

x1, y1, x2, y2 = coords

if not (
    0 <= x1 < x2 <= width
    and 0 <= y1 < y2 <= height
):
    raise ValueError("Invalid bounding box")

df.loc[mask, "status"] = "pilot_qualified"

df.loc[mask, "review_notes"] = (
    "Foreground red chair on pedestrian sidewalk. "
    "Backrest, seat, armrests and visible legs included. "
    "Minor overlap with adjacent chair inside bounding box. "
    "Accepted as qualified pilot annotation."
)

temporary = MANIFEST.with_suffix(".tmp")

df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV14.06 - P010 REVIEW FINALIZED")
print("=" * 55)
print("Image ID: P010")
print("Category: raised_object")
print("Subtype: chair")
print("Status: pilot_qualified")
print("Bounding box:", coords)
print("Manifest updated successfully.")
print("Original image unchanged.")
