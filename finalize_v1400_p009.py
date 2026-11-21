from pathlib import Path
from PIL import Image
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P009"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P009 record")

row = df.loc[mask].iloc[0]

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected P009 review status")

image_path = Path(row["filename"])

if not image_path.is_file():
    raise FileNotFoundError(image_path)

with Image.open(image_path) as img:
    width, height = img.size

coords = [
    int(row[k])
    for k in ("x1", "y1", "x2", "y2")
]

x1, y1, x2, y2 = coords

if not (
    0 <= x1 < x2 <= width
    and 0 <= y1 < y2 <= height
):
    raise ValueError("Invalid bounding box")

df.loc[mask, "status"] = "pilot_accepted"

df.loc[mask, "review_notes"] = (
    "Large upright dark suitcase on railway platform. "
    "Complete body and wheels included. "
    "Adjacent smaller bags excluded. "
    "Bounding box visually reviewed and accepted."
)

temporary = MANIFEST.with_suffix(".tmp")

df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV14.00 - P009 REVIEW FINALIZED")
print("=" * 55)
print("Image ID: P009")
print("Category: raised_object")
print("Subtype: suitcase")
print("Status: pilot_accepted")
print("Bounding box:", tuple(coords))
print("Manifest updated successfully.")
print("Original image unchanged.")
