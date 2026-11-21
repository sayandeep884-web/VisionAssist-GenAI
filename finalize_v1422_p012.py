from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"

EXPECTED_HASH = (
    "42aa78bd0f7cd5abed0029a70d4c49cc5966f7667776985b5f16811d4408a504"
)

EXPECTED_BOX = (145, 305, 434, 419)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P012"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P012 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "road_arrow":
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

if coords != EXPECTED_BOX:
    raise ValueError(
        f"Unexpected bounding box: {coords}"
    )

x1, y1, x2, y2 = coords

if not (
    0 <= x1 < x2 <= width
    and 0 <= y1 < y2 <= height
):
    raise ValueError("Invalid bounding box")

df.loc[mask, "status"] = "pilot_accepted"

if "review_notes" not in df.columns:
    df["review_notes"] = ""

df.loc[mask, "review_notes"] = (
    "White painted curved directional road arrow. "
    "Arrowhead and shaft clearly visible. "
    "Bounding box reviewed and accepted for pilot."
)

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV14.22 - P012 REVIEW FINALIZED")
print("=" * 55)
print("Image ID: P012")
print("Category: flat_marking")
print("Subtype: road_arrow")
print("Status: pilot_accepted")
print("Bounding box:", coords)
print("Manifest updated successfully.")
print("Original image unchanged.")