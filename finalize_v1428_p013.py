from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/flat_marking/stop_line/P013.jpg"

EXPECTED_HASH = (
    "dd9822cc27d14cb8b5952ed0b0bbb405f2edee30f105e1a908928865a23e4510"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P013"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P013 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "stop_line":
    raise ValueError("Incorrect subtype")

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected review status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image hash mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest hash mismatch")

coords = [
    row["x1"],
    row["y1"],
    row["x2"],
    row["y2"]
]

if any(not value for value in coords):
    raise ValueError("Bounding box missing")

x1, y1, x2, y2 = map(int, coords)

if not (
    0 <= x1 < x2 <= 960
    and 0 <= y1 < y2 <= 526
):
    raise ValueError("Invalid bounding box")

# Require the reviewed box to cover the full line
if not (
    x1 <= 20
    and y1 <= 365
    and x2 >= 870
    and y2 >= 510
):
    raise ValueError(
        "Bounding box does not match reviewed coverage"
    )

df.loc[mask, "status"] = "pilot_qualified"

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV14.28 - P013 REVIEW FINALIZED")
print("=" * 55)
print("Image ID: P013")
print("Category: flat_marking")
print("Subtype: stop_line")
print("Status: pilot_qualified")
print("Bounding box:", (x1, y1, x2, y2))
print("Manifest updated successfully.")
print("Original image unchanged.")
