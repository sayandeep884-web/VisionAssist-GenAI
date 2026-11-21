from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/shadow/building_shadow/P019.jpg"

EXPECTED_HASH = (
    "8c1806c99b89154ffef9b114ca5292c29d34823768e96bcec01a414c8fad5f89"
)

EXPECTED_BOX = (520, 757, 870, 1227)

print("\nV14.57 - P019 BUILDING SHADOW FINALIZATION")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P019"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P019 record")

row = df.loc[mask].iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "building_shadow":
    raise ValueError("Subtype mismatch")

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected P019 status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image SHA-256 mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest SHA-256 mismatch")

actual_box = tuple(
    int(row[key])
    for key in ("x1", "y1", "x2", "y2")
)

if actual_box != EXPECTED_BOX:
    raise ValueError(
        f"Bounding box mismatch: {actual_box}"
    )

df.loc[mask, "status"] = "pilot_qualified"

df.loc[mask, "review_notes"] = (
    "Qualified building-shadow pilot. "
    "Large building shadow visible on pedestrian pavement. "
    "Bounding box captures the lower-left shadow region "
    "but also includes some sunlit pavement due to "
    "the diagonal shadow boundary. "
    "Pedestrian and bicycles excluded. "
    "Suitable for pilot evaluation, not precise segmentation."
)

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Image ID: P019")
print("Category: shadow")
print("Subtype: building_shadow")
print("Bounding box:", actual_box)
print("SHA-256: MATCH")
print("Status: pilot_qualified")
print("P019 finalized successfully.")
print("Other manifest records unchanged.")
