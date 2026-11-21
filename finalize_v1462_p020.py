from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/shadow/vehicle_shadow/P020.jpg"

EXPECTED_HASH = (
    "ba520d9f50099f7412959a83bc796931"
    "36fd97f667f30622a0ead1b49750c35b"
)

EXPECTED_BOX = (790, 101, 1560, 794)

print("\nV14.62 - P020 VEHICLE SHADOW FINALIZATION")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P020"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P020 record")

row = df.loc[mask].iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "vehicle_shadow":
    raise ValueError("Subtype mismatch")

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected P020 status")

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

# Finalize P020 only
df.loc[mask, "status"] = "pilot_qualified"

df.loc[mask, "review_notes"] = (
    "Qualified vehicle-shadow pilot. "
    "Cable-car shadow clearly visible on pavement "
    "in Lisbon, Portugal. "
    "Bounding box captures the main vehicle shadow "
    "but includes some surrounding pavement and "
    "railing shadows. "
    "Human shadows excluded. "
    "Vehicle itself is outside the frame. "
    "Suitable for pilot evaluation, "
    "not precise segmentation."
)

# Atomic manifest update
temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Image ID: P020")
print("Category: shadow")
print("Subtype: vehicle_shadow")
print("Bounding box:", actual_box)
print("SHA-256: MATCH")
print("Status: pilot_qualified")
print("P020 finalized successfully.")
print("Other manifest records unchanged.")