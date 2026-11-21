from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/flat_marking/bicycle_symbol/P014.jpg"

EXPECTED_HASH = (
    "323325074c9e5d528b9c859b12b5e29d8454909202a1fcedeed55848d757665a"
)

EXPECTED_BOX = ("12", "993", "960", "1354")

print("\nV14.33 - P014 FINALIZATION")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P014"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P014 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Category mismatch")

if row["subtype"] != "bicycle_symbol":
    raise ValueError("Subtype mismatch")

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected status")

actual_box = tuple(
    row[column]
    for column in ["x1", "y1", "x2", "y2"]
)

if actual_box != EXPECTED_BOX:
    raise ValueError(
        f"Bounding box mismatch: {actual_box}"
    )

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image hash mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest hash mismatch")

df.loc[mask, "status"] = "pilot_qualified"

if "review_notes" not in df.columns:
    df["review_notes"] = ""

df.loc[mask, "review_notes"] = (
    "Painted bicycle symbol clearly identifiable; "
    "marking worn and partially clipped at image edge; "
    "bounding box visually reviewed; "
    "directional arrow excluded."
)

temporary = MANIFEST.with_suffix(".tmp")

df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Image ID: P014")
print("Subtype: bicycle_symbol")
print("Bounding box:", EXPECTED_BOX)
print("SHA-256: MATCH")
print("Final status: pilot_qualified")
print("Manifest updated successfully.")
print("Previous image records unchanged.")
