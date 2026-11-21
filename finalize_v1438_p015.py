from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/flat_marking/painted_text/P015.jpg"

EXPECTED_HASH = (
    "b05b2046f693d7c2c07659284316f8ed53774cabbfef10a63d1d60a16d30f7ab"
)

EXPECTED_BOX = ("34", "269", "447", "445")

print("\nV14.38 - P015 FINALIZATION")
print("=" * 60)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P015"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P015 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Category mismatch")

if row["subtype"] != "painted_text":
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

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image hash mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest hash mismatch")

df.loc[mask, "status"] = "pilot_accepted"

if "review_notes" not in df.columns:
    df["review_notes"] = ""

df.loc[mask, "review_notes"] = (
    "White STOP road marking clearly visible; "
    "all four letters included in reviewed bounding box; "
    "roadside signs excluded; "
    "suitable pilot example."
)

temporary = MANIFEST.with_suffix(".tmp")

df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Image ID: P015")
print("Subtype: painted_text")
print("Bounding box:", EXPECTED_BOX)
print("SHA-256: MATCH")
print("Final status: pilot_accepted")
print("Manifest updated successfully.")
print("Previous image records unchanged.")
