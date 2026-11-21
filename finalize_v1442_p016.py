from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/shadow/person_shadow/P016.jpg"

EXPECTED_HASH = (
    "b669adb32e380bee63a4129997c9f41dd917627afb316e6913af93433be0be0f"
)

EXPECTED_BOX = ("357", "17", "667", "1198")

print("\nV14.42 - P016 FINALIZATION")
print("=" * 60)

if not MANIFEST.is_file():
    raise FileNotFoundError(MANIFEST)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P016"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P016 record")

row = df.loc[mask].iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "person_shadow":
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
    raise ValueError("Image SHA-256 mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest SHA-256 mismatch")

if row["photographer"] != "Andreas Schwarzkopf":
    raise ValueError("Photographer mismatch")

if row["license"] != "CC BY-SA 4.0":
    raise ValueError("License mismatch")

df.loc[mask, "status"] = "pilot_qualified"

if "review_notes" not in df.columns:
    df["review_notes"] = ""

df.loc[mask, "review_notes"] = (
    "Long human shadow clearly visible on cobblestone pavement; "
    "main silhouette captured in reviewed bounding box; "
    "small lower portion extends beyond box; "
    "source metadata verified; "
    "suitable qualified pilot example."
)

temporary = MANIFEST.with_suffix(".tmp")

df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Image ID: P016")
print("Subtype: person_shadow")
print("Bounding box:", EXPECTED_BOX)
print("SHA-256: MATCH")
print("Final status: pilot_qualified")
print("Manifest updated successfully.")
print("Previous image records unchanged.")
