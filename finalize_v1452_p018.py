from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/shadow/pole_shadow/P018.jpg"

EXPECTED_HASH = (
    "506a69d6f2f784198195600f25a9026b188f45b02a261b53be837803e25a47c1"
)

EXPECTED_BOX = ("370", "53", "524", "445")

print("\nV14.52 - P018 FINALIZATION")
print("=" * 60)

if not MANIFEST.is_file():
    raise FileNotFoundError(MANIFEST)

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P018"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P018 record")

row = df.loc[mask].iloc[0]

if row["category"] != "shadow":
    raise ValueError("Category mismatch")

if row["subtype"] != "pole_shadow":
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

if row["photographer"] != "Chris Downer":
    raise ValueError("Photographer mismatch")

if row["license"] != "CC BY-SA 2.0":
    raise ValueError("License mismatch")

df.loc[mask, "status"] = "pilot_qualified"

if "review_notes" not in df.columns:
    df["review_notes"] = ""

df.loc[mask, "review_notes"] = (
    "Streetlamp shadow clearly visible; "
    "reviewed bounding box includes lamp head, bracket, "
    "and vertical pole shadow; "
    "shadow projected primarily onto wall rather than pavement; "
    "qualified pilot example, not representative of "
    "ground-level navigation shadows."
)

temporary = MANIFEST.with_suffix(".tmp")

df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Image ID: P018")
print("Subtype: pole_shadow")
print("Bounding box:", EXPECTED_BOX)
print("SHA-256: MATCH")
print("Final status: pilot_qualified")
print("Manifest updated successfully.")
print("Previous image records unchanged.")
