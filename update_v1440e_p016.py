from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/shadow/person_shadow/P016.jpg"

EXPECTED_HASH = (
    "b669adb32e380bee63a4129997c9f41dd917627afb316e6913af93433be0be0f"
)

print("\nV14.40E - P016 SOURCE METADATA UPDATE")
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

if row["status"] != "pending_source_verification":
    raise ValueError("Unexpected P016 status")

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Image SHA-256 mismatch")

if row["sha256"] != actual_hash:
    raise ValueError("Manifest SHA-256 mismatch")

# Update only P016
df.loc[mask, "photographer"] = "Andreas Schwarzkopf"
df.loc[mask, "license"] = "CC BY-SA 4.0"
df.loc[mask, "license_url"] = (
    "https://creativecommons.org/licenses/by-sa/4.0/"
)

df.loc[mask, "status"] = "pending_visual_review"

if "review_notes" not in df.columns:
    df["review_notes"] = ""

df.loc[mask, "review_notes"] = (
    "Replacement image passed duplicate screening; "
    "photographer and CC BY-SA 4.0 license verified "
    "from Wikimedia Commons screenshot; "
    "source date 2008-08-10; "
    "visual annotation review pending."
)

temporary = MANIFEST.with_suffix(".tmp")

df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Image ID: P016")
print("Photographer: Andreas Schwarzkopf")
print("License: CC BY-SA 4.0")
print("SHA-256: MATCH")
print("Status: pending_visual_review")
print("Manifest updated successfully.")
print("Previous image records unchanged.")
