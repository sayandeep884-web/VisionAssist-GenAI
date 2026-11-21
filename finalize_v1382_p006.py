from pathlib import Path
import pandas as pd

MANIFEST = Path(
    "datasets/v1355_hazard_collection/image_manifest.csv"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P006"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P006 record")

row = df.loc[mask].iloc[0]

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected P006 review status")

coords = [int(row[k]) for k in ("x1", "y1", "x2", "y2")]

if coords != [10, 24, 953, 635]:
    raise ValueError("Bounding box differs from reviewed version")

df.loc[mask, "status"] = "pilot_qualified"
df.loc[mask, "review_notes"] = (
    "Foreground red bicycle covered; substantial "
    "overlap with another bicycle, pole and background. "
    "Accepted for collection pilot, not clean training data."
)

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV13.82 - P006 REVIEW FINALIZED")
print("=" * 55)
print("Image ID: P006")
print("Subtype: bicycle")
print("Status: pilot_qualified")
print("Bounding box:", tuple(coords))
print("Manifest updated successfully.")
print("Image files unchanged.")
