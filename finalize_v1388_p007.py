from pathlib import Path
import pandas as pd

MANIFEST = Path(
    "datasets/v1355_hazard_collection/image_manifest.csv"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P007"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P007 record")

row = df.loc[mask].iloc[0]

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected P007 status")

coords = [
    int(row[k])
    for k in ("x1", "y1", "x2", "y2")
]

if coords != [679, 845, 766, 1280]:
    raise ValueError("Bounding box differs from reviewed version")

df.loc[mask, "status"] = "pilot_qualified"

df.loc[mask, "review_notes"] = (
    "Foreground metal bollard correctly annotated. "
    "Top and visible shaft included. "
    "Object continues beyond bottom image boundary. "
    "Accepted for collection pilot as truncated object."
)

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV13.88 - P007 REVIEW FINALIZED")
print("=" * 55)
print("Image ID: P007")
print("Subtype: bollard")
print("Status: pilot_qualified")
print("Bounding box:", tuple(coords))
print("Manifest updated successfully.")
print("Original image unchanged.")
