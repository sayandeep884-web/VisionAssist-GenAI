
from pathlib import Path
import pandas as pd

MANIFEST = Path(
    "datasets/v1355_hazard_collection/image_manifest.csv"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P008"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P008 record")

row = df.loc[mask].iloc[0]

if row["status"] != "pending_annotation_review":
    raise ValueError("Unexpected P008 review status")

coords = [
    int(row[k])
    for k in ("x1", "y1", "x2", "y2")
]

expected = [1252, 573, 1566, 1063]

if coords != expected:
    raise ValueError(
        "Bounding box differs from reviewed version"
    )

df.loc[mask, "status"] = "pilot_accepted"

df.loc[mask, "review_notes"] = (
    "Single orange traffic cone on pedestrian pavement. "
    "Pointed top, body and complete square base included. "
    "Bounding box visually reviewed and accepted."
)

temporary = MANIFEST.with_suffix(".tmp")

df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV13.94 - P008 REVIEW FINALIZED")
print("=" * 55)
print("Image ID: P008")
print("Category: raised_object")
print("Subtype: traffic_cone")
print("Status: pilot_accepted")
print("Bounding box:", tuple(coords))
print("Manifest updated successfully.")
print("Original image unchanged.")
