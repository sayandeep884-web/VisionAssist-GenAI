from pathlib import Path
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
AUDIT = Path(
    "runs/v1376_ground_hazard_audit/quality_report.csv"
)

decisions = {
    "P001": ("pilot_accepted", "Main pothole annotated"),
    "P002": ("pilot_accepted", "Main connected damage annotated"),
    "P003": ("pilot_accepted", "Main displaced brick region annotated"),
    "P004": ("pilot_qualified", "Long channel beside path; partial extent"),
    "P005": ("pilot_provisional", "Irregular puddle; bbox needs refinement"),
}

audit = pd.read_csv(AUDIT, dtype=str).fillna("")
passed = set(audit.loc[audit["result"] == "PASS", "image_id"])

if not set(decisions).issubset(passed):
    raise RuntimeError("Not all five images passed V13.76")

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

if "review_notes" not in df.columns:
    df["review_notes"] = ""

for image_id, (status, note) in decisions.items():
    mask = df["image_id"] == image_id

    if mask.sum() != 1:
        raise ValueError(f"Invalid manifest count: {image_id}")

    df.loc[mask, "status"] = status
    df.loc[mask, "review_notes"] = note

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("\nV13.77 - GROUND PILOT REVIEW STATUS")
print("=" * 60)

print(
    df[df["image_id"].isin(decisions)][
        ["image_id", "subtype", "status"]
    ].to_string(index=False)
)

print("\nManifest updated successfully.")
print("No image files modified.")