from pathlib import Path
import pandas as pd

ROOT = Path("datasets/v1338_hazard_expansion")

plan = pd.read_csv(ROOT / "collection_plan.csv")

required = {
    "category",
    "subtype",
    "target_images",
}

assert required.issubset(plan.columns)
assert len(plan) == 20

rows = []

for index, row in enumerate(
    plan.itertuples(index=False),
    start=1
):
    category = row.category
    subtype = row.subtype

    rows.append({
        "pilot_id": f"P{index:03d}",
        "category": category,
        "subtype": subtype,
        "target": 1,
        "image_path": "",
        "source_url": "",
        "license": "",
        "scene_group": "",
        "status": "pending",
    })

pilot = pd.DataFrame(rows)

output = ROOT / "pilot_batch.csv"

if output.exists():
    raise FileExistsError(
        f"Pilot file already exists: {output}"
    )

pilot.to_csv(output, index=False)

print("\nV13.40 PILOT COLLECTION PLAN")
print("=" * 70)

print("Pilot images required:", len(pilot))

print("\nCATEGORY DISTRIBUTION")
print(
    pilot.groupby("category")["target"]
    .sum()
    .to_string()
)

print("\nPILOT TASKS")
print(
    pilot[
        ["pilot_id", "category", "subtype"]
    ].to_string(index=False)
)

print("\nSaved:", output)
print("No images downloaded.")
print("No existing datasets modified.")
