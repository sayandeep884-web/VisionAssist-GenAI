from pathlib import Path
import pandas as pd

ROOT = Path("datasets/v1338_hazard_expansion")
ROOT.mkdir(parents=True, exist_ok=True)

categories = {
    "ground_hazard": [
        "pothole",
        "broken_pavement",
        "uneven_bricks",
        "open_drain",
        "water_or_puddle",
    ],
    "raised_object": [
        "bicycle",
        "bollard",
        "traffic_cone",
        "suitcase",
        "chair",
    ],
    "flat_marking": [
        "pedestrian_crossing",
        "road_arrow",
        "stop_line",
        "bicycle_symbol",
        "painted_text",
    ],
    "shadow": [
        "person_shadow",
        "tree_shadow",
        "pole_shadow",
        "building_shadow",
        "vehicle_shadow",
    ],
}

rows = []

for category, subtypes in categories.items():
    for subtype in subtypes:
        rows.append({
            "category": category,
            "subtype": subtype,
            "target_images": 10,
            "collected_images": 0,
            "status": "not_started",
        })

plan = pd.DataFrame(rows)

path = ROOT / "collection_plan.csv"
plan.to_csv(path, index=False)

print("\nV13.38 DATASET EXPANSION PLAN")
print("=" * 65)

print("Categories:", len(categories))
print("Subtypes:", len(plan))
print("Target images:", plan["target_images"].sum())

print("\nCATEGORY TARGETS")
print(
    plan.groupby("category")["target_images"]
    .sum()
    .to_string()
)

print("\nSaved:", path)

