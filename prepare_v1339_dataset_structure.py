from pathlib import Path
import pandas as pd

ROOT = Path("datasets/v1338_hazard_expansion")

plan = pd.read_csv(
    ROOT / "collection_plan.csv"
)

required = {
    "category",
    "subtype",
    "target_images",
    "collected_images",
    "status",
}

assert required.issubset(plan.columns)
assert len(plan) == 20

IMAGE_ROOT = ROOT / "images"

for row in plan.itertuples(index=False):
    folder = (
        IMAGE_ROOT
        / row.category
        / row.subtype
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

columns = [
    "image_id",
    "filename",
    "category",
    "subtype",
    "source",
    "source_url",
    "license",
    "scene_group",
    "x1",
    "y1",
    "x2",
    "y2",
    "annotation_status",
    "split",
]

manifest_path = ROOT / "annotations.csv"

if not manifest_path.exists():
    pd.DataFrame(
        columns=columns
    ).to_csv(
        manifest_path,
        index=False
    )

print("\nV13.39 DATASET STRUCTURE")
print("=" * 65)

print("Categories:", plan["category"].nunique())
print("Subtype folders:", len(plan))
print("Annotation columns:", len(columns))

print("\nImage root:", IMAGE_ROOT)
print("Annotation manifest:", manifest_path)

print("\nExisting images were not modified.")
print("Existing annotations were not overwritten.")