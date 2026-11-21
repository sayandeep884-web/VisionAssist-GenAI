from pathlib import Path
import json

import fiftyone.zoo as foz

ROOT = Path("datasets/v1355_hazard_collection")
STAGING = ROOT / "staging"
DOWNLOADS = STAGING / "downloads" / "openimages"
METADATA = STAGING / "metadata"

DOWNLOADS.mkdir(parents=True, exist_ok=True)
METADATA.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Bicycle",
    "Chair",
    "Suitcase",
    "Backpack"
]

MAX_PER_CLASS = 9

print("\nV14.65 - OPEN IMAGES DATASET COLLECTION")
print("=" * 60)

results = []

for class_name in CLASSES:

    print(f"\nCollecting: {class_name}")

    try:
        dataset = foz.load_zoo_dataset(
            "open-images-v7",
            split="validation",
            label_types=["detections"],
            classes=[class_name],
            max_samples=MAX_PER_CLASS,
            shuffle=True,
            seed=42,
            dataset_name=(
                "visionassist_v1465_"
                + class_name.lower()
            )
        )

        output_dir = DOWNLOADS / class_name.lower()

        dataset.export(
            export_dir=str(output_dir),
            dataset_type=(
                "fiftyone.types.YOLOv5Dataset"
            ),
            label_field="ground_truth",
            classes=[class_name]
        )

        count = len(dataset)

        print("Exported samples:", count)
        print("Output:", output_dir)

        results.append({
            "class": class_name,
            "count": count,
            "output": str(output_dir),
            "status": "downloaded"
        })

    except Exception as error:

        print("ERROR:", error)

        results.append({
            "class": class_name,
            "count": 0,
            "output": "",
            "status": f"failed: {error}"
        })

summary_path = METADATA / "v1465_download_summary.json"

summary_path.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)

print("\nCOLLECTION SUMMARY")
print("=" * 60)

for item in results:
    print(
        item["class"],
        "|",
        item["count"],
        "|",
        item["status"]
    )

print("\nSummary saved:", summary_path)
print("Existing pilot images unchanged.")