import csv
import cv2
from pathlib import Path
from collections import Counter

BASE = Path("datasets/v122_balanced_candidate")
IMAGES = BASE / "images"
GT = BASE / "annotations" / "ground_truth.csv"
REPORT = BASE / "selection_report.csv"

CATEGORIES = {
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
}

issues = []

with open(GT, newline="", encoding="utf-8-sig") as f:
    annotations = list(csv.DictReader(f))

with open(REPORT, newline="", encoding="utf-8-sig") as f:
    selection = list(csv.DictReader(f))

report_by_image = {
    row["image"]: row for row in selection
}

counts = Counter()
seen = set()

for row in annotations:
    name = row["image"]
    label = row["label"]

    if name in seen:
        issues.append(f"Duplicate annotation: {name}")

    seen.add(name)
    counts[label] += 1

    if label not in CATEGORIES:
        issues.append(f"Unknown category: {name} -> {label}")

    if name not in report_by_image:
        issues.append(f"Not in selection report: {name}")
    elif report_by_image[name]["category"] != label:
        issues.append(f"Category mismatch: {name}")

    path = IMAGES / name

    if not path.exists():
        issues.append(f"Missing image: {name}")
        continue

    image = cv2.imread(str(path))

    if image is None:
        issues.append(f"Unreadable image: {name}")
        continue

    height, width = image.shape[:2]

    try:
        x1 = int(row["x1"])
        y1 = int(row["y1"])
        x2 = int(row["x2"])
        y2 = int(row["y2"])
    except (ValueError, TypeError):
        issues.append(f"Invalid coordinates: {name}")
        continue

    if not (0 <= x1 < x2 <= width):
        issues.append(f"Invalid X coordinates: {name}")

    if not (0 <= y1 < y2 <= height):
        issues.append(f"Invalid Y coordinates: {name}")

missing = set(report_by_image) - seen

for name in sorted(missing):
    issues.append(f"Missing annotation: {name}")

print("\nVISIONASSIST V12.2 BALANCED VALIDATION")
print("=" * 50)

print("Images selected:", len(selection))
print("Annotations:", len(annotations))

for category in sorted(CATEGORIES):
    print(f"{category:16s}: {counts[category]}/15")

if issues:
    print("\nVALIDATION ISSUES:")
    for issue in issues:
        print("-", issue)
else:
    print("\nSTRUCTURAL VALIDATION PASSED")
    print("All image paths, labels and coordinates are valid.")
    print("Manual visual verification is still required.")