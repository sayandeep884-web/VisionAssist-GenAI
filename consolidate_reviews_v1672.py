import csv
from collections import Counter
from pathlib import Path

BASE = Path("datasets")
EXPORT = BASE / "v1668_yolo_export/export_manifest.csv"
OLD_REVIEW = BASE / "v1670_annotation_review/annotation_review_v1670.csv"
OUTPUT_DIR = BASE / "v1672_consolidated_review"
OUTPUT = OUTPUT_DIR / "annotation_review_v1672.csv"

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

# Decisions from the four V16.71 review batches.
# The eight V16.70 records will be preserved separately.
new_decisions = {
    # Batch 1
    "P001": ("accepted", "Pothole correctly localized"),
    "P002": ("accepted", "Major pavement cracks correctly boxed"),
    "P003": ("accepted", "Uneven bricks correctly localized"),
    "P004": ("accepted", "Open drain correctly localized"),
    "P006": ("conditional", "Additional bicycles require annotation review"),
    "P007": ("conditional", "Additional bollards visible"),
    "P008": ("accepted", "Traffic cone correctly localized"),
    "P009": ("conditional", "Additional luggage requires annotation review"),
    "P010": ("conditional", "Additional chairs visible"),
    "P012": ("accepted", "Road arrow correctly localized"),
    "P013": ("hold", "Stop-line classification and bounding box uncertain"),
    "P014": ("accepted", "Bicycle symbol correctly localized"),

    # Batch 2
    "P015": ("accepted", "Painted STOP text correctly localized"),
    "P016": ("accepted", "Person shadow correctly localized"),
    "P018": ("accepted", "Pole shadow correctly localized"),
    "P019": ("conditional", "Building shadow bounding box requires correction"),
    "P021": ("hold", "Pothole classification uncertain"),
    "BP021": ("accepted", "Damaged pavement correctly localized"),
    "BP022": ("accepted", "Cracked pavement correctly localized"),
    "BP023": ("accepted", "Broken pavement correctly localized"),
    "BP024": ("accepted", "Exposed pavement damage correctly localized"),
    "BP025": ("accepted", "Damaged pavement correctly localized"),
    "OD021": ("accepted", "Open drain correctly localized"),
    "OD023": ("accepted", "Drainage channel correctly localized"),

    # Batch 3
    "OD024": ("accepted", "Open drainage channel correctly localized"),
    "UB021": ("accepted", "Uneven paving blocks correctly localized"),
    "UB023": ("accepted", "Displaced paving blocks correctly localized"),
    "UB024": ("accepted", "Loose paving bricks correctly localized"),
    "BL021": ("conditional", "Additional bollard visible"),
    "BL022": ("accepted", "Foreground bollard correctly localized"),
    "BL024": ("conditional", "Additional bollards visible"),
    "BL025": ("conditional", "Additional flexible bollard visible"),
    "TC024": ("accepted", "Traffic cone correctly localized"),
    "TC026": ("accepted", "Traffic cone correctly localized"),
    "BC023": ("conditional", "Overlapping bicycles require annotation review"),
    "BL026": ("conditional", "Additional bollard visible"),

    # Batch 4
    "TC025": ("conditional", "Additional traffic cone visible"),
    "TC027": ("accepted", "Traffic cone correctly localized"),
    "BC026": ("conditional", "Additional bicycles visible"),
    "CH027": ("accepted", "Chair correctly localized"),
    "SC027": ("accepted", "Rolling suitcase correctly localized"),
    "PH027": ("accepted", "Large pothole correctly localized"),
    "PH031": ("accepted", "Road cavity correctly localized"),
}

exported = read_csv(EXPORT)
old_reviews = read_csv(OLD_REVIEW)

if len(exported) != 51:
    raise ValueError("Expected 51 exported images")

if len(old_reviews) != 8:
    raise ValueError("Expected 8 existing reviews")

old_by_id = {r["image_id"]: r for r in old_reviews}

if len(old_by_id) != 8:
    raise ValueError("Duplicate existing review IDs")

if set(old_by_id) & set(new_decisions):
    raise ValueError("Existing and new review IDs overlap")

export_ids = {r["image_id"] for r in exported}

if export_ids != set(old_by_id) | set(new_decisions):
    missing = export_ids - (set(old_by_id) | set(new_decisions))
    extra = (set(old_by_id) | set(new_decisions)) - export_ids
    raise ValueError(
        f"Review coverage mismatch: missing={missing}, extra={extra}"
    )

fieldnames = [
    "image_id", "category", "subtype", "original_status",
    "review_decision", "training_eligible",
    "review_reason", "required_action"
]

records = []

for item in exported:
    image_id = item["image_id"]

    if image_id in old_by_id:
        old = old_by_id[image_id]

        # Preserve the original review record.
        record = {key: old[key] for key in fieldnames}
    else:
        decision, reason = new_decisions[image_id]

        action = (
            "No immediate annotation correction identified"
            if decision == "accepted"
            else (
                "Verify class and bounding box before approval"
                if decision == "hold"
                else "Review annotation completeness or correct bounding box"
            )
        )

        record = {
            "image_id": image_id,
            "category": item["category"],
            "subtype": item["subtype"],
            "original_status": item["status"],
            "review_decision": decision,
            "training_eligible": (
                "yes" if decision == "accepted" else "no"
            ),
            "review_reason": reason,
            "required_action": action,
        }

    records.append(record)

counts = Counter(r["review_decision"] for r in records)

if counts != Counter({
    "accepted": 33,
    "conditional": 15,
    "hold": 3
}):
    raise ValueError(f"Unexpected decision distribution: {counts}")

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)

print("=" * 60)
print("V16.72 CONSOLIDATED ANNOTATION REVIEW")
print("=" * 60)
print("Total reviewed:", len(records))
print("Accepted:", counts["accepted"])
print("Conditional:", counts["conditional"])
print("On hold:", counts["hold"])
print("Output:", OUTPUT)
print("Source dataset modified: NO")
print("YOLO export modified: NO")
print("FINAL RESULT: PASS")
