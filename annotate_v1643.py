import cv2
import csv
from pathlib import Path

ROOT = Path("datasets/v1355_hazard_collection")

SOURCE = (
    ROOT / "staging" / "downloads" /
    "raised_object" / "batch_v1640"
)

OUTPUT = (
    ROOT / "staging" /
    "annotations_pending_review" /
    "raised_object"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

ACCEPTED = {
    "BL021": "bollard",
    "BL022": "bollard",
    "BL024": "bollard",
    "BL025": "bollard",
    "TC024": "traffic_cone",
    "TC025": "traffic_cone",
    "BC022": "bicycle",
    "BC023": "bicycle",
    "BC024": "bicycle",
    "BC025": "bicycle",
}

CSV_PATH = OUTPUT / "v1643_boxes.csv"

existing = []

if CSV_PATH.exists():
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        existing = list(csv.DictReader(f))

completed = {
    r["image_id"] for r in existing
}

def save_rows(rows):
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id", "object_class",
                "x1", "y1", "x2", "y2"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

# Images requiring correction or improvement
REANNOTATE = set()

for image_id, object_class in ACCEPTED.items():

    if image_id in completed and image_id not in REANNOTATE:
        print(f"Skipping completed: {image_id}")
        continue

    if image_id in REANNOTATE:
        print(f"Re-annotating: {image_id}")

    matches = [
        p for p in SOURCE.glob(image_id + ".*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]

    if not matches:
        print(f"Missing image: {image_id}")
        continue

    image = cv2.imread(str(matches[0]))

    if image is None:
        print(f"Cannot read image: {image_id}")
        continue

    height, width = image.shape[:2]

    scale = min(
        1.0,
        1000 / width,
        650 / height
    )

    display = cv2.resize(
        image,
        (
            int(width * scale),
            int(height * scale)
        )
    )

    print(f"\nAnnotating {image_id} ({object_class})")
    print("Draw boxes around relevant objects.")
    print("ENTER or SPACE confirms each box.")
    print("ESC finishes selection.")

    boxes = cv2.selectROIs(
        f"Annotate {image_id}",
        display,
        showCrosshair=True,
        fromCenter=False
    )

    image_rows = []

    for x, y, w, h in boxes:

        if w == 0 or h == 0:
            continue

        x1 = round(x / scale)
        y1 = round(y / scale)
        x2 = round((x + w) / scale)
        y2 = round((y + h) / scale)

        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            continue

        image_rows.append({
            "image_id": image_id,
            "object_class": object_class,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2
        })

    cv2.destroyAllWindows()

    if not image_rows:
        print(f"No boxes saved for {image_id}")
        continue

    if image_id in REANNOTATE:
        existing = [
            r for r in existing
            if r["image_id"] != image_id
        ]

existing.extend(image_rows)
save_rows(existing)
print(
    f"Saved {len(image_rows)} box(es) for {image_id}"
)

print("\nANNOTATION SESSION FINISHED")
print("CSV:", CSV_PATH)
print("Images annotated:", len({
    r["image_id"] for r in existing
}))
print("Total boxes:", len(existing))
print("Main dataset modified: NO")
