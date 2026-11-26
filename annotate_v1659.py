import csv
import cv2
import shutil
from pathlib import Path
from datetime import datetime

ROOT = Path("datasets/v1355_hazard_collection")
BATCH = ROOT / "staging/downloads/raised_object/batch_v1657"

OUT = (
    ROOT / "staging/annotations_pending_review/"
    "raised_object/v1659_boxes.csv"
)

TARGETS = {
    "BL026": "bollard",
    "BL027": "bollard",
    "TC026": "traffic_cone",
    "TC027": "traffic_cone",
    "BC026": "bicycle"
}

FIELDS = [
    "image_id", "object_class",
    "x1", "y1", "x2", "y2"
]

OUT.parent.mkdir(parents=True, exist_ok=True)

rows = []

if OUT.exists():
    with OUT.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    backup = OUT.with_name(
        "v1659_backup_" +
        datetime.now().strftime("%Y%m%d_%H%M%S_%f") +
        ".csv"
    )
    shutil.copy2(OUT, backup)
    print("Backup created:", backup)

def save():
    temp = OUT.with_suffix(".csv.tmp")

    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    temp.replace(OUT)

for image_id, object_class in TARGETS.items():

    if any(r["image_id"] == image_id for r in rows):
        print(f"Skipping completed image: {image_id}")
        continue

    matches = [
        p for p in BATCH.glob(image_id + ".*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]

    if len(matches) != 1:
        print(f"Missing or ambiguous image: {image_id}")
        continue

    image = cv2.imread(str(matches[0]))

    if image is None:
        print(f"Unable to load {image_id}")
        continue

    height, width = image.shape[:2]

    scale = min(1100 / width, 750 / height, 1.0)

    display = cv2.resize(
        image,
        (
            int(width * scale),
            int(height * scale)
        )
    )

    print("\n" + "=" * 55)
    print("Annotating:", image_id)
    print("Object class:", object_class)
    print("Draw a box around each clearly visible target.")
    print("SPACE or ENTER: finish selection")
    print("ESC: skip image without saving")

    window = f"VisionAssist V16.59 - {image_id}"

    boxes = cv2.selectROIs(
        window,
        display,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    new_rows = []

    for x, y, w, h in boxes:
        if w <= 0 or h <= 0:
            continue

        x1 = max(0, round(x / scale))
        y1 = max(0, round(y / scale))
        x2 = min(width, round((x + w) / scale))
        y2 = min(height, round((y + h) / scale))

        if x2 <= x1 or y2 <= y1:
            continue

        new_rows.append({
            "image_id": image_id,
            "object_class": object_class,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2
        })

    if not new_rows:
        print(f"No valid boxes saved for {image_id}")
        continue

    rows.extend(new_rows)
    save()

    print(
        f"Saved {len(new_rows)} box(es) for {image_id}"
    )

print("\nV16.59 ANNOTATION SESSION FINISHED")
print("Total saved boxes:", len(rows))
print("Output:", OUT)
print("Main dataset modified: NO")
