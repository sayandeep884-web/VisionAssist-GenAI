from pathlib import Path
import cv2
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/pedestrian_crossing/P011.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1416_p011_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "84655adabbd6fbc10959a90f5991b9af1f3713d4b136bc1190970b7240aae2b6"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P011"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P011 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "pedestrian_crossing":
    raise ValueError("Incorrect subtype")

if row["status"] not in {
    "pending_visual_review",
    "pending_annotation_review"
}:
    raise ValueError("Unexpected review status")

if not IMAGE.is_file():
    raise FileNotFoundError(IMAGE)

actual_hash = hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Unexpected image hash")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest hash mismatch")

image = cv2.imread(str(IMAGE))

if image is None:
    raise RuntimeError("Unable to read image")

height, width = image.shape[:2]

print("\nV14.16 - P011 REPLACEMENT ANNOTATION")
print("=" * 60)
print("Draw a box around the LARGE FOREGROUND ZEBRA CROSSING.")
print("Include all visible white crossing stripes.")
print("Exclude the smaller crossing on the far left.")
print("Avoid excessive buildings, vehicles and road.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Resize display only, not original image
scale = min(1.0, 650 / max(width, height))

display = cv2.resize(
    image,
    (
        round(width * scale),
        round(height * scale)
    )
)

roi = cv2.selectROI(
    "P011 - Pedestrian Crossing",
    display,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, w, h = roi

if w <= 0 or h <= 0:
    print("Annotation cancelled.")
    raise SystemExit(0)

x1 = max(0, round(x / scale))
y1 = max(0, round(y / scale))
x2 = min(width, round((x + w) / scale))
y2 = min(height, round((y + h) / scale))

if not (
    0 <= x1 < x2 <= width
    and 0 <= y1 < y2 <= height
):
    raise ValueError("Invalid bounding box")

preview = image.copy()

cv2.rectangle(
    preview,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    3
)

cv2.putText(
    preview,
    "P011 - PEDESTRIAN CROSSING",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.75,
    (0, 255, 0),
    2
)

preview_path = OUTPUT / "p011_annotated.jpg"

if not cv2.imwrite(str(preview_path), preview):
    raise RuntimeError("Unable to save preview")

for column, value in {
    "x1": x1,
    "y1": y1,
    "x2": x2,
    "y2": y2,
    "status": "pending_annotation_review",
}.items():
    df.loc[mask, column] = str(value)

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Original resolution:", (width, height))
print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")
print("Original image unchanged.")