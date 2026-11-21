from pathlib import Path
from PIL import Image
import pandas as pd
import cv2
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"
IMAGE = ROOT / "images/flat_marking/stop_line/P013.jpg"

OUTPUT = Path("runs/v1427_p013_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "dd9822cc27d14cb8b5952ed0b0bbb405f2edee30f105e1a908928865a23e4510"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P013"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P013 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "stop_line":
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

with Image.open(IMAGE) as img:
    img.verify()

image = cv2.imread(str(IMAGE))

if image is None:
    raise ValueError("Unable to read image")

height, width = image.shape[:2]

print("\nV14.27 - P013 STOP LINE ANNOTATION")
print("=" * 60)
print("Draw a box around the LONG WHITE STOP LINE.")
print("It runs diagonally across the bottom foreground.")
print("Include both visible ends of the white line.")
print("Exclude the bicycle symbol and other markings.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Resize the display if needed, preserving coordinates
max_width = 1100
max_height = 750

scale = min(
    max_width / width,
    max_height / height,
    1.0
)

display = cv2.resize(
    image,
    (
        round(width * scale),
        round(height * scale)
    )
)

roi = cv2.selectROI(
    "P013 - Select Stop Line",
    display,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, w, h = map(int, roi)

if w <= 0 or h <= 0:
    raise SystemExit("Selection cancelled. Manifest unchanged.")

x1 = round(x / scale)
y1 = round(y / scale)
x2 = round((x + w) / scale)
y2 = round((y + h) / scale)

x1 = max(0, min(x1, width))
x2 = max(0, min(x2, width))
y1 = max(0, min(y1, height))
y2 = max(0, min(y2, height))

if not (
    0 <= x1 < x2 <= width
    and 0 <= y1 < y2 <= height
):
    raise ValueError("Invalid bounding box")

annotated = image.copy()

cv2.rectangle(
    annotated,
    (x1, y1),
    (x2 - 1, y2 - 1),
    (0, 255, 0),
    3
)

cv2.putText(
    annotated,
    "P013 - STOP LINE",
    (15, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

preview_path = OUTPUT / "p013_annotated.jpg"

if not cv2.imwrite(str(preview_path), annotated):
    raise RuntimeError("Could not save annotation preview")

for key, value in zip(
    ["x1", "y1", "x2", "y2"],
    [x1, y1, x2, y2]
):
    df.loc[mask, key] = str(value)

df.loc[mask, "status"] = "pending_annotation_review"

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

print("Original resolution:", (width, height))
print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")
print("Original image unchanged.")

