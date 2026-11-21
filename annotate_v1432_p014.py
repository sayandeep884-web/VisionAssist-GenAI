from pathlib import Path
import cv2
import pandas as pd
import hashlib

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/flat_marking/bicycle_symbol/P014.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1432_p014_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "323325074c9e5d528b9c859b12b5e29d8454909202a1fcedeed55848d757665a"
)

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P014"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P014 record")

row = df.loc[mask].iloc[0]

if row["category"] != "flat_marking":
    raise ValueError("Incorrect category")

if row["subtype"] != "bicycle_symbol":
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
    raise ValueError("Image hash mismatch")

if actual_hash != row["sha256"]:
    raise ValueError("Manifest hash mismatch")

image = cv2.imread(str(IMAGE))

if image is None:
    raise ValueError("Unable to read image")

height, width = image.shape[:2]

print("\nV14.32 - P014 BICYCLE SYMBOL ANNOTATION")
print("=" * 60)
print("Draw a box around the LARGE WHITE BICYCLE SYMBOL.")
print("It is painted near the bottom of the image.")
print("Include all visible parts of the bicycle marking.")
print("Exclude the small white directional arrow above it.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Fit the full image onto the screen
max_width = 900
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
    "P014 - Select Bicycle Symbol",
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
    "P014 - BICYCLE SYMBOL",
    (15, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

preview_path = OUTPUT / "p014_annotated.jpg"

if not cv2.imwrite(str(preview_path), annotated):
    raise RuntimeError("Unable to save annotation preview")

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
