from pathlib import Path
import cv2
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/water_or_puddle/P005.jpg"
MANIFEST = ROOT / "image_manifest.csv"

image = cv2.imread(str(IMAGE))

if image is None:
    raise FileNotFoundError(IMAGE)

height, width = image.shape[:2]

print("\nV13.75 - P005 WATER/PUDDLE ANNOTATION")
print("=" * 55)
print("Draw a box around the visible standing water.")
print("Include the main reflective puddle.")
print("Avoid excessive dry road and sidewalk.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

scale = min(1.0, 1000 / max(width, height))

display = cv2.resize(
    image,
    (round(width * scale), round(height * scale))
)

roi = cv2.selectROI(
    "P005 - Water/Puddle",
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

if x2 <= x1 or y2 <= y1:
    raise ValueError("Invalid bounding box")

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P005"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P005 record")

for column, value in {
    "x1": x1,
    "y1": y1,
    "x2": x2,
    "y2": y2,
    "status": "pending_annotation_review"
}.items():
    df.loc[mask, column] = str(value)

temporary = MANIFEST.with_suffix(".tmp")
df.to_csv(temporary, index=False)
temporary.replace(MANIFEST)

preview = image.copy()

cv2.rectangle(
    preview,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    5
)

cv2.putText(
    preview,
    "P005 - WATER/PUDDLE",
    (25, 55),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.2,
    (0, 255, 0),
    3
)

output = Path("runs/v1375_p005_annotation")
output.mkdir(parents=True, exist_ok=True)

preview_path = output / "p005_annotated.jpg"

if not cv2.imwrite(str(preview_path), preview):
    raise RuntimeError("Failed to save preview")

print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")