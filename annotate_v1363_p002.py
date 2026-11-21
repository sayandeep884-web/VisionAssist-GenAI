
from pathlib import Path
import cv2
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/broken_pavement/P002.jpg"
MANIFEST = ROOT / "image_manifest.csv"

image = cv2.imread(str(IMAGE))

if image is None:
    raise FileNotFoundError(IMAGE)

height, width = image.shape[:2]

print("\nV13.63 - P002 ANNOTATION")
print("=" * 50)
print("Draw a box around the main connected broken pavement.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Display at a manageable size.
scale = min(1.0, 900 / max(width, height))

display = cv2.resize(
    image,
    (
        round(width * scale),
        round(height * scale)
    )
)
print("IMPORTANT:")
print("Include the connected crack from top to bottom.")
print("Avoid excessive undamaged pavement.")
roi = cv2.selectROI(
    "P002 - Select Broken Pavement",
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

mask = df["image_id"] == "P002"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P002 record")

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
    4
)

cv2.putText(
    preview,
    "P002 - BROKEN PAVEMENT",
    (20, 45),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.0,
    (0, 255, 0),
    3
)

output = Path("runs/v1363_p002_annotation")
output.mkdir(parents=True, exist_ok=True)

preview_path = output / "p002_annotated.jpg"

if not cv2.imwrite(str(preview_path), preview):
    raise RuntimeError("Failed to save annotation preview")

print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")