from pathlib import Path
import cv2
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/raised_object/chair/P010.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1405_p010_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE))

if image is None:
    raise FileNotFoundError(IMAGE)

height, width = image.shape[:2]

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P010"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P010 record")

if df.loc[mask, "status"].iloc[0] != "pending_visual_review":
    raise ValueError("Unexpected P010 status")

print("\nV14.05 - P010 CHAIR ANNOTATION")
print("=" * 60)
print("Draw a box around the LARGE RED CHAIR in the foreground.")
print("Include its backrest, armrests, seat and all visible legs.")
print("Avoid including the other chairs behind it.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Keep the full image visible on your screen
scale = min(1.0, 650 / max(width, height))

display = cv2.resize(
    image,
    (round(width * scale), round(height * scale))
)

roi = cv2.selectROI(
    "P010 - Foreground Chair",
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
    "P010 - CHAIR",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 255, 0),
    2
)

preview_path = OUTPUT / "p010_annotated.jpg"

if not cv2.imwrite(str(preview_path), preview):
    raise RuntimeError("Failed to save annotation preview")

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

print("Original resolution:", (width, height))
print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")
print("Original image unchanged.")
