from pathlib import Path
import cv2
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/open_drain/P004.jpg"
MANIFEST = ROOT / "image_manifest.csv"

image = cv2.imread(str(IMAGE))

if image is None:
    raise FileNotFoundError(IMAGE)

height, width = image.shape[:2]

print("\nV13.71 - P004 OPEN DRAIN ANNOTATION")
print("=" * 55)
print("Draw a box around the visible open drainage channel.")
print("Include the channel opening and visible walls.")
print("Avoid excessive grass, trees, and walking path.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

scale = min(1.0, 900 / max(width, height))

display = cv2.resize(
    image,
    (round(width * scale), round(height * scale))
)

roi = cv2.selectROI(
    "P004 - Open Drain",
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
mask = df["image_id"] == "P004"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P004 record")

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
    3
)

cv2.putText(
    preview,
    "P004 - OPEN DRAIN",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 255, 0),
    2
)

output = Path("runs/v1371_p004_annotation")
output.mkdir(parents=True, exist_ok=True)

preview_path = output / "p004_annotated.jpg"

if not cv2.imwrite(str(preview_path), preview):
    raise RuntimeError("Failed to save preview")

print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")
