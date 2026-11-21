from pathlib import Path
import cv2
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/ground_hazard/pothole/P001.png"
MANIFEST = ROOT / "image_manifest.csv"

image = cv2.imread(str(IMAGE))

if image is None:
    raise FileNotFoundError(IMAGE)

height, width = image.shape[:2]

print("\nV13.59 - P001 ANNOTATION")
print("=" * 50)
print("Draw a box around the main pothole.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Enlarge only for easier annotation.
scale = 2
display = cv2.resize(
    image,
    (width * scale, height * scale),
    interpolation=cv2.INTER_NEAREST
)

roi = cv2.selectROI(
    "P001 - Select Pothole",
    display,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, w, h = roi

if w == 0 or h == 0:
    print("Annotation cancelled.")
    raise SystemExit(0)

x1 = max(0, round(x / scale))
y1 = max(0, round(y / scale))
x2 = min(width, round((x + w) / scale))
y2 = min(height, round((y + h) / scale))

df = pd.read_csv(MANIFEST, dtype=str).fillna("")

mask = df["image_id"] == "P001"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P001 record")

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

# Save a review image without modifying the original.
preview = image.copy()

cv2.rectangle(
    preview,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    2
)

cv2.putText(
    preview,
    "P001 - POTHOLE",
    (10, 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (0, 255, 0),
    2
)

output = Path("runs/v1359_p001_annotation")
output.mkdir(parents=True, exist_ok=True)

preview_path = output / "p001_annotated.jpg"
cv2.imwrite(str(preview_path), preview)

print("Bounding box:", (x1, y1, x2, y2))
print("Annotation saved:", preview_path)
print("Status: pending_annotation_review")
