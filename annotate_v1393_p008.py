from pathlib import Path
import cv2
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")
IMAGE = ROOT / "images/raised_object/traffic_cone/P008.jpg"
MANIFEST = ROOT / "image_manifest.csv"

OUTPUT = Path("runs/v1393_p008_annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE))

if image is None:
    raise FileNotFoundError(IMAGE)

height, width = image.shape[:2]

df = pd.read_csv(MANIFEST, dtype=str).fillna("")
mask = df["image_id"] == "P008"

if mask.sum() != 1:
    raise ValueError("Expected exactly one P008 record")

if df.loc[mask, "status"].iloc[0] != "pending_visual_review":
    raise ValueError("Unexpected P008 status")

print("\nV13.93 - P008 TRAFFIC CONE ANNOTATION")
print("=" * 60)
print("Draw a box around the ORANGE TRAFFIC CONE.")
print("Include its pointed top, orange body and full base.")
print("Avoid excessive pavement around the cone.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")

# Keep the entire image visible on smaller screens
scale = min(1.0, 650 / max(width, height))

display = cv2.resize(
    image,
    (round(width * scale), round(height * scale))
)

roi = cv2.selectROI(
    "P008 - Traffic Cone",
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
    4
)

cv2.putText(
    preview,
    "P008 - TRAFFIC CONE",
    (30, 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.2,
    (0, 255, 0),
    3
)

preview_path = OUTPUT / "p008_annotated.jpg"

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
