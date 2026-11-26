from pathlib import Path
import cv2
import math

# V16.90 - P010 BACKGROUND CHAIR CORRECTION

BASE = Path("datasets")
IMAGE_PATH = BASE / "v1668_yolo_export/images/P010.jpg"
SOURCE_LABEL = BASE / "v1689_annotation_recovery/labels/P010.txt"

OUT = BASE / "v1690_annotation_recovery"
LABEL_PATH = OUT / "labels/P010.txt"
PREVIEW_PATH = OUT / "visuals/P010_review.jpg"
ZOOM_PATH = OUT / "visuals/P010_background_zoom.jpg"

CLASS_ID = 7

# Crop in original-image pixel coordinates.
CROP = (320, 305, 485, 455)
SCALE = 4

for path in (IMAGE_PATH, SOURCE_LABEL):
    if not path.is_file():
        raise FileNotFoundError(path)

if any(p.exists() for p in (LABEL_PATH, PREVIEW_PATH, ZOOM_PATH)):
    raise FileExistsError("V16.90 output exists; refusing to overwrite")

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise RuntimeError("Could not read P010 image")

H, W = image.shape[:2]
if (W, H) != (960, 720):
    raise ValueError("Unexpected image dimensions")

source_lines = [
    s.strip()
    for s in SOURCE_LABEL.read_text(encoding="utf-8").splitlines()
    if s.strip()
]

if len(source_lines) != 6:
    raise ValueError("Expected six V16.89 annotations")

def validate(line):
    parts = line.split()
    if len(parts) != 5 or int(parts[0]) != CLASS_ID:
        raise ValueError(f"Invalid label: {line}")

    x, y, w, h = map(float, parts[1:])
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError("Non-finite coordinate")

    if not (
        w > 0 and h > 0
        and x - w / 2 >= -1e-7
        and x + w / 2 <= 1 + 1e-7
        and y - h / 2 >= -1e-7
        and y + h / 2 <= 1 + 1e-7
    ):
        raise ValueError("Invalid label boundaries")

    return x, y, w, h

for line in source_lines:
    validate(line)

# Preserve Chairs 1-3 exactly.
labels = source_lines[:3]

left, top, right, bottom = CROP
crop = image[top:bottom, left:right]

zoom = cv2.resize(
    crop,
    None,
    fx=SCALE,
    fy=SCALE,
    interpolation=cv2.INTER_NEAREST
)

print("=" * 55)
print("V16.90 - P010 BACKGROUND CHAIR CORRECTION")
print("=" * 55)
print("Chairs 1-3: preserved")
print("Select Chairs 4-6 on the enlarged image.")
print("Selection order: leftmost to rightmost.")
print("Press ENTER or SPACE to confirm each box.")
print("Press C to cancel.")
print()

for chair_number in range(4, 7):
    print(f"Select Chair {chair_number}/6")

    selection = cv2.selectROI(
        f"P010 - Chair {chair_number}",
        zoom,
        showCrosshair=True,
        fromCenter=False
    )
    cv2.destroyAllWindows()

    zx, zy, zw, zh = selection

    if zw <= 0 or zh <= 0:
        print("Cancelled. No V16.90 files saved.")
        raise SystemExit(1)

    # Convert zoom coordinates to original-image pixels.
    x1 = left + zx / SCALE
    y1 = top + zy / SCALE
    x2 = left + (zx + zw) / SCALE
    y2 = top + (zy + zh) / SCALE

    xc = ((x1 + x2) / 2) / W
    yc = ((y1 + y2) / 2) / H
    bw = (x2 - x1) / W
    bh = (y2 - y1) / H

    labels.append(
        f"{CLASS_ID} {xc:.8f} {yc:.8f} "
        f"{bw:.8f} {bh:.8f}"
    )

# Create full-image preview.
preview = image.copy()

for index, line in enumerate(labels, 1):
    x, y, w, h = validate(line)

    x1 = round((x - w / 2) * W)
    y1 = round((y - h / 2) * H)
    x2 = round((x + w / 2) * W)
    y2 = round((y + h / 2) * H)

    cv2.rectangle(
        preview,
        (x1, y1),
        (x2, y2),
        (0, 255, 255),
        2
    )

    cv2.putText(
        preview,
        f"Chair {index}",
        (x1, max(15, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1
    )

LABEL_PATH.parent.mkdir(parents=True, exist_ok=True)
PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)

# Write outputs only after all selections succeed.
LABEL_PATH.write_text(
    "\n".join(labels) + "\n",
    encoding="utf-8"
)

if not cv2.imwrite(str(PREVIEW_PATH), preview):
    raise RuntimeError("Could not save preview")

if not cv2.imwrite(str(ZOOM_PATH), zoom):
    raise RuntimeError("Could not save zoom")

print()
print("V16.90 CORRECTION STAGED")
print("Total annotations:", len(labels))
print("Chairs 1-3: preserved")
print("Chairs 4-6: manually corrected")
print("Label:", LABEL_PATH)
print("Preview:", PREVIEW_PATH)
print("STATUS: VISUAL REVIEW REQUIRED")
print("Original dataset modified: NO")
print("Previous versions modified: NO")