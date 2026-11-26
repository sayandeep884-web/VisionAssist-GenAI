from pathlib import Path
import cv2

# ==========================================
# V16.87 - MANUAL P010 CHAIR ANNOTATION
# ==========================================

IMAGE_PATH = Path(
    "datasets/v1668_yolo_export/images/P010.jpg"
)

OUTPUT_DIR = Path(
    "datasets/v1687_annotation_recovery"
)

LABEL_PATH = OUTPUT_DIR / "labels/P010.txt"
PREVIEW_PATH = OUTPUT_DIR / "visuals/P010_review.jpg"

CLASS_ID = 7
EXPECTED_CHAIRS = 6

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(IMAGE_PATH)

if LABEL_PATH.exists() or PREVIEW_PATH.exists():
    raise FileExistsError(
        "V16.87 output already exists. Refusing to overwrite."
    )

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise RuntimeError("Unable to load P010 image")

height, width = image.shape[:2]

if (width, height) != (960, 720):
    raise ValueError("Unexpected image dimensions")

print("=" * 55)
print("V16.87 - P010 MANUAL ANNOTATION")
print("=" * 55)
print("Draw boxes around individual chairs.")
print("Select chairs from nearest to farthest.")
print("Press ENTER or SPACE to confirm each box.")
print("Press C to cancel the current selection.")
print("Press ESC to stop annotation.")
print()

boxes = []

for index in range(EXPECTED_CHAIRS):

    print(f"Select Chair {index + 1}/{EXPECTED_CHAIRS}")

    x, y, w, h = cv2.selectROI(
        f"P010 - Select Chair {index + 1}",
        image,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w <= 0 or h <= 0:
        print("Selection cancelled. No files saved.")
        raise SystemExit(1)

    boxes.append((x, y, w, h))

    # Display previously selected boxes.
    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 255),
        2
    )

    cv2.putText(
        image,
        f"Chair {index + 1}",
        (x, max(15, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2
    )

# ==========================================
# CONVERT TO YOLO FORMAT
# ==========================================

labels = []

for x, y, w, h in boxes:

    xc = (x + w / 2) / width
    yc = (y + h / 2) / height
    bw = w / width
    bh = h / height

    labels.append(
        f"{CLASS_ID} "
        f"{xc:.8f} {yc:.8f} "
        f"{bw:.8f} {bh:.8f}"
    )

# ==========================================
# SAVE OUTPUTS
# ==========================================

LABEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

PREVIEW_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

LABEL_PATH.write_text(
    "\n".join(labels) + "\n",
    encoding="utf-8"
)

cv2.imwrite(str(PREVIEW_PATH), image)

print()
print("=" * 55)
print("V16.87 ANNOTATION STAGED")
print("=" * 55)
print("Chairs annotated:", len(boxes))
print("Label file:", LABEL_PATH)
print("Preview:", PREVIEW_PATH)
print("Original dataset modified: NO")
print("Previous versions modified: NO")
print("STATUS: VISUAL REVIEW REQUIRED")