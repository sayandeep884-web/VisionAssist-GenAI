from pathlib import Path
import cv2
import math

# V16.88 - P010 SELECTIVE ANNOTATION CORRECTION

IMAGE_PATH = Path(
    "datasets/v1668_yolo_export/images/P010.jpg"
)
SOURCE_LABEL = Path(
    "datasets/v1687_annotation_recovery/labels/P010.txt"
)

OUTPUT_DIR = Path("datasets/v1688_annotation_recovery")
LABEL_PATH = OUTPUT_DIR / "labels/P010.txt"
PREVIEW_PATH = OUTPUT_DIR / "visuals/P010_review.jpg"

CLASS_ID = 7

for path in (IMAGE_PATH, SOURCE_LABEL):
    if not path.is_file():
        raise FileNotFoundError(path)

if LABEL_PATH.exists() or PREVIEW_PATH.exists():
    raise FileExistsError(
        "V16.88 output already exists. Refusing to overwrite."
    )

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise RuntimeError("Cannot read P010 image")

height, width = image.shape[:2]

if (width, height) != (960, 720):
    raise ValueError("Unexpected image dimensions")

source_lines = [
    line.strip()
    for line in SOURCE_LABEL.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

if len(source_lines) != 6:
    raise ValueError("Expected six source annotations")

def validate_label(line):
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
        raise ValueError("Invalid box boundaries")

    return x, y, w, h

for line in source_lines:
    validate_label(line)

def to_pixels(line):
    x, y, w, h = validate_label(line)

    x1 = round((x - w / 2) * width)
    y1 = round((y - h / 2) * height)
    x2 = round((x + w / 2) * width)
    y2 = round((y + h / 2) * height)

    return x1, y1, x2, y2

def to_yolo(box):
    x, y, w, h = box

    if not (
        0 <= x < width
        and 0 <= y < height
        and w > 0
        and h > 0
        and x + w <= width
        and y + h <= height
    ):
        raise ValueError("Invalid manually selected box")

    xc = (x + w / 2) / width
    yc = (y + h / 2) / height
    bw = w / width
    bh = h / height

    return (
        f"{CLASS_ID} {xc:.8f} {yc:.8f} "
        f"{bw:.8f} {bh:.8f}"
    )

# Preserve Chairs 1 and 2 exactly.
corrected_lines = source_lines[:2]

print("=" * 55)
print("V16.88 - P010 SELECTIVE CORRECTION")
print("=" * 55)
print("Chairs 1 and 2: preserved from V16.87")
print("Chairs 3-6: manual correction")
print("Draw one box per distinct chair.")
print("Press ENTER or SPACE to confirm.")
print("Press C to cancel.")
print()

for chair_number in range(3, 7):
    display = image.copy()

    # Show already accepted/selected boxes.
    for index, line in enumerate(corrected_lines, 1):
        x1, y1, x2, y2 = to_pixels(line)

        cv2.rectangle(
            display, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            display, f"Chair {index}",
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 1
        )

    # Show old box for the current chair in blue.
    old_box = to_pixels(source_lines[chair_number - 1])

    cv2.rectangle(
        display,
        old_box[:2],
        old_box[2:],
        (255, 0, 0),
        2
    )

    print(f"Correct Chair {chair_number}/6")

    selection = cv2.selectROI(
        f"P010 - Correct Chair {chair_number}",
        display,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if selection[2] <= 0 or selection[3] <= 0:
        print("Cancelled. No V16.88 files saved.")
        raise SystemExit(1)

    corrected_lines.append(to_yolo(selection))

# Create final preview.
preview = image.copy()

for index, line in enumerate(corrected_lines, 1):
    x1, y1, x2, y2 = to_pixels(line)

    cv2.rectangle(
        preview,
        (x1, y1), (x2, y2),
        (0, 255, 255), 2
    )

    cv2.putText(
        preview,
        f"Chair {index}",
        (x1, max(15, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (0, 255, 255), 2
    )

LABEL_PATH.parent.mkdir(parents=True, exist_ok=True)
PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)

LABEL_PATH.write_text(
    "\n".join(corrected_lines) + "\n",
    encoding="utf-8"
)

if not cv2.imwrite(str(PREVIEW_PATH), preview):
    raise RuntimeError("Failed to save preview")

print()
print("V16.88 CORRECTION STAGED")
print("Total annotations:", len(corrected_lines))
print("Chairs 1-2: preserved")
print("Chairs 3-6: manually corrected")
print("Label:", LABEL_PATH)
print("Preview:", PREVIEW_PATH)
print("STATUS: VISUAL REVIEW REQUIRED")
print("Original dataset modified: NO")
print("V16.87 modified: NO")