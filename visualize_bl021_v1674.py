from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE = Path("datasets")

IMAGE_PATH = BASE / "v1668_yolo_export/images/BL021.jpg"

LABEL_PATH = (
    BASE / "v1674_annotation_recovery/labels/BL021.txt"
)

OUTPUT_PATH = (
    BASE / "v1674_annotation_recovery/visuals/BL021_review.jpg"
)

with Image.open(IMAGE_PATH) as source:
    image = source.convert("RGB")

width, height = image.size
draw = ImageDraw.Draw(image)

lines = LABEL_PATH.read_text(
    encoding="utf-8"
).strip().splitlines()

if len(lines) != 2:
    raise ValueError("Expected exactly 2 staged annotations")

for index, line in enumerate(lines, start=1):
    values = line.split()

    if len(values) != 5:
        raise ValueError(f"Invalid annotation: {line}")

    class_id = int(values[0])
    xc, yc, bw, bh = map(float, values[1:])

    if class_id != 6:
        raise ValueError("Unexpected class ID")

    x1 = int((xc - bw / 2) * width)
    y1 = int((yc - bh / 2) * height)
    x2 = int((xc + bw / 2) * width)
    y2 = int((yc + bh / 2) * height)

    draw.rectangle(
        (x1, y1, x2, y2),
        outline="red",
        width=5
    )

    draw.text(
        (x1, max(0, y1 - 25)),
        f"Bollard {index}",
        fill="red"
    )

    print(
        f"Bollard {index}: "
        f"({x1}, {y1}) to ({x2}, {y2})"
    )

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Review image already exists: {OUTPUT_PATH}"
    )

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

image.save(OUTPUT_PATH, quality=95)

print("\nVisual review image:", OUTPUT_PATH)
print("Original image modified: NO")
print("Original YOLO labels modified: NO")
print("Status: AWAITING VISUAL APPROVAL")
