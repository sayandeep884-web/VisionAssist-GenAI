import cv2
import csv
from pathlib import Path

ROOT = Path("datasets/v1355_hazard_collection")

MANIFEST = ROOT / "staging/metadata/v1509_annotation_manifest.csv"

OUTPUT = ROOT / "staging/annotations/v1510_labels"
OUTPUT.mkdir(parents=True, exist_ok=True)

with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))

WINDOW = "VisionAssist - Broken Pavement Annotation"

boxes = []
drawing = False
start = None
current = None
scale = 1.0
original = None

def mouse_callback(event, x, y, flags, userdata):
    global drawing, start, current

    ox = int(x / scale)
    oy = int(y / scale)

    ox = max(0, min(ox, original.shape[1] - 1))
    oy = max(0, min(oy, original.shape[0] - 1))

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start = (ox, oy)
        current = start

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        current = (ox, oy)

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False

        x1 = min(start[0], ox)
        y1 = min(start[1], oy)
        x2 = max(start[0], ox)
        y2 = max(start[1], oy)

        if x2 - x1 >= 5 and y2 - y1 >= 5:
            boxes.append((x1, y1, x2, y2))

        start = None
        current = None

def load_existing(label_path, width, height):
    loaded = []

    if not label_path.exists():
        return loaded

    for line in label_path.read_text().splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, parts)

        if int(cls) != 0:
            continue

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        loaded.append((x1, y1, x2, y2))

    return loaded

def save_labels(path, width, height):
    lines = []

    for x1, y1, x2, y2 in boxes:
        xc = ((x1 + x2) / 2) / width
        yc = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height

        lines.append(
            f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        )

    path.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8"
    )

print("V15.10 - INTERACTIVE ANNOTATION")
print("=" * 50)
print("Draw: Mouse drag")
print("S: Save and next")
print("U: Undo")
print("R: Reset boxes")
print("Q: Quit")

cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(WINDOW, mouse_callback)

for record in records:
    image_id = record["candidate_id"]
    image_path = Path(record["image_path"])

    original = cv2.imread(str(image_path))

    if original is None:
        print("Cannot open:", image_path)
        continue

    height, width = original.shape[:2]

    max_width = 1000
    max_height = 750

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    display_width = int(width * scale)
    display_height = int(height * scale)

    label_path = OUTPUT / f"{image_id}.txt"

    boxes = load_existing(label_path, width, height)

    print(f"\nAnnotating {image_id}: {width}x{height}")

    while True:
        frame = original.copy()

        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        if drawing and start and current:
            cv2.rectangle(
                frame,
                start,
                current,
                (0, 255, 255),
                2
            )

        frame = cv2.resize(
            frame,
            (display_width, display_height)
        )

        cv2.putText(
            frame,
            f"{image_id} | Boxes: {len(boxes)} | S Save | U Undo | R Reset | Q Quit",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2
        )

        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("s"):
            save_labels(label_path, width, height)
            print(f"SAVED: {label_path} | Boxes: {len(boxes)}")
            break

        elif key == ord("u"):
            if boxes:
                boxes.pop()

        elif key == ord("r"):
            boxes.clear()

        elif key == ord("q"):
            cv2.destroyAllWindows()
            print("Annotation stopped.")
            raise SystemExit

cv2.destroyAllWindows()
print("\nV15.10 annotation session completed.")
print("Main dataset modified: NO")
