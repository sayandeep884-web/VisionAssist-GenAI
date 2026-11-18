from pathlib import Path
import cv2
import pandas as pd

ROOT = Path("datasets/v1338_hazard_expansion")
PILOT = ROOT / "pilot_batch.csv"
OUTPUT = ROOT / "ground_hazard_annotations.csv"

MAX_WIDTH = 1100
MAX_HEIGHT = 750

pilot = pd.read_csv(PILOT)

ground = pilot[
    pilot["category"] == "ground_hazard"
].copy()

records = []

# Preserve annotations from previous runs.
if OUTPUT.exists():
    records = pd.read_csv(OUTPUT).to_dict("records")


def find_image(row):
    folder = ROOT / "images" / row.category / row.subtype

    matches = [
        p for p in folder.iterdir()
        if p.is_file()
        and p.stem == row.pilot_id
        and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one image for {row.pilot_id}"
        )

    return matches[0]


def save_annotation(record):
    global records

    records = [
        r for r in records
        if r["pilot_id"] != record["pilot_id"]
    ]

    records.append(record)

    pd.DataFrame(records).to_csv(
        OUTPUT,
        index=False
    )


def annotate_image(row):

    path = find_image(row)

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    height, width = image.shape[:2]

    scale = min(
        MAX_WIDTH / width,
        MAX_HEIGHT / height,
        1.0
    )

    display_width = max(1, int(width * scale))
    display_height = max(1, int(height * scale))

    display = cv2.resize(
        image,
        (display_width, display_height)
    )

    window = f"{row.pilot_id} - {row.subtype}"

    print("\n" + "=" * 65)
    print("Image:", row.pilot_id)
    print("Subtype:", row.subtype)
    print("Original resolution:", width, "x", height)
    print("Draw a rectangle around the hazard.")
    print("Press ENTER or SPACE to confirm.")
    print("Press C to cancel selection.")

    cv2.namedWindow(
        window,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        window,
        display_width,
        display_height
    )

    box = cv2.selectROI(
        window,
        display,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyWindow(window)

    x, y, w, h = box

    if w <= 0 or h <= 0:
        print("Skipped:", row.pilot_id)
        return

    # Convert display coordinates to original pixels.
    x1 = max(0, round(x / scale))
    y1 = max(0, round(y / scale))
    x2 = min(width, round((x + w) / scale))
    y2 = min(height, round((y + h) / scale))

    if x2 <= x1 or y2 <= y1:
        print("Invalid bounding box. Skipped.")
        return

    record = {
        "pilot_id": row.pilot_id,
        "image": path.name,
        "category": row.category,
        "subtype": row.subtype,
        "image_width": width,
        "image_height": height,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "annotation_status": "annotated",
    }

    save_annotation(record)

    print(
        "Saved box:",
        (x1, y1, x2, y2)
    )


def main():

    print("\nV13.44 GROUND-HAZARD ANNOTATION")
    print("=" * 65)

    print("Images to annotate:", len(ground))

    for row in ground.itertuples(index=False):

        existing = {
            r["pilot_id"]
            for r in records
        }

        if row.pilot_id in existing:
            print("Already annotated:", row.pilot_id)
            continue

        annotate_image(row)

    print("\nANNOTATION SUMMARY")
    print("=" * 65)

    if OUTPUT.exists():
        result = pd.read_csv(OUTPUT)

        print(
            result[
                ["pilot_id", "subtype", "x1", "y1", "x2", "y2"]
            ].to_string(index=False)
        )

        print("\nTotal annotated:", len(result))

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()