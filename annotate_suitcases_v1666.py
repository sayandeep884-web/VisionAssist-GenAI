import csv
import cv2
from pathlib import Path

# ============================================================
# VISIONASSIST V16.66 - SUITCASE BOUNDING BOX ANNOTATION
# ============================================================

BASE = Path("datasets/v1355_hazard_collection")

STAGE = BASE / "staging/downloads/v1666"

OUT = BASE / (
    "staging/annotations_pending_review/"
    "raised_object/v1666_suitcase_boxes.csv"
)

IDS = ["SC027", "SC028", "SC029"]

FIELDS = [
    "image_id",
    "object_class",
    "x1",
    "y1",
    "x2",
    "y2"
]

# Maximum annotation window dimensions
MAX_WIDTH = 700
MAX_HEIGHT = 600


def annotate_image(image_id):

    image_path = STAGE / f"{image_id}_preview.jpg"

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Unable to load image: {image_path}"
        )

    original_h, original_w = image.shape[:2]

    # --------------------------------------------------------
    # STEP 1: Calculate display scale
    # --------------------------------------------------------

    scale = min(
        MAX_WIDTH / original_w,
        MAX_HEIGHT / original_h,
        1.0
    )

    display_w = max(1, round(original_w * scale))
    display_h = max(1, round(original_h * scale))

    # --------------------------------------------------------
    # STEP 2: Resize image for annotation
    # --------------------------------------------------------

    display_image = cv2.resize(
        image,
        (display_w, display_h),
        interpolation=cv2.INTER_AREA
    )

    print("\n" + "=" * 55)
    print("Annotating:", image_id)
    print("=" * 55)

    print(
        "Original resolution:",
        original_w,
        "x",
        original_h
    )

    print(
        "Display resolution:",
        display_w,
        "x",
        display_h
    )

    print("Scale:", round(scale, 4))

    print("\nInstructions:")
    print("1. Draw a rectangle around the suitcase.")
    print("2. Include suitcase body and visible wheels.")
    print("3. Exclude the person and unrelated objects.")
    print("4. Press ENTER or SPACE to confirm.")
    print("5. Press C to cancel.")

    # --------------------------------------------------------
    # STEP 3: Select ROI on resized image
    # --------------------------------------------------------

    roi = cv2.selectROI(
        f"VisionAssist - {image_id}",
        display_image,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    dx, dy, dw, dh = map(int, roi)

    if dw <= 0 or dh <= 0:
        raise RuntimeError(
            f"No valid bounding box selected for {image_id}"
        )

    # --------------------------------------------------------
    # STEP 4: Convert coordinates to original resolution
    # --------------------------------------------------------

    x1 = round(dx * original_w / display_w)
    y1 = round(dy * original_h / display_h)

    x2 = round(
        (dx + dw) * original_w / display_w
    )

    y2 = round(
        (dy + dh) * original_h / display_h
    )

    # Clamp coordinates to image boundaries
    x1 = max(0, min(x1, original_w))
    y1 = max(0, min(y1, original_h))

    x2 = max(0, min(x2, original_w))
    y2 = max(0, min(y2, original_h))

    # --------------------------------------------------------
    # STEP 5: Validate bounding box
    # --------------------------------------------------------

    if not (
        0 <= x1 < x2 <= original_w
        and 0 <= y1 < y2 <= original_h
    ):
        raise ValueError(
            f"Invalid bounding box for {image_id}"
        )

    annotation = {
        "image_id": image_id,
        "object_class": "suitcase",
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2
    }

    print("\nBounding box saved in memory:")
    print(annotation)

    return annotation


def main():

    print("=" * 60)
    print("VISIONASSIST V16.66 SUITCASE ANNOTATION")
    print("=" * 60)

    # Prevent accidental overwrite
    if OUT.exists():
        raise FileExistsError(
            f"Annotation CSV already exists: {OUT}"
        )

    annotations = []

    # --------------------------------------------------------
    # Annotate each suitcase image
    # --------------------------------------------------------

    for image_id in IDS:

        annotation = annotate_image(image_id)

        annotations.append(annotation)

    # --------------------------------------------------------
    # Save annotations only after all three succeed
    # --------------------------------------------------------

    OUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUT.open(
        "x",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(annotations)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("V16.66 SUITCASE ANNOTATION COMPLETE")
    print("=" * 60)

    print("Images annotated:", len(annotations))
    print("Bounding boxes:", len(annotations))

    print("\nAnnotation file:")
    print(OUT)

    print("\nMain dataset modified: NO")
    print("Status: PENDING VISUAL REVIEW")


if __name__ == "__main__":
    main()
