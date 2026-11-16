
import cv2
import json
import numpy as np
from pathlib import Path

from computer_vision.detector import detect_objects


IMAGE_PATH = Path(
    "datasets/navigation_test_v5/images/outdoor_27.jpg"
)

ANNOTATION_PATH = Path(
    "datasets/navigation_test_v5/corridor_annotations/outdoor_27.json"
)

OUTPUT_PATH = Path(
    "runs/v7_development/outdoor_27_contact_visualization.png"
)


def calculate_overlap(box, corridor_mask):
    height, width = corridor_mask.shape

    x1, y1, x2, y2 = box

    x1 = max(0, min(width, int(x1)))
    x2 = max(0, min(width, int(np.ceil(x2))))
    y1 = max(0, min(height, int(y1)))
    y2 = max(0, min(height, int(np.ceil(y2))))

    if x2 <= x1 or y2 <= y1:
        return 0.0

    region = corridor_mask[y1:y2, x1:x2]

    overlap_pixels = np.count_nonzero(region)
    box_pixels = region.size

    return overlap_pixels / box_pixels


def calculate_bottom_center_contact(box, corridor_mask):
    height, width = corridor_mask.shape

    x1, y1, x2, y2 = box

    cx = int((x1 + x2) / 2)
    cy = int(y2) - 1

    cx = max(0, min(width - 1, cx))
    cy = max(0, min(height - 1, cy))

    return bool(corridor_mask[cy, cx] > 0)


def main():
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    height, width = image.shape[:2]

    with ANNOTATION_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    points = np.array(data["points"], dtype=np.int32)

    corridor_mask = np.zeros(
        (height, width), dtype=np.uint8
    )

    cv2.fillPoly(corridor_mask, [points], 255)

    detections = detect_objects(
        str(IMAGE_PATH),
        confidence=0.25
    )

    print("\nV7 Corridor Overlap Analysis")
    print("=" * 50)

    # Create visualization
    overlay = image.copy()
    cv2.fillPoly(overlay, [points], (0, 255, 0))

    visualization = cv2.addWeighted(
        overlay, 0.25, image, 0.75, 0
    )

    cv2.polylines(
        visualization,
        [points],
        True,
        (0, 200, 0),
        2
    )

    for detection in detections:
        box = detection["box"]

        overlap = calculate_overlap(
            box, corridor_mask
        )

        contact = calculate_bottom_center_contact(
            box, corridor_mask
        )

        print(
            f"{detection['object']:<18} "
            f"confidence={detection['confidence']:.3f} "
            f"corridor_overlap={overlap:.4f} "
            f"bottom_center_inside={contact}"
        )

        x1, y1, x2, y2 = map(int, box)

        cx = max(
            0, min(width - 1, int((x1 + x2) / 2))
        )
        cy = max(
            0, min(height - 1, int(y2) - 1)
        )

        # Green = inside corridor
        # Red = outside corridor
        color = (
            (0, 255, 0) if contact
            else (0, 0, 255)
        )

        cv2.rectangle(
            visualization,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.circle(
            visualization,
            (cx, cy),
            6,
            color,
            -1
        )

        cv2.putText(
            visualization,
            detection["object"],
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    cv2.imwrite(
        str(OUTPUT_PATH),
        visualization
    )

    print("\nVisualization saved:", OUTPUT_PATH)

    cv2.imshow(
        "V7 Contact Visualization",
        visualization
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
