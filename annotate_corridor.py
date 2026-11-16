import cv2
import json
import argparse
from pathlib import Path
import numpy as np

IMAGE_DIR = Path("datasets/navigation_test_v5/images")
OUTPUT_DIR = Path(
    "datasets/navigation_test_v5/corridor_annotations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def annotate(image_name):
    image_path = IMAGE_DIR / image_name
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    height, width = image.shape[:2]
    points = []

    output_path = OUTPUT_DIR / f"{Path(image_name).stem}.json"

    def mouse_callback(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([int(x), int(y)])
            print(f"Point added: ({x}, {y})")

    cv2.namedWindow("V7 Corridor Annotation")
    cv2.setMouseCallback(
        "V7 Corridor Annotation",
        mouse_callback
    )

    print("\nV7 Walking-Corridor Annotation")
    print("--------------------------------")
    print("Left click: Add polygon point")
    print("U: Undo last point")
    print("R: Reset all points")
    print("S: Save polygon (minimum 3 points)")
    print("Q: Quit without saving")

    while True:
        display = image.copy()

        if points:
            for i, point in enumerate(points):
                cv2.circle(
                    display,
                    tuple(point),
                    5,
                    (0, 255, 255),
                    -1
                )

                cv2.putText(
                    display,
                    str(i + 1),
                    (point[0] + 6, point[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1
                )

            if len(points) >= 2:
                cv2.polylines(
                    display,
                    [np.array(points, dtype=np.int32)],
                    False,
                    (0, 255, 255),
                    2
                )

            if len(points) >= 3:
                overlay = display.copy()

                cv2.fillPoly(
                    overlay,
                    [np.array(points, dtype=np.int32)],
                    (0, 255, 0)
                )

                display = cv2.addWeighted(
                    overlay, 0.20, display, 0.80, 0
                )

        cv2.imshow("V7 Corridor Annotation", display)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("u") and points:
            points.pop()

        elif key == ord("r"):
            points.clear()

        elif key == ord("s"):
            if len(points) < 3:
                print("At least 3 points required.")
                continue

            polygon = np.array(points, dtype=np.int32)

            if cv2.contourArea(polygon) <= 0:
                print("Invalid polygon area.")
                continue

            data = {
                "image": image_name,
                "image_width": width,
                "image_height": height,
                "annotation_type": "manual_walking_corridor",
                "points": points
            }

            with output_path.open(
                "w", encoding="utf-8"
            ) as f:
                json.dump(data, f, indent=4)

            print(f"\nSaved annotation: {output_path}")
            break

        elif key == ord("q"):
            print("Annotation cancelled.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
        help="Image filename, e.g. outdoor_27.jpg"
    )

    args = parser.parse_args()
    annotate(args.image)