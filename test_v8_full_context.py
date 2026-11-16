
import base64
import time
from pathlib import Path

import cv2
import requests

from computer_vision.detector import detect_objects
from genai.physical_obstruction_analyzer import parse_physical_response


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "moondream:latest"

IMAGE_DIR = Path("datasets/navigation_test_v5/images")
OUTPUT_DIR = Path("runs/v8_development/full_context")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


TEST_CASES = [
    ("outdoor_23.jpg", "skateboard", "flat_marking"),
    ("outdoor_23.jpg", "person", "raised_object"),
    ("outdoor_02.jpg", "airplane", "raised_object"),
]


PROMPT = """
Look at the image carefully.

The red rectangle identifies the subject to classify.

Is the subject inside the red rectangle:

1. A real physical object standing above the ground?
2. A flat painted marking on the ground?
3. Too unclear to determine?

Reply with exactly one of these labels:

RAISED_OBJECT
FLAT_MARKING
UNCERTAIN

Do not explain your answer.
"""


def analyze_full_context(image_path, box, output_path):

    start = time.perf_counter()

    result = {
        "status": "failed",
        "physical_type": "uncertain",
        "raw_response": "",
        "latency": 0.0
    }

    try:
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        height, width = image.shape[:2]

        x1, y1, x2, y2 = map(int, box)

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box")

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Bounding box outside image")

        # Highlight only the target detection.
        highlighted = image.copy()

        cv2.rectangle(
            highlighted,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            3
        )

        cv2.imwrite(str(output_path), highlighted)

        success, encoded = cv2.imencode(
            ".jpg",
            highlighted
        )

        if not success:
            raise ValueError("Image encoding failed")

        image_base64 = base64.b64encode(
            encoded.tobytes()
        ).decode("utf-8")

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT,
                    "images": [image_base64]
                }
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 120
            }
        }

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=90
        )

        response.raise_for_status()

        raw = (
            response.json()
            .get("message", {})
            .get("content", "")
            .strip()
        )

        result["raw_response"] = raw

        physical_type, _ = parse_physical_response(raw)

        result["status"] = "success"
        result["physical_type"] = physical_type

    except Exception as error:
        result["error"] = str(error)

    finally:
        result["latency"] = round(
            time.perf_counter() - start,
            3
        )

    return result


def main():

    print("\nVISIONASSIST V8 — FULL-IMAGE CONTEXT EXPERIMENT")

    for image_name, target_class, expected in TEST_CASES:

        image_path = IMAGE_DIR / image_name

        detections = detect_objects(
            str(image_path),
            confidence=0.25
        )

        matches = [
            d for d in detections
            if d["object"] == target_class
        ]

        if not matches:
            print("Detection missing:", image_name, target_class)
            continue

        detection = matches[0]

        output_path = (
            OUTPUT_DIR
            / f"{Path(image_name).stem}_{target_class}.jpg"
        )

        result = analyze_full_context(
            image_path,
            detection["box"],
            output_path
        )

        print("\n" + "=" * 60)
        print("Image:", image_name)
        print("YOLO class:", target_class)
        print("Expected:", expected)
        print("Status:", result["status"])
        print("Predicted:", result["physical_type"])
        print("Raw response:", result["raw_response"])
        print("Latency:", result["latency"], "seconds")

        if result.get("error"):
            print("Error:", result["error"])

        if result["status"] == "success":
            print(
                "Match:",
                result["physical_type"] == expected
            )


if __name__ == "__main__":
    main()

