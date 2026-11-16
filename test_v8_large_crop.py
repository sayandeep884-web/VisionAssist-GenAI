import base64
import csv
import time
from pathlib import Path

import cv2
import requests

from computer_vision.detector import detect_objects
from genai.physical_obstruction_analyzer import parse_physical_response


# =====================================================
# CONFIGURATION
# =====================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "moondream:latest"

IMAGE_DIR = Path("datasets/navigation_test_v5/images")
OUTPUT_DIR = Path("runs/v8_development/large_crop")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "large_crop_results.csv"

# Padding relative to bounding-box dimensions.
PADDING_RATIO = 1.0

TEST_CASES = [
    ("outdoor_23.jpg", "skateboard", "flat_marking"),
    ("outdoor_23.jpg", "person", "raised_object"),
    ("outdoor_02.jpg", "airplane", "raised_object"),
]


# Keep the classification question consistent
# with the previous simplified-crop experiment.
PROMPT = """
Look at the image carefully.

Is the main subject:

1. A real physical object standing above the ground?
2. A flat painted marking on the ground?
3. Too unclear to determine?

Reply with exactly one of these labels:

RAISED_OBJECT
FLAT_MARKING
UNCERTAIN

Do not explain your answer.
"""


# =====================================================
# ANALYZE ONE DETECTION
# =====================================================

def analyze_large_crop(image_path, box, output_path):

    start = time.perf_counter()

    result = {
        "status": "failed",
        "physical_type": "uncertain",
        "raw_response": "",
        "error": "",
        "latency": 0.0
    }

    try:
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        height, width = image.shape[:2]

        x1, y1, x2, y2 = map(float, box)

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box")

        box_width = x2 - x1
        box_height = y2 - y1

        pad_x = max(20, int(box_width * PADDING_RATIO))
        pad_y = max(20, int(box_height * PADDING_RATIO))

        left = max(0, int(x1) - pad_x)
        top = max(0, int(y1) - pad_y)
        right = min(width, int(x2) + pad_x)
        bottom = min(height, int(y2) + pad_y)

        crop = image[top:bottom, left:right]

        if crop.size == 0:
            raise ValueError("Empty crop")

        if not cv2.imwrite(str(output_path), crop):
            raise ValueError("Could not save crop")

        success, encoded = cv2.imencode(".jpg", crop)

        if not success:
            raise ValueError("Could not encode crop")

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


# =====================================================
# MAIN EXPERIMENT
# =====================================================

def main():

    print("\nVISIONASSIST V8 — LARGE CROP EXPERIMENT")

    results = []

    for image_name, target_class, expected in TEST_CASES:

        image_path = IMAGE_DIR / image_name

        detections = detect_objects(
            str(image_path),
            confidence=0.25
        )

        matches = [
            detection
            for detection in detections
            if detection["object"] == target_class
        ]

        if not matches:
            print("Detection missing:", image_name, target_class)
            continue

        detection = matches[0]

        output_path = (
            OUTPUT_DIR
            / f"{Path(image_name).stem}_{target_class}.jpg"
        )

        result = analyze_large_crop(
            image_path,
            detection["box"],
            output_path
        )

        correct = (
            result["status"] == "success"
            and result["physical_type"] == expected
        )

        row = {
            "image": image_name,
            "yolo_class": target_class,
            "expected": expected,
            "predicted": result["physical_type"],
            "status": result["status"],
            "correct": correct,
            "raw_response": result["raw_response"],
            "latency": result["latency"],
            "error": result["error"]
        }

        results.append(row)

        print("\n" + "=" * 60)
        print("Image:", image_name)
        print("YOLO class:", target_class)
        print("Expected:", expected)
        print("Predicted:", result["physical_type"])
        print("Status:", result["status"])
        print("Correct:", correct)
        print("Raw response:", result["raw_response"])
        print("Latency:", result["latency"], "seconds")

        if result["error"]:
            print("Error:", result["error"])

    if results:
        with open(
            CSV_PATH,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        print("\nResults saved:", CSV_PATH)

        successful = [
            row for row in results
            if row["status"] == "success"
        ]

        correct_count = sum(
            row["correct"] for row in successful
        )

        print(
            "Correct classifications:",
            f"{correct_count}/{len(successful)}"
        )


if __name__ == "__main__":
    main()
