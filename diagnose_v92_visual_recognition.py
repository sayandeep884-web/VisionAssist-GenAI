import csv
import json
import time
import base64
from pathlib import Path

import cv2
import requests


# =====================================================
# CONFIGURATION
# =====================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "moondream:latest"

IMAGE_DIR = Path("datasets/v9_development/images")
ANNOTATIONS = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v9_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = OUTPUT_DIR / "v92_visual_recognition.json"
CROP_DIR = OUTPUT_DIR / "v92_crops"
CROP_DIR.mkdir(parents=True, exist_ok=True)

TEST_IMAGES = [
    "v9_03.jpg",  # Traffic cone
    "v9_06.jpg",  # Zebra crossing
    "v9_12.jpg",  # Tree shadow
    "v9_17.jpg",  # Potholes
]

# Two crop configurations:
# 0.0 = annotated bounding box only
# 1.0 = 100% padding, same as V9
CROP_SETTINGS = {
    "tight_crop": 0.0,
    "padded_crop": 1.0,
}

PROMPT = (
    "Describe the main visible subject in this image "
    "using one short sentence. "
    "Mention what it physically looks like. "
    "Do not classify it into predefined categories."
)


# =====================================================
# LOAD ANNOTATIONS
# =====================================================

with ANNOTATIONS.open(
    "r", newline="", encoding="utf-8"
) as f:
    annotations = {
        row["image"]: row
        for row in csv.DictReader(f)
    }


# =====================================================
# CREATE CROP
# =====================================================

def create_crop(image_path, box, padding):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    height, width = image.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise ValueError(
            f"Invalid bounding box: {box}"
        )

    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = int(box_width * padding)
    pad_y = int(box_height * padding)

    left = max(0, x1 - pad_x)
    top = max(0, y1 - pad_y)

    right = min(width, x2 + pad_x)
    bottom = min(height, y2 + pad_y)

    crop = image[top:bottom, left:right]

    if crop.size == 0:
        raise ValueError("Empty image crop")

    return crop


# =====================================================
# ASK MOONDREAM
# =====================================================

def describe_image(crop):

    start = time.perf_counter()

    success, encoded = cv2.imencode(
        ".jpg",
        crop
    )

    if not success:
        raise ValueError("Image encoding failed")

    image_base64 = base64.b64encode(
        encoded.tobytes()
    ).decode("utf-8")

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT,
                    "images": [image_base64],
                }
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 120,
            },
        },
        timeout=90,
    )

    response.raise_for_status()

    data = response.json()

    description = (
        data.get("message", {})
        .get("content", "")
        .strip()
    )

    return {
        "description": description,
        "latency": round(
            time.perf_counter() - start,
            3
        ),
        "status": (
            "success" if description else "empty_response"
        ),
    }


# =====================================================
# RUN EXPERIMENT
# =====================================================

results = []

print("\nVISIONASSIST V9.2 VISUAL RECOGNITION")
print("=" * 65)

for filename in TEST_IMAGES:

    if filename not in annotations:
        raise ValueError(
            f"Missing annotation: {filename}"
        )

    row = annotations[filename]

    box = [
        row["x1"],
        row["y1"],
        row["x2"],
        row["y2"],
    ]

    print(f"\nImage: {filename}")
    print("Ground truth:", row["label"])

    for crop_name, padding in CROP_SETTINGS.items():

        crop = create_crop(
            IMAGE_DIR / filename,
            box,
            padding
        )

        crop_path = CROP_DIR / (
            f"{Path(filename).stem}_{crop_name}.jpg"
        )

        cv2.imwrite(str(crop_path), crop)

        try:
            output = describe_image(crop)

        except Exception as error:
            output = {
                "description": str(error),
                "latency": None,
                "status": "failed",
            }

        result = {
            "image": filename,
            "ground_truth": row["label"],
            "crop_type": crop_name,
            "padding": padding,
            "crop_path": str(crop_path),
            **output,
        }

        results.append(result)

        print(f"\n  Crop: {crop_name}")
        print(f"  Status: {output['status']}")
        print(f"  Description: {output['description']}")
        print(f"  Latency: {output['latency']} seconds")

        # Save progress after every request.
        with OUTPUT_JSON.open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(results, f, indent=4)


# =====================================================
# SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("V9.2 DIAGNOSTIC COMPLETE")
print("=" * 65)

print("Images:", len(TEST_IMAGES))
print("Crop configurations:", len(CROP_SETTINGS))
print("Total requests:", len(results))

print("\nResults saved:", OUTPUT_JSON)
print("Crops saved:", CROP_DIR)
print("=" * 65)
