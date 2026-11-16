import base64
import csv
import json
import time
from pathlib import Path

import cv2
import requests


# =====================================================
# CONFIGURATION
# =====================================================

MODEL = "moondream:latest"
OLLAMA_URL = "http://localhost:11434/api/chat"

IMAGE_DIR = Path("datasets/v9_development/images")
ANNOTATION_FILE = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v9_development")
CROP_DIR = OUTPUT_DIR / "v98_crops"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "v98_recognition_results.csv"
OUTPUT_JSON = OUTPUT_DIR / "v98_recognition_results.json"

PROMPT = (
    "What is shown in this image? "
    "Describe the main object."
)

# 0.25 adds context around the annotated region.
PADDING_RATIO = 0.25


# =====================================================
# LOAD ANNOTATIONS
# =====================================================

with ANNOTATION_FILE.open(
    "r", newline="", encoding="utf-8"
) as file:
    annotations = list(csv.DictReader(file))

if len(annotations) != 20:
    raise ValueError(
        f"Expected 20 annotations, found {len(annotations)}"
    )


# =====================================================
# IMAGE ENCODING
# =====================================================

def encode_image(image):

    success, encoded = cv2.imencode(".jpg", image)

    if not success:
        raise ValueError("Image encoding failed")

    return base64.b64encode(
        encoded.tobytes()
    ).decode("utf-8")


# =====================================================
# TARGET CROP
# =====================================================

def crop_target(image, annotation):

    height, width = image.shape[:2]

    x1 = float(annotation["x1"])
    y1 = float(annotation["y1"])
    x2 = float(annotation["x2"])
    y2 = float(annotation["y2"])

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise ValueError(
            f"Invalid bounding box: {x1, y1, x2, y2}"
        )

    box_width = x2 - x1
    box_height = y2 - y1

    padding_x = box_width * PADDING_RATIO
    padding_y = box_height * PADDING_RATIO

    crop_x1 = max(0, int(x1 - padding_x))
    crop_y1 = max(0, int(y1 - padding_y))
    crop_x2 = min(width, int(x2 + padding_x))
    crop_y2 = min(height, int(y2 + padding_y))

    crop = image[
        crop_y1:crop_y2,
        crop_x1:crop_x2
    ]

    if crop.size == 0:
        raise ValueError("Empty target crop")

    return crop


# =====================================================
# MOONDREAM INFERENCE
# =====================================================

def analyze_image(image):

    start = time.perf_counter()

    result = {
        "status": "failed",
        "description": "",
        "done_reason": None,
        "generated_tokens": None,
        "latency": 0.0,
        "error": "",
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": PROMPT,
                        "images": [encode_image(image)],
                    }
                ],
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": 0.1,
                    "num_predict": 120,
                },
            },
            timeout=120,
        )

        response.raise_for_status()

        data = response.json()

        description = (
            data.get("message", {})
            .get("content", "")
            .strip()
        )

        result.update({
            "status": (
                "success"
                if description
                else "empty_response"
            ),
            "description": description,
            "done_reason": data.get("done_reason"),
            "generated_tokens": data.get("eval_count"),
        })

    except Exception as error:
        result["error"] = str(error)

    finally:
        result["latency"] = round(
            time.perf_counter() - start,
            3
        )

    return result


# =====================================================
# SAVE RESULTS
# =====================================================

results = []

FIELDS = [
    "image",
    "ground_truth",
    "configuration",
    "status",
    "description",
    "done_reason",
    "generated_tokens",
    "latency",
    "error",
]


def save_results():

    with OUTPUT_JSON.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(results)


# =====================================================
# RUN EVALUATION
# =====================================================

print("\nVISIONASSIST V9.8 ANNOTATION-GUIDED EVALUATION")
print("=" * 65)

for index, annotation in enumerate(annotations, start=1):

    filename = annotation["image"]
    label = annotation["label"]

    image_path = IMAGE_DIR / filename
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    crop = crop_target(image, annotation)

    crop_path = (
        CROP_DIR / f"{Path(filename).stem}_crop.jpg"
    )

    if not cv2.imwrite(str(crop_path), crop):
        raise IOError(f"Could not save {crop_path}")

    configurations = [
        ("full_image", image),
        ("target_crop", crop),
    ]

    print(f"\n[{index}/20] {filename}")
    print("Ground truth:", label)

    for configuration, test_image in configurations:

        output = analyze_image(test_image)

        result = {
            "image": filename,
            "ground_truth": label,
            "configuration": configuration,
            **output,
        }

        results.append(result)

        print(f"\n  Configuration: {configuration}")
        print("  Status:", output["status"])
        print("  Description:", output["description"])
        print("  Latency:", output["latency"], "seconds")

        save_results()


# =====================================================
# SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("V9.8 EVALUATION COMPLETE")
print("=" * 65)

for configuration in ["full_image", "target_crop"]:

    subset = [
        row for row in results
        if row["configuration"] == configuration
    ]

    nonempty = sum(
        row["status"] == "success"
        for row in subset
    )

    average_latency = (
        sum(row["latency"] for row in subset)
        / len(subset)
    )

    print(f"\n{configuration}")
    print("Nonempty responses:", nonempty, "/", len(subset))
    print("Average latency:", round(average_latency, 3), "seconds")

print("\nResults saved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)
print("Crops:", CROP_DIR)

print("=" * 65)
