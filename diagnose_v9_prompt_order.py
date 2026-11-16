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

MODEL = "moondream:latest"
OLLAMA_URL = "http://localhost:11434/api/chat"

IMAGE_DIR = Path("datasets/v9_development/images")
GT_PATH = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v9_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "prompt_order_diagnostic.csv"

LABELS = [
    "raised_object",
    "flat_marking",
    "shadow",
    "ground_hazard",
]

# One image per category
TEST_IMAGES = [
    "v9_03.jpg",  # Raised object: traffic cone
    "v9_06.jpg",  # Flat marking: zebra crossing
    "v9_12.jpg",  # Shadow: tree shadow
    "v9_17.jpg",  # Ground hazard: potholes
]

# =====================================================
# PROMPT DEFINITIONS
# =====================================================

DEFINITIONS = {
    "raised_object":
        "A real three-dimensional object standing above "
        "the ground, such as a bicycle or traffic cone.",

    "flat_marking":
        "Paint or a symbol applied directly to the "
        "ground, such as a zebra crossing or road arrow.",

    "shadow":
        "A dark shape produced by blocked light on "
        "the ground, not itself a physical object.",

    "ground_hazard":
        "A damaged, uneven, wet, or open walking "
        "surface, such as a puddle or pothole.",
}

PROMPT_ORDERS = {
    "original": [
        "raised_object",
        "flat_marking",
        "shadow",
        "ground_hazard",
    ],
    "reversed": [
        "ground_hazard",
        "shadow",
        "flat_marking",
        "raised_object",
    ],
}


def build_prompt(order):
    lines = [
        "Examine the main subject in this image.",
        "",
        "Classify its physical appearance into "
        "exactly one category:",
        "",
    ]

    for label in order:
        lines.append(label.upper() + ":")
        lines.append(DEFINITIONS[label])
        lines.append("")

    lines.append("Reply with exactly one label:")
    lines.extend(label.upper() for label in order)
    lines.append("")
    lines.append("Do not explain your answer.")

    return "\n".join(lines)


# =====================================================
# LOAD ANNOTATIONS
# =====================================================

with GT_PATH.open(
    "r", newline="", encoding="utf-8"
) as f:
    annotations = {
        row["image"]: row
        for row in csv.DictReader(f)
    }


# =====================================================
# CREATE THE SAME 100% PADDED CROP AS V9
# =====================================================

def create_crop(image_path, box):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    height, width = image.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise ValueError(f"Invalid bounding box: {box}")

    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = max(20, int(box_width * 1.0))
    pad_y = max(20, int(box_height * 1.0))

    left = max(0, x1 - pad_x)
    top = max(0, y1 - pad_y)
    right = min(width, x2 + pad_x)
    bottom = min(height, y2 + pad_y)

    crop = image[top:bottom, left:right]

    if crop.size == 0:
        raise ValueError("Empty crop")

    success, encoded = cv2.imencode(".jpg", crop)

    if not success:
        raise ValueError("Image encoding failed")

    return base64.b64encode(
        encoded.tobytes()
    ).decode("utf-8")


# =====================================================
# MOONDREAM INFERENCE
# =====================================================

def classify(image_base64, prompt):

    start = time.perf_counter()

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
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

        raw = (
            response.json()
            .get("message", {})
            .get("content", "")
            .strip()
        )

        normalized = (
            raw.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .strip(" \n\t\r.:")
        )

        prediction = (
            normalized
            if normalized in LABELS
            else "invalid_response"
        )

        return {
            "prediction": prediction,
            "raw_response": raw,
            "status": "success",
            "latency": round(
                time.perf_counter() - start, 3
            ),
        }

    except Exception as error:
        return {
            "prediction": "failed",
            "raw_response": str(error),
            "status": "failed",
            "latency": round(
                time.perf_counter() - start, 3
            ),
        }


# =====================================================
# RUN EXPERIMENT
# =====================================================

results = []

print("\nV9 PROMPT-ORDER DIAGNOSTIC")
print("=" * 65)

for filename in TEST_IMAGES:

    row = annotations[filename]

    ground_truth = row["label"]

    box = [
        row["x1"],
        row["y1"],
        row["x2"],
        row["y2"],
    ]

    image_base64 = create_crop(
        IMAGE_DIR / filename,
        box
    )

    print(f"\nImage: {filename}")
    print(f"Ground truth: {ground_truth}")

    for order_name, label_order in PROMPT_ORDERS.items():

        prompt = build_prompt(label_order)

        output = classify(image_base64, prompt)

        result = {
            "image": filename,
            "ground_truth": ground_truth,
            "prompt_order": order_name,
            "first_label": label_order[0],
            "prediction": output["prediction"],
            "status": output["status"],
            "latency": output["latency"],
            "raw_response": output["raw_response"],
        }

        results.append(result)

        print(
            f"  {order_name:<9} -> "
            f"{output['prediction']:<18} "
            f"({output['latency']}s)"
        )

# =====================================================
# SAVE RESULTS
# =====================================================

with OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image",
            "ground_truth",
            "prompt_order",
            "first_label",
            "prediction",
            "status",
            "latency",
            "raw_response",
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# =====================================================
# DIAGNOSTIC SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("PROMPT-ORDER COMPARISON")
print("=" * 65)

for filename in TEST_IMAGES:

    image_results = [
        r for r in results
        if r["image"] == filename
    ]

    original = next(
        r for r in image_results
        if r["prompt_order"] == "original"
    )

    reversed_result = next(
        r for r in image_results
        if r["prompt_order"] == "reversed"
    )

    print(
        f"{filename}: "
        f"original={original['prediction']}, "
        f"reversed={reversed_result['prediction']}"
    )

valid_results = [
    r for r in results
    if r["prediction"] in LABELS
]

first_label_count = sum(
    r["prediction"] == r["first_label"]
    for r in valid_results
)

print("\nValid predictions:", len(valid_results))
print(
    "Predictions matching first label:",
    first_label_count
)

print("\nSaved:", OUTPUT_CSV)
print("=" * 65)
