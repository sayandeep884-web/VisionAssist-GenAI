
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

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "moondream:latest"

IMAGE_DIR = Path("datasets/v9_development/images")

ANNOTATION_FILE = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

OUTPUT_DIR = Path("runs/v9_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_OUTPUT_DIR = OUTPUT_DIR / "v95_outlined_images"
IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = OUTPUT_DIR / "v95_target_localization.json"
OUTPUT_CSV = OUTPUT_DIR / "v95_target_localization.csv"

TEST_IMAGES = [
    "v9_03.jpg",
    "v9_06.jpg",
    "v9_12.jpg",
    "v9_17.jpg",
]

PROMPT = (
    "What is the main visible feature on the ground "
    "in this image? Describe it briefly."
)

OUTLINED_PROMPT = (
    "What is inside the green rectangle? "
    "Describe the highlighted feature briefly."
)


# =====================================================
# LOAD ANNOTATIONS
# =====================================================

with ANNOTATION_FILE.open(
    "r", newline="", encoding="utf-8"
) as file:

    annotations = {
        row["image"]: row
        for row in csv.DictReader(file)
    }


# =====================================================
# IMAGE ENCODING
# =====================================================

def encode_image(image):

    success, encoded = cv2.imencode(
        ".jpg",
        image
    )

    if not success:
        raise ValueError("Image encoding failed")

    return base64.b64encode(
        encoded.tobytes()
    ).decode("utf-8")


# =====================================================
# DRAW TARGET RECTANGLE
# =====================================================

def draw_target_rectangle(image, box):

    outlined = image.copy()

    height, width = outlined.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise ValueError(
            f"Invalid bounding box: {box}"
        )

    thickness = max(
        3,
        int(min(width, height) * 0.004)
    )

    cv2.rectangle(
        outlined,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        thickness
    )

    return outlined


# =====================================================
# MOONDREAM INFERENCE
# =====================================================

def ask_moondream(image_base64, prompt):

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
            timeout=120,
        )

        response.raise_for_status()

        data = response.json()

        description = (
            data.get("message", {})
            .get("content", "")
            .strip()
        )

        return {
            "status": (
                "success"
                if description
                else "empty_response"
            ),
            "description": description,
            "done_reason": data.get("done_reason"),
            "generated_tokens": data.get("eval_count"),
            "latency": round(
                time.perf_counter() - start,
                3
            ),
        }

    except Exception as error:

        return {
            "status": "failed",
            "description": str(error),
            "done_reason": None,
            "generated_tokens": None,
            "latency": round(
                time.perf_counter() - start,
                3
            ),
        }


# =====================================================
# SAVE RESULTS
# =====================================================

results = []


def save_results():

    with OUTPUT_JSON.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=4
        )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "ground_truth",
                "configuration",
                "prompt",
                "status",
                "description",
                "done_reason",
                "generated_tokens",
                "latency",
            ]
        )

        writer.writeheader()
        writer.writerows(results)


# =====================================================
# RUN EXPERIMENT
# =====================================================

print("\nVISIONASSIST V9.5 TARGET LOCALIZATION")
print("=" * 65)

for index, filename in enumerate(TEST_IMAGES, start=1):

    if filename not in annotations:
        raise ValueError(
            f"Missing annotation: {filename}"
        )

    row = annotations[filename]

    image_path = IMAGE_DIR / filename

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    box = [
        row["x1"],
        row["y1"],
        row["x2"],
        row["y2"],
    ]

    outlined_image = draw_target_rectangle(
        image,
        box
    )

    outlined_path = (
        IMAGE_OUTPUT_DIR
        / f"{Path(filename).stem}_outlined.jpg"
    )

    cv2.imwrite(
        str(outlined_path),
        outlined_image
    )

    configurations = [
        ("original", image, PROMPT),
        ("outlined", outlined_image, OUTLINED_PROMPT),
    ]

    print(f"\n[{index}/4] {filename}")
    print("Ground truth:", row["label"])

    for config_name, test_image, prompt in configurations:

        output = ask_moondream(
            encode_image(test_image),
            prompt
        )

        result = {
            "image": filename,
            "ground_truth": row["label"],
            "configuration": config_name,
            "prompt": prompt,
            **output,
        }

        results.append(result)

        print(f"\n  Configuration: {config_name}")
        print("  Status:", output["status"])
        print("  Description:", output["description"])
        print("  Latency:", output["latency"], "seconds")

        save_results()


# =====================================================
# SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("V9.5 DIAGNOSTIC COMPLETE")
print("=" * 65)

print("Images tested:", len(TEST_IMAGES))
print("Total requests:", len(results))

print("\nResults:", OUTPUT_JSON)
print("CSV:", OUTPUT_CSV)
print("Outlined images:", IMAGE_OUTPUT_DIR)

print("=" * 65)
