import base64
import csv
import json
import time
from pathlib import Path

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
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "v97_visual_recognition.csv"
OUTPUT_JSON = OUTPUT_DIR / "v97_visual_recognition.json"

PROMPT = (
    "What is shown in this image? "
    "Describe the main object."
)


# =====================================================
# LOAD DATASET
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

def encode_image(image_path):

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with image_path.open("rb") as file:
        return base64.b64encode(
            file.read()
        ).decode("utf-8")


# =====================================================
# MOONDREAM INFERENCE
# =====================================================

def analyze_image(image_path):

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
        image_base64 = encode_image(image_path)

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


def save_results():

    with OUTPUT_JSON.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    fieldnames = [
        "image",
        "ground_truth",
        "status",
        "description",
        "done_reason",
        "generated_tokens",
        "latency",
        "error",
    ]

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)


# =====================================================
# RUN EVALUATION
# =====================================================

print("\nVISIONASSIST V9.7 VISUAL RECOGNITION")
print("=" * 65)

for index, row in enumerate(annotations, start=1):

    filename = row["image"]
    ground_truth = row["label"]

    image_path = IMAGE_DIR / filename

    print(f"\n[{index}/20] {filename}")
    print("Ground truth:", ground_truth)

    output = analyze_image(image_path)

    result = {
        "image": filename,
        "ground_truth": ground_truth,
        **output,
    }

    results.append(result)

    print("Status:", output["status"])
    print("Description:", output["description"])
    print("Done reason:", output["done_reason"])
    print("Latency:", output["latency"], "seconds")

    save_results()


# =====================================================
# SUMMARY
# =====================================================

successful = [
    result for result in results
    if result["status"] == "success"
]

empty = [
    result for result in results
    if result["status"] == "empty_response"
]

failed = [
    result for result in results
    if result["status"] == "failed"
]

average_latency = (
    sum(result["latency"] for result in results)
    / len(results)
    if results else 0
)

print("\n" + "=" * 65)
print("V9.7 EVALUATION COMPLETE")
print("=" * 65)

print("Total images:", len(results))
print("Nonempty responses:", len(successful))
print("Empty responses:", len(empty))
print("Failed requests:", len(failed))
print("Average latency:", round(average_latency, 3), "seconds")

print("\nResults saved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)

print("=" * 65)