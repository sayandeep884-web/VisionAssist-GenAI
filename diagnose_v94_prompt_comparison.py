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

OUTPUT_JSON = OUTPUT_DIR / "v94_prompt_comparison.json"
OUTPUT_CSV = OUTPUT_DIR / "v94_prompt_comparison.csv"

TEST_IMAGES = [
    "v9_03.jpg",  # Traffic cone
    "v9_06.jpg",  # Zebra crossing
    "v9_12.jpg",  # Tree shadow
    "v9_17.jpg",  # Potholes
]

# =====================================================
# THREE PROMPTS
# =====================================================

PROMPTS = {
    "A_simple": (
        "What is shown in this image? "
        "Describe the main object."
    ),

    "B_v92_original": (
        "Describe the main visible subject in this image "
        "using one short sentence. "
        "Mention what it physically looks like. "
        "Do not classify it into predefined categories."
    ),

    "C_ground_focused": (
        "What is the main visible feature in this image? "
        "Describe its appearance and how it relates "
        "to the ground."
    ),
}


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
# PREPARE IMAGE
# =====================================================

def prepare_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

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
# MOONDREAM REQUEST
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
# SAVE PROGRESS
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
                "prompt_type",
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

print("\nVISIONASSIST V9.4 PROMPT COMPARISON")
print("=" * 65)

for image_index, filename in enumerate(
    TEST_IMAGES,
    start=1
):

    if filename not in annotations:
        raise ValueError(
            f"Missing annotation: {filename}"
        )

    ground_truth = annotations[filename]["label"]

    image_path = IMAGE_DIR / filename

    image_base64 = prepare_image(image_path)

    print(f"\n[{image_index}/4] {filename}")
    print("Ground truth:", ground_truth)

    for prompt_name, prompt in PROMPTS.items():

        print(f"\n  Testing: {prompt_name}")

        output = ask_moondream(
            image_base64,
            prompt
        )

        result = {
            "image": filename,
            "ground_truth": ground_truth,
            "prompt_type": prompt_name,
            "prompt": prompt,
            **output,
        }

        results.append(result)

        print("  Status:", output["status"])
        print("  Description:", output["description"])
        print("  Done reason:", output["done_reason"])
        print("  Generated tokens:", output["generated_tokens"])
        print("  Latency:", output["latency"], "seconds")

        save_results()


# =====================================================
# SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("V9.4 DIAGNOSTIC COMPLETE")
print("=" * 65)

print("Images tested:", len(TEST_IMAGES))
print("Prompts tested:", len(PROMPTS))
print("Total requests:", len(results))

for prompt_name in PROMPTS:

    prompt_results = [
        result
        for result in results
        if result["prompt_type"] == prompt_name
    ]

    nonempty = sum(
        result["status"] == "success"
        for result in prompt_results
    )

    print(
        f"{prompt_name}: "
        f"{nonempty}/{len(prompt_results)} "
        "nonempty responses"
    )

print("\nResults saved:")
print(OUTPUT_JSON)
print(OUTPUT_CSV)

print("=" * 65)
