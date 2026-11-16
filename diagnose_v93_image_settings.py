import csv
import json
import time
from pathlib import Path
import base64
import cv2
import requests


IMAGE_PATH = Path(
    "datasets/v9_development/images/v9_03.jpg"
)

ANNOTATIONS = Path(
    "datasets/v9_development/annotations/ground_truth.csv"
)

CROP_DIR = Path("runs/v9_development/v92_crops")

OUTPUT = Path(
    "runs/v9_development/v93_image_settings.json"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

PROMPT = (
    "What is shown in this image? "
    "Describe the main object."
)

OLLAMA_URL = "http://localhost:11434/api/chat"


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(
            f.read()
        ).decode("utf-8")


def run_test(name, image_path, custom_settings=False):

    payload = {
        "model": "moondream:latest",
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [encode_image(image_path)],
            }
        ],
        "stream": False,
    }

    if custom_settings:
        payload["options"] = {
            "temperature": 0.1,
            "num_predict": 120,
        }
        payload["keep_alive"] = "10m"

    start = time.perf_counter()

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120,
        )

        response.raise_for_status()

        data = response.json()

        result = {
            "test": name,
            "image": str(image_path),
            "custom_settings": custom_settings,
            "status": "success",
            "description": data.get(
                "message", {}
            ).get("content", "").strip(),
            "done_reason": data.get("done_reason"),
            "prompt_tokens": data.get("prompt_eval_count"),
            "generated_tokens": data.get("eval_count"),
            "latency": round(
                time.perf_counter() - start, 3
            ),
        }

    except Exception as error:
        result = {
            "test": name,
            "image": str(image_path),
            "custom_settings": custom_settings,
            "status": "failed",
            "description": str(error),
            "latency": round(
                time.perf_counter() - start, 3
            ),
        }

    return result


# =====================================================
# VERIFY CROPS FROM V9.2
# =====================================================

tight_crop = (
    CROP_DIR / "v9_03_tight_crop.jpg"
)

padded_crop = (
    CROP_DIR / "v9_03_padded_crop.jpg"
)

for path in [
    IMAGE_PATH,
    tight_crop,
    padded_crop,
]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing image: {path}"
        )


# =====================================================
# EXPERIMENTS
# =====================================================

experiments = [
    ("A_original_default", IMAGE_PATH, False),
    ("B_original_custom", IMAGE_PATH, True),
    ("C_tight_default", tight_crop, False),
    ("D_padded_default", padded_crop, False),
]

results = []

print("\nV9.3 IMAGE AND SETTINGS DIAGNOSTIC")
print("=" * 65)

for name, image_path, custom in experiments:

    print(f"\nRunning: {name}")

    result = run_test(
        name,
        image_path,
        custom
    )

    results.append(result)

    print("Status:", result["status"])
    print("Description:", result["description"])
    print("Done reason:", result.get("done_reason"))
    print("Generated tokens:", result.get("generated_tokens"))
    print("Latency:", result["latency"], "seconds")

    with OUTPUT.open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=4)

print("\n" + "=" * 65)
print("DIAGNOSTIC COMPLETE")
print("Results saved:", OUTPUT)
print("=" * 65)
