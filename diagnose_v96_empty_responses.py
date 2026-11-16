import base64
import json
import time
from pathlib import Path

import requests


# =====================================================
# CONFIGURATION
# =====================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "moondream:latest"

IMAGE_DIR = Path("datasets/v9_development/images")

OUTLINED_DIR = Path(
    "runs/v9_development/v95_outlined_images"
)

OUTPUT_DIR = Path("runs/v9_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "v96_empty_response_diagnostic.json"

ORIGINAL_IMAGE = IMAGE_DIR / "v9_03.jpg"
OUTLINED_IMAGE = OUTLINED_DIR / "v9_03_outlined.jpg"

# =====================================================
# PROMPTS
# =====================================================

SIMPLE_PROMPT = (
    "What is shown in this image? "
    "Describe the main object."
)

RECTANGLE_PROMPT = (
    "What is inside the green rectangle? "
    "Describe the highlighted feature briefly."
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

def run_test(test_name, image_path, prompt):

    start = time.perf_counter()

    result = {
        "test": test_name,
        "image": str(image_path),
        "prompt": prompt,
        "status": "failed",
        "description": "",
        "done_reason": None,
        "prompt_tokens": None,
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

        result.update({
            "status": (
                "success"
                if description
                else "empty_response"
            ),
            "description": description,
            "done_reason": data.get("done_reason"),
            "prompt_tokens": data.get("prompt_eval_count"),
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
# FOUR CONTROLLED TESTS
# =====================================================

TESTS = [
    (
        "A_original_simple",
        ORIGINAL_IMAGE,
        SIMPLE_PROMPT,
    ),
    (
        "B_outlined_simple",
        OUTLINED_IMAGE,
        SIMPLE_PROMPT,
    ),
    (
        "C_original_rectangle_prompt",
        ORIGINAL_IMAGE,
        RECTANGLE_PROMPT,
    ),
    (
        "D_outlined_rectangle_prompt",
        OUTLINED_IMAGE,
        RECTANGLE_PROMPT,
    ),
]


# =====================================================
# RUN EXPERIMENT
# =====================================================

results = []

print("\nVISIONASSIST V9.6 EMPTY RESPONSE DIAGNOSTIC")
print("=" * 65)

for test_name, image_path, prompt in TESTS:

    print(f"\nRunning: {test_name}")

    output = run_test(
        test_name,
        image_path,
        prompt
    )

    results.append(output)

    print("Status:", output["status"])
    print("Description:", repr(output["description"]))
    print("Done reason:", output["done_reason"])
    print("Prompt tokens:", output["prompt_tokens"])
    print("Generated tokens:", output["generated_tokens"])
    print("Latency:", output["latency"], "seconds")

    if output["error"]:
        print("Error:", output["error"])

    # Save after every test.
    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=4
        )


# =====================================================
# SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("V9.6 DIAGNOSTIC SUMMARY")
print("=" * 65)

for result in results:
    print(
        f"{result['test']:<30} "
        f"{result['status']:<16} "
        f"tokens={result['generated_tokens']}"
    )

print("\nResults saved:", OUTPUT_FILE)
print("=" * 65)