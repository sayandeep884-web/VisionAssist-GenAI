import base64
import requests
from pathlib import Path

IMAGE_PATH = Path(
    "datasets/v9_development/images/v9_03.jpg"
).resolve()

PROMPT = (
    "What is shown in this image? "
    "Describe the main object."
)

# Read the ORIGINAL image without cropping.
with open(IMAGE_PATH, "rb") as file:
    image_base64 = base64.b64encode(
        file.read()
    ).decode("utf-8")

payload = {
    "model": "moondream:latest",
    "messages": [
        {
            "role": "user",
            "content": PROMPT,
            "images": [image_base64],
        }
    ],
    "stream": False,
}

response = requests.post(
    "http://localhost:11434/api/chat",
    json=payload,
    timeout=120
)

response.raise_for_status()

data = response.json()

print("\nMOONDREAM DIRECT API TEST")
print("=" * 60)

print("Image:", IMAGE_PATH)
print("Prompt:", PROMPT)

print("\nModel response:")
print(
    data.get("message", {}).get("content", "")
)

print("\nGeneration metadata:")
print("Done reason:", data.get("done_reason"))
print("Prompt tokens:", data.get("prompt_eval_count"))
print("Generated tokens:", data.get("eval_count"))

print("=" * 60)
