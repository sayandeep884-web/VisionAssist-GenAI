import base64
import requests
import json
import time

image_path = "camera_frame.jpg"

prompt = """
Look at the image and describe the main visible obstacle in one short sentence.
Mention the object and whether it is on the left, center, or right.
Do not give navigation instructions.
"""

with open(image_path, "rb") as f:
    image_base64 = base64.b64encode(
        f.read()
    ).decode("utf-8")

payload = {
    "model": "moondream:latest",
    "messages": [
        {
            "role": "user",
            "content": prompt,
            "images": [image_base64]
        }
    ],
    "stream": False
}

print("Testing Moondream navigation response...\n")

start = time.perf_counter()

response = requests.post(
    "http://localhost:11434/api/chat",
    json=payload,
    timeout=30
)

elapsed = time.perf_counter() - start

print("Time:", round(elapsed, 3), "seconds")
print("HTTP Status:", response.status_code)

data = response.json()

print("\nComplete response:")
print(json.dumps(data, indent=2))