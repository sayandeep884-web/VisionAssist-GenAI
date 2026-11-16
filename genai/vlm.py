import base64
import requests
import re


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "moondream:latest"


def is_valid_scene_context(text):
    """
    Basic validation for Moondream's scene description.
    """

    if not text:
        return False

    text = text.strip()

    # Too short
    if len(text) < 10:
        return False

    # Obvious malformed beginnings
    invalid_starts = [
        "urn",
        "xtremely",
        "xtreme",
        "he image",
        "image",
        "escription",
        "escription of",
    ]

    lower_text = text.lower()

    for start in invalid_starts:
        if lower_text.startswith(start):
            return False

    # Must contain some alphabetic characters
    if not re.search(r"[a-zA-Z]", text):
        return False

    return True


def get_scene_context(image_path):
    """
    Generate optional scene context using Moondream.

    IMPORTANT:
    This function does NOT make navigation decisions.
    """

    # Read image
    with open(image_path, "rb") as image_file:
        image_base64 = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": "Describe the main scene in one short sentence.",
                "images": [image_base64]
            }
        ],
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.2,
            "num_predict": 30
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        content = data.get(
            "message",
            {}
        ).get(
            "content",
            ""
        ).strip()

        print("\nRaw Moondream Context")
        print("-----------------------")
        print(content)

        # Validate output
        if not is_valid_scene_context(content):
            print("\nGenAI validation: FAILED")
            return "Scene context unavailable."

        print("\nGenAI validation: PASSED")

        return content

    except requests.RequestException as error:

        print("\nOllama error:")
        print(error)

        return "Scene context unavailable."

    except Exception as error:

        print("\nGenAI error:")
        print(error)

        return "Scene context unavailable."