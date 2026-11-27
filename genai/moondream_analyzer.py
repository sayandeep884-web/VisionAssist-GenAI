import base64
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "moondream:latest"


def analyze_scene(image_path):
    """
    Analyze a captured image using local Moondream.

    Moondream provides scene-level information only.
    It does not make navigation decisions.
    """

    start_time = time.perf_counter()

    result = {
        "status": "failed",
        "description": "",
        "possible_hazards": [],
        "uncertainties": [],
        "latency": 0.0
    }

    try:
        # -----------------------------------------
        # READ AND ENCODE IMAGE
        # -----------------------------------------

        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(
                image_file.read()
            ).decode("utf-8")

        # -----------------------------------------
        # MOONDREAM PROMPT
        # -----------------------------------------

        prompt = """
Look carefully at the attached image.

Describe the actual visible environment for a visually
impaired person.

Mention:
1. The type of environment.
2. Clearly visible people and objects.
3. Objects that appear to obstruct the walking path.
4. Possible surface hazards, if visually identifiable.

Important rules:
- Describe only what is visually supported.
- Do not invent objects or people.
- Do not estimate exact distances.
- Do not give left, right, forward or stop instructions.
- Do not assume that an object is dangerous without evidence.
- Clearly mention uncertainty when something is unclear.

Give a short, factual natural-language description.
Do not return JSON.
"""

        # -----------------------------------------
        # OLLAMA REQUEST
        # -----------------------------------------

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_data]
                }
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 120
            }
        }

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=(2, 30)
        )

        response.raise_for_status()

        data = response.json()

        raw_output = data.get(
            "message", {}
        ).get(
            "content", ""
        )

        description = raw_output.strip()

        # -----------------------------------------
        # RESPONSE VALIDATION
        # -----------------------------------------

        if not description:
            raise ValueError(
                "Moondream returned an empty response."
            )

        placeholder_phrases = [
            "brief description of the visible scene",
            "possible walking hazard",
            "anything that is unclear or cannot be verified",
            "scene_description"
        ]

        if any(
            phrase in description.lower()
            for phrase in placeholder_phrases
        ):
            raise ValueError(
                "Moondream repeated the prompt template."
            )

        # -----------------------------------------
        # STORE RESULT
        # -----------------------------------------

        result.update({
            "status": "success",
            "description": description,
            "possible_hazards": [],
            "uncertainties": []
        })

    except requests.RequestException as error:

        print("\nMoondream connection error:")
        print(error)

    except Exception as error:

        print("\nMoondream analysis failed:")
        print(error)

    finally:

        result["latency"] = round(
            time.perf_counter() - start_time,
            3
        )

    return result