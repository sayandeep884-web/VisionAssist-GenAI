
import base64
import re
import time

import cv2
import requests


# =====================================================
# CONFIGURATION
# =====================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "moondream:latest"

CROP_PADDING = 1.00

VALID_LABELS = {
    "raised_object",
    "flat_marking",
    "shadow",
    "ground_hazard",
}

# =====================================================
# V9 CLASSIFICATION PROMPT
# =====================================================

V9_PROMPT = """
Examine the main subject in this image.

Classify its physical appearance into exactly one category:

RAISED_OBJECT:
A real three-dimensional object standing above the ground,
such as a chair, bicycle, traffic cone, suitcase, or bollard.

FLAT_MARKING:
Paint or a symbol applied directly to the ground,
such as a zebra crossing, road arrow, or lane marking.

SHADOW:
A dark shape produced by blocked light on the ground.
It is not itself a physical object.

GROUND_HAZARD:
A damaged, uneven, wet, or open walking surface,
such as a puddle, pothole, broken pavement, or drain.

Reply with exactly one label:
RAISED_OBJECT
FLAT_MARKING
SHADOW
GROUND_HAZARD

Do not explain your answer.
"""


# =====================================================
# RESPONSE PARSER
# =====================================================

def parse_v9_response(raw):

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Empty Moondream response")

    normalized = (
        raw.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    normalized = re.sub(
        r"^(?:type|category|label)\s*:\s*",
        "",
        normalized
    )

    normalized = re.sub(
        r"^[1-4][\.\)]\s*",
        "",
        normalized
    )

    normalized = normalized.strip(" \n\t\r.:")

    if normalized not in VALID_LABELS:
        raise ValueError(
            f"Unrecognized V9 response: {raw}"
        )

    return normalized


# =====================================================
# V9 PHYSICAL CLASSIFIER
# =====================================================

def analyze_physical_obstruction_v9(image_path, box):
    """
    Experimental V9 classification of an annotated region.

    Args:
        image_path: Original image path
        box: [x1, y1, x2, y2] in original pixel coordinates

    Returns:
        status, physical_type, raw_response, latency,
        description

    This function does NOT make navigation decisions.
    """

    start_time = time.perf_counter()

    result = {
        "status": "failed",
        "physical_type": "uncertain",
        "raw_response": "",
        "description": "",
        "latency": 0.0,
    }

    try:
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        height, width = image.shape[:2]

        if len(box) != 4:
            raise ValueError(
                "Bounding box must contain four values"
            )

        x1, y1, x2, y2 = map(float, box)

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            raise ValueError(
                "Invalid bounding box coordinates"
            )

        box_width = x2 - x1
        box_height = y2 - y1

        # Same 100% padding configuration as V8
        pad_x = max(
            20,
            int(box_width * CROP_PADDING)
        )

        pad_y = max(
            20,
            int(box_height * CROP_PADDING)
        )

        left = max(0, int(x1) - pad_x)
        top = max(0, int(y1) - pad_y)

        right = min(width, int(x2) + pad_x)
        bottom = min(height, int(y2) + pad_y)

        crop = image[top:bottom, left:right]

        if crop.size == 0:
            raise ValueError("Empty image crop")

        success, encoded = cv2.imencode(
            ".jpg",
            crop
        )

        if not success:
            raise ValueError(
                "Could not encode image crop"
            )

        image_base64 = base64.b64encode(
            encoded.tobytes()
        ).decode("utf-8")

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": V9_PROMPT,
                    "images": [image_base64],
                }
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 120,
            },
        }

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=90
        )

        response.raise_for_status()

        data = response.json()

        raw = (
            data.get("message", {})
            .get("content", "")
            .strip()
        )

        result["raw_response"] = raw

        prediction = parse_v9_response(raw)

        result.update({
            "status": "success",
            "physical_type": prediction,
        })

    except requests.RequestException as error:
        result["description"] = (
            f"Moondream connection error: {error}"
        )

    except Exception as error:
        result["description"] = (
            f"V9 classification failed: {error}"
        )

    finally:
        result["latency"] = round(
            time.perf_counter() - start_time,
            3
        )

    return result
