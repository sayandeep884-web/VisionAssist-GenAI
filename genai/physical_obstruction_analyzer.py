
import base64
import time
import re

import cv2
import requests


# =====================================================
# CONFIGURATION
# =====================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "moondream:latest"


# =====================================================
# RESPONSE PARSER
# =====================================================

def parse_physical_response(raw):
    """
    Parse Moondream's physical-type response.

    Accepted examples:
        RAISED_OBJECT
        FLAT_MARKING
        UNCERTAIN
        TYPE: RAISED_OBJECT
        Type: Raised object
        1. RAISED OBJECT
        2. FLAT MARKING
        3. UNCERTAIN

    Description is optional.
    """

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Empty Moondream response")

    normalized = (
        raw.strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )

    type_match = re.search(
        r"^\s*(?:type\s*:\s*)?"
        r"(?:[1-3]\s*[\.\)]\s*)?"
        r"(raised object|flat marking|uncertain)\s*$",
        normalized,
        flags=re.MULTILINE
    )

    if not type_match:
        raise ValueError(
            f"Unrecognized Moondream response: {raw}"
        )

    physical_type = (
        type_match.group(1).replace(" ", "_")
    )

    description_match = re.search(
        r"^\s*description\s*:\s*(.+)$",
        raw,
        flags=re.IGNORECASE | re.MULTILINE
    )

    description = (
        description_match.group(1).strip()
        if description_match
        else ""
    )

    return physical_type, description


# =====================================================
# PHYSICAL OBSTRUCTION ANALYZER
# =====================================================

def analyze_physical_obstruction(image_path, box):
    """
    Experimental physical-type classification of one
    manually annotated or detected image region.

    Parameters:
        image_path: Path to the original image
        box: [x1, y1, x2, y2] in pixel coordinates

    Possible physical_type values:
        raised_object
        flat_marking
        uncertain

    V8 configuration:
        Crop padding = 100% of bounding-box dimensions
        on each side, clipped to image boundaries.

    This function does not make navigation decisions.
    """

    start_time = time.perf_counter()

    result = {
        "status": "failed",
        "physical_type": "uncertain",
        "description": "",
        "raw_response": "",
        "latency": 0.0
    }

    try:

        # -----------------------------------------
        # READ IMAGE
        # -----------------------------------------

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        height, width = image.shape[:2]

        # -----------------------------------------
        # VALIDATE BOUNDING BOX
        # -----------------------------------------

        if len(box) != 4:
            raise ValueError(
                "Bounding box must contain four values"
            )

        x1, y1, x2, y2 = map(float, box)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                "Invalid bounding box coordinates"
            )

        # -----------------------------------------
        # ADD 100% CONTEXT AROUND TARGET
        # -----------------------------------------

        box_width = x2 - x1
        box_height = y2 - y1

        # Frozen V8 configuration:
        # 100% padding on each side of the box.

        pad_x = max(
            20,
            int(box_width * 1.00)
        )

        pad_y = max(
            20,
            int(box_height * 1.00)
        )

        left = max(
            0,
            int(x1) - pad_x
        )

        top = max(
            0,
            int(y1) - pad_y
        )

        right = min(
            width,
            int(x2) + pad_x
        )

        bottom = min(
            height,
            int(y2) + pad_y
        )

        if right <= left or bottom <= top:
            raise ValueError(
                "Bounding box is outside image bounds"
            )

        crop = image[
            top:bottom,
            left:right
        ]

        if crop.size == 0:
            raise ValueError(
                "Empty image crop"
            )

        # -----------------------------------------
        # ENCODE IMAGE
        # -----------------------------------------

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

        # -----------------------------------------
        # SIMPLIFIED MOONDREAM PROMPT
        # -----------------------------------------

        prompt = """
Look at the image carefully.

Is the main subject:

1. A real physical object standing above the ground?
2. A flat painted marking on the ground?
3. Too unclear to determine?

Reply with exactly one of these labels:

RAISED_OBJECT
FLAT_MARKING
UNCERTAIN

Do not explain your answer.
"""

        # -----------------------------------------
        # PREPARE OLLAMA REQUEST
        # -----------------------------------------

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_base64]
                }
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 120
            }
        }

        # -----------------------------------------
        # SEND REQUEST TO MOONDREAM
        # -----------------------------------------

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

        if not raw:
            raise ValueError(
                "Moondream returned an empty response"
            )

        # -----------------------------------------
        # PARSE RESPONSE
        # -----------------------------------------

        physical_type, description = (
            parse_physical_response(raw)
        )

        # -----------------------------------------
        # STORE RESULTS
        # -----------------------------------------

        result.update({
            "status": "success",
            "physical_type": physical_type,
            "description": description
        })

    # ---------------------------------------------
    # ERROR HANDLING
    # ---------------------------------------------

    except requests.RequestException as error:

        result["description"] = (
            f"Moondream connection error: {error}"
        )

    except Exception as error:

        result["description"] = (
            f"Physical obstruction analysis failed: {error}"
        )

    finally:

        result["latency"] = round(
            time.perf_counter() - start_time,
            3
        )

    return result
