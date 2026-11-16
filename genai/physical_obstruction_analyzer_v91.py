import base64
import time

import cv2
import requests


# =====================================================
# CONFIGURATION
# =====================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "moondream:latest"

CROP_PADDING = 1.0
REQUEST_TIMEOUT = 90

# =====================================================
# FOUR INDEPENDENT VISUAL QUESTIONS
# =====================================================

QUESTIONS = {
    "raised_object": (
        "Does the main subject in this image show a real "
        "three-dimensional object extending above the ground, "
        "such as a cone, bicycle, suitcase, or bollard? "
        "Answer only YES or NO."
    ),

    "flat_marking": (
        "Is the main subject a painted marking or symbol "
        "lying flat on the ground, such as a zebra crossing, "
        "road arrow, or painted lane marking? "
        "Answer only YES or NO."
    ),

    "shadow": (
        "Is the main subject a shadow cast onto the ground "
        "by blocked light, rather than a physical object? "
        "Answer only YES or NO."
    ),

    "ground_hazard": (
        "Is the main subject a damaged, uneven, wet, or open "
        "ground surface, such as a puddle, pothole, broken "
        "pavement, or drainage channel? "
        "Answer only YES or NO."
    ),
}


# =====================================================
# IMAGE PREPARATION
# =====================================================

def prepare_image(image_path, box):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Cannot read image: {image_path}"
        )

    height, width = image.shape[:2]

    if len(box) != 4:
        raise ValueError(
            "Bounding box must contain four coordinates"
        )

    x1, y1, x2, y2 = map(int, box)

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise ValueError(
            f"Invalid bounding box: {box}"
        )

    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = max(
        20,
        int(box_width * CROP_PADDING)
    )

    pad_y = max(
        20,
        int(box_height * CROP_PADDING)
    )

    left = max(0, x1 - pad_x)
    top = max(0, y1 - pad_y)

    right = min(width, x2 + pad_x)
    bottom = min(height, y2 + pad_y)

    crop = image[top:bottom, left:right]

    if crop.size == 0:
        raise ValueError("Empty image crop")

    success, encoded = cv2.imencode(
        ".jpg",
        crop
    )

    if not success:
        raise ValueError(
            "Failed to encode image"
        )

    return base64.b64encode(
        encoded.tobytes()
    ).decode("utf-8")


# =====================================================
# STRICT YES / NO PARSER
# =====================================================

def parse_yes_no(response):

    if not isinstance(response, str):
        return None

    normalized = (
        response.strip()
        .upper()
        .strip(" \n\t\r.!:")
    )

    if normalized == "YES":
        return True

    if normalized == "NO":
        return False

    return None


# =====================================================
# ASK MOONDREAM ONE QUESTION
# =====================================================

def ask_question(image_base64, question):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": question,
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
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    data = response.json()

    return (
        data.get("message", {})
        .get("content", "")
        .strip()
    )


# =====================================================
# DETERMINISTIC CLASSIFICATION
# =====================================================

def classify_answers(answers):

    positive = [
        label
        for label, answer in answers.items()
        if answer is True
    ]

    # All four questions must have valid answers.
    if any(answer is None for answer in answers.values()):
        return "uncertain"

    # Exactly one category must match.
    if len(positive) == 1:
        return positive[0]

    # Zero or multiple matches are ambiguous.
    return "uncertain"


# =====================================================
# MAIN V9.1 ANALYZER
# =====================================================

def analyze_physical_obstruction_v91(
    image_path,
    box
):

    start_time = time.perf_counter()

    result = {
        "status": "failed",
        "physical_type": "uncertain",
        "answers": {},
        "raw_responses": {},
        "latency": 0.0,
        "description": "",
    }

    try:
        image_base64 = prepare_image(
            image_path,
            box
        )

        answers = {}
        raw_responses = {}

        for label, question in QUESTIONS.items():

            raw = ask_question(
                image_base64,
                question
            )

            parsed = parse_yes_no(raw)

            answers[label] = parsed
            raw_responses[label] = raw

        prediction = classify_answers(answers)

        result.update({
            "status": "success",
            "physical_type": prediction,
            "answers": answers,
            "raw_responses": raw_responses,
        })

    except requests.RequestException as error:

        result["description"] = (
            f"Moondream request failed: {error}"
        )

    except Exception as error:

        result["description"] = (
            f"V9.1 analysis failed: {error}"
        )

    finally:

        result["latency"] = round(
            time.perf_counter() - start_time,
            3
        )

    return result
