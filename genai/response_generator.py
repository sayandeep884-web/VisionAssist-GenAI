import requests
import re

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b"


def create_fallback_response(navigation):
    """
    Deterministic fallback for invalid, failed, or skipped Qwen responses.
    """

    direction = navigation.get("direction")
    urgency = navigation.get("urgency")
    reason = str(navigation.get("reason", "")).lower()
    closest_detection = navigation.get("closest_detection")

    # No objects detected: path cannot be verified.
    if (
        direction == "stop"
        and not closest_detection
        and "path not verified" in reason
    ):
        return "Path not verified. Please stop and check ahead."

    if direction == "right":
        if urgency == "high":
            return "Obstacle on your left. Move right now."
        return "Obstacle on your left. Please move right."

    if direction == "left":
        if urgency == "high":
            return "Obstacle on your right. Move left now."
        return "Obstacle on your right. Please move left."

    if direction == "stop":
        if urgency == "high":
            return "Stop immediately. Obstacle ahead."
        return "Obstacle ahead. Please stop."

    return "Path not verified. Please stop and check ahead."



def validate_response(response, navigation):
    """
    Validates both obstacle position and movement direction.
    Rejects ambiguous, incorrect, or conflicting instructions.
    """

    if not response or not isinstance(response, str):
        return False

    response_lower = response.lower().strip()
    direction = navigation.get("direction")

    closest_detection = navigation.get("closest_detection")

    obstacle_position = (
        closest_detection.get("position")
        if closest_detection
        else None
    )

    # Basic quality checks
    if len(response.split()) > 12:
        return False

    forbidden_phrases = [
        "never change",
        "verified direction",
        "system prompt",
        "instruction:",
        "direction:",
        "urgency:",
        "reason:"
    ]

    for phrase in forbidden_phrases:
        if phrase in response_lower:
            return False

    # Obstacle position validation
    position_patterns = {
        "left": [
            r"\bon\s+(?:(?:your|the)\s+)?left\b",
            r"\bto\s+(?:your\s+)?left\b",
            r"\bleft\s+side\b",
            r"\bobstacle\s+(?:detected\s+)?(?:on\s+)?(?:your\s+|the\s+)?left\b"
        ],
        "right": [
            r"\bon\s+(?:(?:your|the)\s+)?right\b",
            r"\bto\s+(?:your\s+)?right\b",
            r"\bright\s+side\b",
            r"\bobstacle\s+(?:detected\s+)?(?:on\s+)?(?:your\s+|the\s+)?right\b"
        ],
        "center": [
            r"\bahead\b",
            r"\bin\s+front(?:\s+of\s+you)?\b",
            r"\bin\s+the\s+center\b",
            r"\bin\s+the\s+centre\b"
        ]
    }

    # Movement direction validation
    movement_patterns = {
        "right": r"\b(move|turn|go)\s+(to the\s+)?right\b",
        "left": r"\b(move|turn|go)\s+(to the\s+)?left\b",
        "stop": r"\bstop\b",
        "forward": r"\b(continue forward|move forward|go forward|go straight|walk straight)\b"
    }

    if direction in ["left", "right", "stop"]:

        if not obstacle_position:
            return False

        if obstacle_position not in position_patterns:
            return False

        # Verify expected obstacle position
        expected_position = position_patterns[obstacle_position]

        if not any(
            re.search(pattern, response_lower)
            for pattern in expected_position
        ):
            return False

        # Reject contradictory obstacle positions
        for position, patterns in position_patterns.items():

            if position == obstacle_position:
                continue

            if any(
                re.search(pattern, response_lower)
                for pattern in patterns
            ):
                return False

    # Direction-specific validation
    if direction == "right":

        if not re.search(movement_patterns["right"], response_lower):
            return False

        if re.search(movement_patterns["left"], response_lower):
            return False

        if re.search(movement_patterns["stop"], response_lower):
            return False

    elif direction == "left":

        if not re.search(movement_patterns["left"], response_lower):
            return False

        if re.search(movement_patterns["right"], response_lower):
            return False

        if re.search(movement_patterns["stop"], response_lower):
            return False

    elif direction == "stop":

        if not re.search(movement_patterns["stop"], response_lower):
            return False

        if (
            re.search(movement_patterns["left"], response_lower)
            or re.search(movement_patterns["right"], response_lower)
        ):
            return False

    elif direction == "forward":

        if not re.search(movement_patterns["forward"], response_lower):
            return False

        if any(word in response_lower for word in ["left", "right", "stop"]):
            return False

    else:
        return False

    return True


def generate_navigation_response(navigation, metadata=None):
    """
    Generates a navigation instruction and optionally records
    Qwen validation and fallback metadata.
    """

    if metadata is None:
        metadata = {}

    metadata.update({
        "qwen_status": "failed",
        "fallback_used": False
    })

    direction = navigation.get("direction", "forward")
    closest_detection = navigation.get("closest_detection") or {}

    # Unverified path: Skip Qwen completely.
    if (
        direction == "stop"
        and not closest_detection
        and "path not verified" in str(
            navigation.get("reason", "")
        ).lower()
    ):
        print("\nPath not verified.")
        print("Skipping Qwen. Using deterministic fallback.")

        metadata["qwen_status"] = "skipped"
        metadata["fallback_used"] = True

        return create_fallback_response(navigation)

    # Forward decision without a closest detection.
    if direction == "forward" and not closest_detection:

        print("\nNo closest obstacle detected.")
        print("Skipping Qwen. Using deterministic response.")

        metadata["qwen_status"] = "skipped"
        metadata["fallback_used"] = True

        return create_fallback_response(navigation)


    urgency = navigation.get("urgency", "low")
    reason = navigation.get("reason", "")

    obstacle = closest_detection.get("object", "obstacle")
    position = closest_detection.get("position", "unknown")

    prompt = f"""
You are a voice assistant for an obstacle-navigation system.

VERIFIED INFORMATION:
Direction: {direction}
Urgency: {urgency}
Obstacle: {obstacle}
Obstacle position: {position}
Reason: {reason}

Convert this information into ONE short voice instruction.

STRICT RULES:
1. Never change the verified direction.
2. Never change the obstacle position.
3. Always mention the obstacle position.
4. Never invent an obstacle or its position.
5. Use a maximum of 10 words.
6. Output only the final voice instruction.

Generate the instruction now.
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.1,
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

        result = data.get(
            "message", {}
        ).get(
            "content", ""
        ).strip()

        if not result:
            print("\nQwen returned an empty response.")
            print("Using deterministic fallback.")

            metadata["qwen_status"] = "failed"
            metadata["fallback_used"] = True

            return create_fallback_response(navigation)

        print("\nQwen Response")
        print("-----------------------")
        print(result)

        if validate_response(result, navigation):

            print("Validation: PASSED")

            metadata["qwen_status"] = "passed"
            metadata["fallback_used"] = False

            return result

        print("Validation: FAILED")
        print("Using deterministic fallback.")

        metadata["qwen_status"] = "failed"
        metadata["fallback_used"] = True

        return create_fallback_response(navigation)

    except requests.RequestException as error:

        print("\nQwen request failed:")
        print(error)

        print("Using deterministic fallback.")

        metadata["qwen_status"] = "failed"
        metadata["fallback_used"] = True

        return create_fallback_response(navigation)

    except Exception as error:

        print("\nGenAI error:")
        print(error)

        print("Using deterministic fallback.")

        metadata["qwen_status"] = "failed"
        metadata["fallback_used"] = True

        return create_fallback_response(navigation)
