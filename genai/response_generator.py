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
    Conservative allowlist-based voice instruction validator.

    Only explicitly approved sentence structures are accepted.
    All other generated responses trigger deterministic fallback.
    """

    if not isinstance(response, str) or not response.strip():
        return False

    if len(response) > 160:
        return False

    if "\n" in response or "\r" in response:
        return False

    text = response.strip()

    # Allow a single pair of surrounding quotation marks.
    if (
        len(text) >= 2
        and text[0] == text[-1]
        and text[0] in ['"', "'"]
    ):
        text = text[1:-1].strip()

    if not text.isascii():
        return False

    text = re.sub(
        r"[ \t]+",
        " ",
        text.lower()
    )

    if len(text.split()) > 10:
        return False

    direction = navigation.get("direction")
    urgency = navigation.get("urgency")

    closest = navigation.get(
        "closest_detection"
    ) or {}

    position = closest.get("position")

    obstacle = str(
        closest.get("object", "obstacle")
    ).strip().lower()

    # Only safe literal object names are included in patterns.
    if not re.fullmatch(
        r"[a-z]+(?:[ -][a-z]+){0,3}",
        obstacle
    ):
        obstacle = "obstacle"

    forbidden_object_words = {
        "left", "right", "stop", "forward",
        "backward", "move", "turn", "go",
        "not", "never", "then", "clear",
        "safe", "walk", "run", "continue"
    }

    if forbidden_object_words.intersection(
        re.findall(r"[a-z]+", obstacle)
    ):
        obstacle = "obstacle"

    object_pattern = (
        r"(?:obstacle|"
        + re.escape(obstacle)
        + r")"
    )

    # Reject unsupported or inconsistent navigation inputs.
    if direction == "right" and position != "left":
        return False

    if direction == "left" and position != "right":
        return False

    if direction == "stop" and position != "center":
        return False

    if direction not in {"left", "right", "stop"}:
        return False

    patterns = []

    if direction in {"left", "right"}:

        side = position

        obstacle_clause = (
            rf"(?:{object_pattern})"
            rf"(?: detected)?"
            rf" on (?:your |the )?{side}"
        )

        if urgency == "high":

            movement = (
                rf"(?:please )?"
                rf"(?:move|turn) {direction}"
                rf"(?: now| immediately)"
            )

        else:

            movement = (
                rf"(?:please )?"
                rf"(?:move|turn) {direction}"
                rf"(?: now| immediately)?"
            )

        patterns.extend([
            rf"{obstacle_clause}[.,;] {movement}[.!]?",
            rf"{movement}[.,;] {obstacle_clause}[.!]?",
            rf"{movement}[.,;] avoid (?:the )?"
            rf"{object_pattern} on (?:your |the )?"
            rf"{side}[.!]?"
        ])

    elif direction == "stop":

        obstacle_clause = (
            rf"{object_pattern}"
            rf"(?: detected)?"
            rf" (?:ahead|in front of you|"
            rf"in the center|in the centre)"
        )

        if urgency == "high":

            stop_clause = (
                r"(?:please )?stop"
                r"(?: now| immediately)"
            )

        else:

            stop_clause = (
                r"(?:please )?stop"
                r"(?: now| immediately)?"
            )

        patterns.extend([
            rf"{stop_clause}[.,;] {obstacle_clause}[.!]?",
            rf"{obstacle_clause}[.,;] {stop_clause}[.!]?"
        ])

    return any(
        re.fullmatch(pattern, text)
        for pattern in patterns
    )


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
            timeout=(2, 5)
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
