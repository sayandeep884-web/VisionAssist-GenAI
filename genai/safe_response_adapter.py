def generate_safe_response(navigation):
    """
    Deterministic speech for conservative navigation.

    Does not call Qwen or authorize walking movement.
    """

    if not isinstance(navigation, dict):
        return "Path unverified. Stop and check surroundings."

    direction = navigation.get("direction")

    # Fail closed if an unexpected movement decision
    # reaches this experimental adapter.
    if direction != "stop":
        return "Path unverified. Stop and check surroundings."

    reason = str(navigation.get("reason", "")).lower()
    detection = navigation.get("closest_detection") or {}

    if "multiple obstacles" in reason:
        return "Multiple obstacles detected. Stop and check surroundings."

    if "depth" in reason and (
        "invalid" in reason or "unavailable" in reason
    ):
        return "Depth unavailable. Stop and check surroundings."

    if not detection:
        return "Path unverified. Stop and check surroundings."

    position = detection.get("position")

    if position == "center":
        return "Obstacle ahead. Stop and check surroundings."

    if position == "left":
        return "Obstacle on your left. Stop and check surroundings."

    if position == "right":
        return "Obstacle on your right. Stop and check surroundings."

    return "Obstacle position unknown. Stop and check surroundings."
