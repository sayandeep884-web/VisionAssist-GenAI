from computer_vision.safe_depth import get_safe_object_depth


def make_safe_navigation_decision(detections, depth_map):
    """
    Conservative experimental navigation decision.

    Does not authorize movement based solely on
    YOLO detections or relative MiDaS depth.
    """

    def stop(reason, closest_detection=None, depth=None):
        return {
            "direction": "stop",
            "urgency": "high",
            "reason": reason,
            "closest_object": (
                closest_detection.get("object")
                if closest_detection else None
            ),
            "closest_detection": closest_detection,
            "depth": depth,
        }

    if not detections:
        return stop(
            "path not verified - no objects detected"
        )

    if depth_map is None:
        return stop(
            "depth unavailable - path not verified"
        )

    valid_detections = []

    for detection in detections:

        if not isinstance(detection, dict):
            return stop("invalid detection data")

        depth = get_safe_object_depth(
            depth_map,
            detection.get("box"),
        )

        if depth is None:
            return stop(
                "invalid obstacle depth - path not verified"
            )

        item = detection.copy()
        item["depth"] = depth

        valid_detections.append(item)

    # Do not assume that the largest relative depth
    # value always means the physically closest object.
    # Choose a representative detection only for logging.
    representative = valid_detections[0]

    if len(valid_detections) > 1:
        return stop(
            "multiple obstacles detected - path not verified",
            representative,
            representative["depth"],
        )

    position = representative.get("position")

    if position == "center":
        reason = "obstacle ahead - stop"

    elif position in ("left", "right"):
        reason = (
            f"obstacle on the {position} - "
            "alternate path not verified"
        )

    else:
        reason = "obstacle position unknown - path not verified"

    return stop(
        reason,
        representative,
        representative["depth"],
    )