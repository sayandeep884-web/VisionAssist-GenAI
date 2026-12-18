import numpy as np
from computer_vision.navigation import validate_detection, find_closest_object


def make_experimental_navigation_decision(detections, depth_map):
    """
    Experimental directional navigation based on horizontal zone clearance
    (left / center / right thirds). Does NOT replace the default fail-safe
    stop-only mode in navigation.py.
    """
    if not isinstance(detections, (list, tuple)):
        return {
            "direction": "stop",
            "urgency": "high",
            "reason": "experimental: invalid detection collection",
            "closest_object": None,
            "closest_detection": None,
            "depth": None,
            "suggested_direction": "stop",
            "occupied_zones": [],
            "path_verified": False,
            "movement_authorized": False,
            "mode": "experimental_directional",
        }

    if not detections:
        return {
            "direction": "forward",
            "urgency": "low",
            "reason": "experimental: no obstacles detected",
            "closest_object": None,
            "closest_detection": None,
            "depth": None,
            "suggested_direction": "forward",
            "occupied_zones": [],
            "path_verified": False,
            "movement_authorized": False,
            "mode": "experimental_directional",
        }

    validated = []
    for det in detections:
        item = validate_detection(det, depth_map)
        if item is not None:
            validated.append(item)

    if not validated:
        return {
            "direction": "stop",
            "urgency": "high",
            "reason": "experimental: no valid obstacle depth info",
            "closest_object": None,
            "closest_detection": None,
            "depth": None,
            "suggested_direction": "stop",
            "occupied_zones": [],
            "path_verified": False,
            "movement_authorized": False,
            "mode": "experimental_directional",
        }

    closest = find_closest_object(validated, depth_map)
    zones = sorted({item["position"] for item in validated})
    left_blocked = "left" in zones
    center_blocked = "center" in zones
    right_blocked = "right" in zones

    if not center_blocked:
        if left_blocked and right_blocked:
            direction = "forward"
            urgency = "medium"
            reason = "experimental: center clear, obstacles on left and right"
        elif left_blocked:
            direction = "forward"
            urgency = "low"
            reason = f"experimental: center clear, {closest['object']} on left"
        else:
            direction = "forward"
            urgency = "low"
            reason = f"experimental: center clear, {closest['object']} on right"
    else:
        if not left_blocked and right_blocked:
            direction = "left"
            urgency = "medium"
            reason = f"experimental: {closest['object']} ahead, left zone clear"
        elif left_blocked and not right_blocked:
            direction = "right"
            urgency = "medium"
            reason = f"experimental: {closest['object']} ahead, right zone clear"
        elif not left_blocked and not right_blocked:
            direction = "right"
            urgency = "medium"
            reason = f"experimental: {closest['object']} ahead, side zones clear (defaulting right)"
        else:
            direction = "stop"
            urgency = "high"
            reason = "experimental: all zones occupied"

    return {
        "direction": direction,
        "urgency": urgency,
        "reason": reason,
        "closest_object": closest["object"] if closest else None,
        "closest_detection": closest,
        "depth": round(closest["depth"], 2) if closest else None,
        "suggested_direction": direction,
        "occupied_zones": zones,
        "path_verified": False,
        "movement_authorized": False,
        "mode": "experimental_directional",
    }
