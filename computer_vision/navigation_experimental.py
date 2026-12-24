import numpy as np
from computer_vision.navigation import validate_detection, find_closest_object


def _box_occupied_zones(box, width):
    """Return every horizontal third (left/center/right) overlapped by the box."""
    x1, _, x2, _ = box
    t1 = width / 3.0
    t2 = 2.0 * width / 3.0
    zones = set()
    if x1 < t1:
        zones.add("left")
    if x1 < t2 and x2 > t1:
        zones.add("center")
    if x2 > t2:
        zones.add("right")
    return zones


def _near_field_ratio(depth_map, threshold=700.0):
    """Fraction of pixels in the depth map above the near-field threshold."""
    arr = np.asarray(depth_map, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr > threshold))


def make_experimental_navigation_decision(
    detections, depth_map, near_field_stop_threshold=0.30
):
    """
    Experimental directional navigation using full bounding-box overlap across
    left / center / right thirds plus a near-field depth sanity check when YOLO
    returns no detections. Leaves navigation.py untouched as the default
    fail-safe stop-only baseline.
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
        nfr = _near_field_ratio(depth_map)
        if nfr >= near_field_stop_threshold:
            return {
                "direction": "stop",
                "urgency": "high",
                "reason": (
                    f"experimental: no YOLO detections, but high near-field "
                    f"depth ratio ({nfr:.2f}); path not clear"
                ),
                "closest_object": None,
                "closest_detection": None,
                "depth": None,
                "suggested_direction": "stop",
                "occupied_zones": [],
                "path_verified": False,
                "movement_authorized": False,
                "mode": "experimental_directional",
            }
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

    width = np.asarray(depth_map).shape[1]
    closest = find_closest_object(validated, depth_map)

    occupied = set()
    for item in validated:
        occupied.update(_box_occupied_zones(item["box"], width))
    zones = sorted(occupied)

    left_blocked = "left" in occupied
    center_blocked = "center" in occupied
    right_blocked = "right" in occupied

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
            reason = f"experimental: {closest['object']} blocking center/right, left clear"
        elif left_blocked and not right_blocked:
            direction = "right"
            urgency = "medium"
            reason = f"experimental: {closest['object']} blocking center/left, right clear"
        elif not left_blocked and not right_blocked:
            direction = "stop"
            urgency = "high"
            reason = f"experimental: {closest['object']} ahead (both sides appear clear; verify manually)"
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
