import numpy as np


def get_object_depth(depth_map, box):

    try:

        depth = np.asarray(depth_map)

        if depth.ndim != 2 or depth.size == 0:
            return None

        if len(box) != 4:
            return None

        coordinates = np.asarray(box, dtype=float)

        if not np.all(np.isfinite(coordinates)):
            return None

        x1, y1, x2, y2 = coordinates

        height, width = depth.shape

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            return None

        x1, y1, x2, y2 = map(int, coordinates)

        if x2 <= x1 or y2 <= y1:
            return None

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        region = depth[
            max(y1, center_y - 10):
            min(y2, center_y + 10),
            max(x1, center_x - 10):
            min(x2, center_x + 10)
        ]

        if region.size == 0:
            return None

        if not np.all(np.isfinite(region)):
            return None

        value = float(np.median(region))

        if not np.isfinite(value) or value <= 0:
            return None

        return value

    except (TypeError, ValueError, IndexError, OverflowError):

        return None


def validate_detection(detection, depth_map):

    if not isinstance(detection, dict):
        return None

    if detection.get("position") not in {
        "left", "center", "right"
    }:
        return None

    name = detection.get("object")

    if not isinstance(name, str) or not name.strip():
        return None

    try:

        confidence = float(
            detection.get("confidence")
        )

        if not np.isfinite(confidence):
            return None

        if not 0 <= confidence <= 1:
            return None

    except (TypeError, ValueError, OverflowError):

        return None

    depth = get_object_depth(
        depth_map,
        detection.get("box")
    )

    if depth is None:
        return None

    validated = detection.copy()

    validated["depth"] = depth

    return validated


def find_closest_object(detections, depth_map):

    if not isinstance(detections, (list, tuple)):
        return None

    validated = []

    for detection in detections:

        item = validate_detection(
            detection,
            depth_map
        )

        if item is None:
            return None

        validated.append(item)

    if not validated:
        return None

    # Deterministic tie-breaking.
    return sorted(
        validated,
        key=lambda item: (
            -item["depth"],
            item["position"],
            item["object"],
            tuple(item["box"]),
            -float(item["confidence"])
        )
    )[0]


def get_direction(closest_object):

    # Experimental directional reasoning only.

    if not isinstance(closest_object, dict):
        return "stop"

    position = closest_object.get("position")

    if position == "left":
        return "right"

    if position == "right":
        return "left"

    return "stop"


def get_urgency(closest_object):

    # Conservative urgency for unverified paths.
    # Relative MiDaS values are not metric distances.

    return "high"


def unverified_result(
    reason,
    closest=None,
    suggested_direction="stop",
    occupied_zones=None
):

    return {
        "direction": "stop",
        "urgency": "high",
        "reason": "path not verified - " + reason,

        # Keep the existing fallback interface.
        "closest_object": None,
        "closest_detection": None,
        "depth": None,

        # Experimental information only.
        "experimental_closest_detection": closest,
        "suggested_direction": suggested_direction,
        "occupied_zones": occupied_zones or [],
        "path_verified": False,
        "movement_authorized": False
    }


def make_navigation_decision(detections, depth_map):

    if not isinstance(detections, (list, tuple)):

        return unverified_result(
            "invalid detection collection"
        )

    if not detections:

        return unverified_result(
            "no objects detected"
        )

    validated = []

    for detection in detections:

        item = validate_detection(
            detection,
            depth_map
        )

        if item is None:

            return unverified_result(
                "invalid or uncertain obstacle information"
            )

        validated.append(item)

    closest = find_closest_object(
        detections,
        depth_map
    )

    if closest is None:

        return unverified_result(
            "closest obstacle could not be established"
        )

    zones = sorted({
        item["position"]
        for item in validated
    })

    if len(zones) > 1:

        return unverified_result(
            "multiple occupied zones",
            closest=closest,
            occupied_zones=zones
        )

    if "center" in zones:

        return {
            "direction": "stop",
            "urgency": "high",
            "reason": (
                f"{closest['object']} detected ahead"
            ),
            "closest_object": closest["object"],
            "closest_detection": closest,
            "depth": round(closest["depth"], 2),
            "suggested_direction": "stop",
            "occupied_zones": zones,
            "path_verified": False,
            "movement_authorized": False
        }

    suggested = get_direction(closest)

    return unverified_result(
        "alternative walking path is unverified",
        closest=closest,
        suggested_direction=suggested,
        occupied_zones=zones
    )
