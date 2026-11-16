import re
"""
Navigation V5 - Experimental obstacle relevance classifier.

This module does NOT make movement decisions.
It only estimates object relevance using:
1. Object semantics
2. Relative depth
3. Spatial position
4. Scene description

Outputs:
- potential_obstacle
- not_path_obstacle
- uncertain

Rules are experimental and must be evaluated on new data.
"""

# Objects that can occupy pedestrian-accessible surfaces.
GROUND_OBJECTS = {
    "bicycle",
    "motorcycle",
    "car",
    "truck",
    "bus",
    "chair",
    "bench",
    "suitcase",
    "backpack",
    "fire hydrant",
}

# Objects commonly observed on elevated surfaces.
SMALL_OBJECTS = {
    "bottle",
    "bowl",
    "cake",
    "pizza",
    "sandwich",
    "cell phone",
    "teddy bear",
    "sports ball",
}

# Descriptions indicating elevated/non-ground placement.
NON_PATH_TERMS = (
    "on a table",
    "on the table",
    "on a bench",
    "on the bench",
    "on a desk",
    "on the desk",
    "on a plate",
    "on the plate",
    "sitting on it",
    "sitting on a bench",
    "leaning against a wall",
)
def has_elevated_placement(description):
    """
    Detect common elevated-placement phrases.

    Examples:
    - on a bench
    - on a wooden bench
    - sitting on a wooden bench
    - on the kitchen table

    Experimental text heuristic, not object grounding.
    """

    surfaces = (
        "bench",
        "table",
        "desk",
        "counter",
        "plate",
        "shelf",
    )

    for surface in surfaces:
        pattern = (
            r"\bon\s+(?:a|an|the)\s+"
            r"(?:[\w-]+\s+){0,3}"
            + re.escape(surface)
            + r"\b"
        )

        if re.search(pattern, description):
            return True

    return False


# Descriptions indicating a potentially pedestrian-accessible area.
PATH_TERMS = (
    "sidewalk",
    "footpath",
    "pedestrian zone",
    "walkway",
    "pavement",
    "walking path",
    "pathway",
)

# Context suggesting objects may be away from the walking route.
OFF_PATH_TERMS = (
    "side of a road",
    "side of the road",
    "parked on the roadside",
    "on the tracks",
    "railway tracks",
)


def classify_obstacle_v5(obj, description):
    """
    Classify a single detected object.

    Parameters
    ----------
    obj : dict
        V3 feature dictionary from analyze_obstacles().
    description : str
        Moondream scene description.

    Returns
    -------
    tuple
        (label, reason)
    """

    name = str(obj["object"]).lower()
    description = str(description or "").lower()

    depth = obj.get("normalized_depth")
    bottom = obj.get("bottom_ratio", 0.0)

    overlap = obj.get("region_overlap") or {}
    center = overlap.get("center", 0.0)

    # Rule 1: Strong non-path placement cues for small objects.
    if name in SMALL_OBJECTS:
        if has_elevated_placement(description):
            return (
                "not_path_obstacle",
                "Small object described on an elevated or off-path surface"
            )

    # Rule 2: Explicit off-path context.
    # This is not enough to prove an object is irrelevant.
    if name in GROUND_OBJECTS:
        if any(term in description for term in OFF_PATH_TERMS):
            return (
                "uncertain",
                "Object described away from likely walking route"
            )

    # Rule 3: Ground object with pedestrian-area context.
    if name in GROUND_OBJECTS:

        path_context = any(
            term in description
            for term in PATH_TERMS
        )

        spatial_evidence = (
            depth is not None
            and depth >= 0.60
            and bottom >= 0.70
            and center >= 0.40
        )

        if path_context and spatial_evidence:
            return (
                "potential_obstacle",
                "Ground object with pedestrian-area and spatial evidence"
            )

    # Rule 4: Avoid unsupported navigation claims.
    return (
        "uncertain",
        "Insufficient evidence of walking-path relevance"
    )