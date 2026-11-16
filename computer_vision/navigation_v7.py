"""
VisionAssist V7
Experimental corridor-aware obstacle relevance classifier.

This module does not generate walking directions.
It requires a manually annotated corridor.

Outputs:
- potential_obstacle
- not_path_obstacle
- uncertain

Rules are experimental and not safety validated.
"""


def classify_obstacle_v7(obj):
    """
    Classify one detection using corridor features.

    Required fields:
        object
        corridor_overlap
        bottom_center_inside

    Returns:
        (label, reason)
    """

    name = str(obj.get("object", "")).lower()

    overlap = float(
        obj.get("corridor_overlap", 0.0)
    )

    contact = obj.get("bottom_center_inside")

    # Avoid treating missing contact data as False.
    if contact is None:
        return (
            "uncertain",
            "Corridor contact information unavailable"
        )

    if not isinstance(contact, bool):
        return (
            "uncertain",
            "Invalid corridor contact value"
        )

    # Low overlap and no bottom-center contact.
    # Conservative off-corridor heuristic.
    if not contact and overlap <= 0.05:
        return (
            "not_path_obstacle",
            "Detection mostly outside annotated corridor"
        )

    # Objects with contact may be relevant, but
    # geometric overlap does not prove physical obstruction.
    if contact:
        return (
            "uncertain",
            "Detection intersects corridor; physical obstruction unverified"
        )

    return (
        "uncertain",
        "Insufficient evidence of corridor relevance"
    )
