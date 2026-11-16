import csv
from pathlib import Path

V3_FILE = Path("runs/navigation_v4_evaluation.csv")
CONTEXT_FILE = Path("runs/navigation_v4_context.csv")
OUTPUT_FILE = Path("runs/navigation_v4_relevance.csv")


# Experimental context rules.
# These are hypotheses, not verified safety rules.
NON_PATH_CONTEXTS = {
    "sandwich": ("table", "plate", "counter"),
    "knife": ("table", "plate", "counter"),
    "cake": ("cake stand", "table", "plate"),
    "cell phone": ("table", "desk", "counter"),
}

POTENTIAL_GROUND_OBJECTS = {
    "fire hydrant",
    "chair",
    "motorcycle",
}


def classify_relevance(row, description):

    if row["match_status"] != "matched":
        return "uncertain", "Detection match unavailable"

    if row["v3_prediction"] != "candidate":
        return "uncertain", "V3 spatial filter not satisfied"

    obj = row["object"].strip().lower()
    description = description.lower()

    # Suppress obvious tabletop examples only when
    # the scene description contains supporting context.
    if obj in NON_PATH_CONTEXTS:
        if any(
            term in description
            for term in NON_PATH_CONTEXTS[obj]
        ):
            return (
                "not_path_obstacle",
                "Context suggests object is on furniture"
            )

    # Require scene context for a possible ground obstacle.
    if obj == "fire hydrant":
        if any(
            term in description
            for term in ("sidewalk", "pavement", "footpath")
        ):
            return (
                "potential_obstacle",
                "Hydrant described near pedestrian surface"
            )

    # We cannot establish path obstruction from a
    # motorcycle or chair description alone.
    if obj in POTENTIAL_GROUND_OBJECTS:
        return (
            "uncertain",
            "Walking-path intersection not established"
        )

    return (
        "uncertain",
        "Insufficient evidence of path relevance"
    )


def main():

    with V3_FILE.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        v3_rows = list(csv.DictReader(file))

    with CONTEXT_FILE.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        context_rows = list(csv.DictReader(file))

    # Match annotations using image and object.
    context_lookup = {}

    for row in context_rows:
        key = (row["image"], row["object"])
        if key in context_lookup:
            raise ValueError(
                f"Duplicate annotation key: {key}"
            )
        context_lookup[key] = row

    results = []

    for row in v3_rows:

        key = (row["image"], row["object"])
        context = context_lookup.get(key)

        if context is None:
            prediction = "uncertain"
            reason = "No Moondream context available"

        elif context["moondream_status"] != "success":
            prediction = "uncertain"
            reason = "Moondream analysis failed"

        else:
            prediction, reason = classify_relevance(
                row,
                context["moondream_description"]
            )

        results.append({
            "image": row["image"],
            "object": row["object"],
            "manual_label": row["relevance_label"],
            "v3_prediction": row["v3_prediction"],
            "v4_prediction": prediction,
            "reason": reason,
            "match_status": row["match_status"]
        })

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "object",
                "manual_label",
                "v3_prediction",
                "v4_prediction",
                "reason",
                "match_status"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 65)
    print("NAVIGATION V4 RELEVANCE EVALUATION")
    print("=" * 65)

    for row in results:
        print(
            f"{row['object']:<15} | "
            f"Manual: {row['manual_label']:<20} | "
            f"V4: {row['v4_prediction']}"
        )

    # Compare only definite, unambiguous annotations.
    eligible = [
        row for row in results
        if row["match_status"] == "matched"
        and row["manual_label"] in (
            "potential_obstacle",
            "not_path_obstacle"
        )
    ]

    correct = sum(
        row["manual_label"] == row["v4_prediction"]
        for row in eligible
    )

    print("\n" + "-" * 65)
    print(f"Eligible annotations: {len(eligible)}")
    print(f"Exact label matches: {correct}")

    if eligible:
        print(
            f"Exploratory match rate: "
            f"{correct / len(eligible) * 100:.2f}%"
        )

    print(
        "\nNote: These examples were inspected while "
        "designing the rules."
    )
    print(
        "This is an in-sample sanity check, "
        "not an independent accuracy estimate."
    )

    print(f"\nResults saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
