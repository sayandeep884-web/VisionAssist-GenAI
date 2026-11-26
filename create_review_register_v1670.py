import csv
from datetime import date
from pathlib import Path

BASE = Path("datasets/v1668_yolo_export")
EXPORT_MANIFEST = BASE / "export_manifest.csv"

REVIEW_DIR = Path(
    "datasets/v1670_annotation_review"
)
OUTPUT = REVIEW_DIR / "annotation_review_v1670.csv"

DECISIONS = {
    "P011": (
        "accepted",
        "Crossing stripes are adequately boxed",
        "none",
    ),
    "P017": (
        "conditional",
        "Tree shadow class is correct; annotation is not exhaustive",
        "check_annotation_completeness",
    ),
    "P020": (
        "hold",
        "Large shadow is visible but vehicle origin is unverified",
        "verify_class",
    ),
    "P022": (
        "conditional",
        "Foreground pothole is plausible; additional road damage may need annotation",
        "check_annotation_completeness",
    ),
    "OD022": (
        "conditional",
        "Water-filled roadside channel; structure partly obscured",
        "refine_box_and_verify_class",
    ),
    "CH028": (
        "accepted",
        "Chair is correctly localized",
        "none",
    ),
    "SC028": (
        "accepted",
        "Distant suitcase is correctly localized",
        "none",
    ),
    "SC029": (
        "accepted",
        "Suitcase is correctly localized",
        "none",
    ),
}

FIELDS = [
    "image_id",
    "category",
    "subtype",
    "original_status",
    "review_decision",
    "review_reason",
    "required_action",
    "training_eligible",
    "review_date",
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Review register already exists: {OUTPUT}"
        )

    with EXPORT_MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        exported = {
            row["image_id"]: row
            for row in csv.DictReader(f)
        }

    if len(exported) != 51:
        raise ValueError(
            "Expected 51 unique exported images"
        )

    if not set(DECISIONS).issubset(exported):
        raise ValueError(
            "Some review IDs are absent from export"
        )

    records = []

    for image_id, (
        decision, reason, action
    ) in DECISIONS.items():

        source = exported[image_id]

        records.append({
            "image_id": image_id,
            "category": source["category"],
            "subtype": source["subtype"],
            "original_status": source["status"],
            "review_decision": decision,
            "review_reason": reason,
            "required_action": action,
            "training_eligible": (
                "yes" if decision == "accepted"
                else "no"
            ),
            "review_date": date.today().isoformat(),
        })

    REVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )
        writer.writeheader()
        writer.writerows(records)

    print("=" * 60)
    print("V16.70 ANNOTATION REVIEW REGISTER")
    print("=" * 60)
    print("Reviewed records:", len(records))
    print(
        "Accepted:",
        sum(
            r["review_decision"] == "accepted"
            for r in records
        )
    )
    print(
        "Conditional:",
        sum(
            r["review_decision"] == "conditional"
            for r in records
        )
    )
    print(
        "On hold:",
        sum(
            r["review_decision"] == "hold"
            for r in records
        )
    )
    print("Output:", OUTPUT)
    print("Source dataset modified: NO")
    print("YOLO export modified: NO")
    print("FINAL RESULT: PASS")


if __name__ == "__main__":
    main()
