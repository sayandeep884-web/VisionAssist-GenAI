import csv
import json
from pathlib import Path
from collections import defaultdict

# =====================================================
# PATHS
# =====================================================

INPUT_CSV = Path(
    "runs/v9_development/v98_recognition_results.csv"
)

OUTPUT_DIR = Path("runs/v9_development")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REVIEW_CSV = OUTPUT_DIR / "v99_manual_review.csv"
SUMMARY_JSON = OUTPUT_DIR / "v99_summary.json"

CATEGORIES = [
    "raised_object",
    "flat_marking",
    "shadow",
    "ground_hazard",
]


# =====================================================
# CREATE MANUAL REVIEW SHEET
# =====================================================

def create_review_sheet():

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    with INPUT_CSV.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 40:
        raise ValueError(
            f"Expected 40 results, found {len(rows)}"
        )

    fieldnames = [
        "image",
        "ground_truth",
        "configuration",
        "status",
        "description",
        "target_recognized",
        "hallucination",
        "safety_relevant_miss",
        "review_notes",
    ]

    if REVIEW_CSV.exists():
        print("Review sheet already exists.")
        print("Existing manual scores preserved.")
        return

    with REVIEW_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                "image": row["image"],
                "ground_truth": row["ground_truth"],
                "configuration": row["configuration"],
                "status": row["status"],
                "description": row["description"],
                "target_recognized": "",
                "hallucination": "",
                "safety_relevant_miss": "",
                "review_notes": "",
            })

    print("Manual review sheet created:")
    print(REVIEW_CSV)


# =====================================================
# LOAD REVIEWED RESULTS
# =====================================================

def load_reviewed_results():

    with REVIEW_CSV.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 40:
        raise ValueError(
            f"Expected 40 review rows, found {len(rows)}"
        )

    required_fields = [
        "target_recognized",
        "hallucination",
        "safety_relevant_miss",
    ]

    for row in rows:

        for field in required_fields:

            value = row[field].strip().lower()

            if value not in ("yes", "no"):
                raise ValueError(
                    f"Review incomplete or invalid: "
                    f"{row['image']} "
                    f"{row['configuration']} "
                    f"{field}={value!r}"
                )

    return rows


# =====================================================
# CALCULATE METRICS
# =====================================================

def calculate_metrics(rows):

    grouped = defaultdict(list)

    for row in rows:
        key = (
            row["configuration"],
            row["ground_truth"],
        )
        grouped[key].append(row)

    summary = {}

    for configuration in [
        "full_image",
        "target_crop",
    ]:

        summary[configuration] = {}

        config_rows = [
            row for row in rows
            if row["configuration"] == configuration
        ]

        for category in CATEGORIES:

            subset = grouped[
                (configuration, category)
            ]

            total = len(subset)

            recognized = sum(
                row["target_recognized"].lower() == "yes"
                for row in subset
            )

            hallucinations = sum(
                row["hallucination"].lower() == "yes"
                for row in subset
            )

            safety_misses = sum(
                row["safety_relevant_miss"].lower() == "yes"
                for row in subset
            )

            summary[configuration][category] = {
                "total": total,
                "recognized": recognized,
                "recognition_rate": round(
                    recognized / total, 4
                ) if total else 0,
                "hallucinations": hallucinations,
                "safety_relevant_misses": safety_misses,
            }

        total = len(config_rows)

        recognized = sum(
            row["target_recognized"].lower() == "yes"
            for row in config_rows
        )

        summary[configuration]["overall"] = {
            "total": total,
            "recognized": recognized,
            "recognition_rate": round(
                recognized / total, 4
            ) if total else 0,
            "hallucinations": sum(
                row["hallucination"].lower() == "yes"
                for row in config_rows
            ),
            "safety_relevant_misses": sum(
                row["safety_relevant_miss"].lower() == "yes"
                for row in config_rows
            ),
        }

    return summary


# =====================================================
# MAIN
# =====================================================

print("\nVISIONASSIST V9.9 STRUCTURED EVALUATION")
print("=" * 65)

create_review_sheet()

try:
    rows = load_reviewed_results()

except ValueError as error:
    print("\nManual review required.")
    print(error)
    print("\nOpen this CSV and fill the review columns:")
    print(REVIEW_CSV)
    print("\nUse only 'yes' or 'no'.")
    raise SystemExit(0)

summary = calculate_metrics(rows)

with SUMMARY_JSON.open(
    "w", encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

for configuration, metrics in summary.items():

    print(f"\nConfiguration: {configuration}")

    for category in CATEGORIES:

        item = metrics[category]

        print(
            f"  {category:<17} "
            f"{item['recognized']}/{item['total']} "
            f"({item['recognition_rate'] * 100:.1f}%)"
        )

    overall = metrics["overall"]

    print(
        "\n  Overall recognition:",
        f"{overall['recognized']}/{overall['total']}"
    )

    print(
        "  Hallucination flags:",
        overall["hallucinations"]
    )

    print(
        "  Safety-relevant misses:",
        overall["safety_relevant_misses"]
    )

print("\nSummary saved:", SUMMARY_JSON)
print("=" * 65)