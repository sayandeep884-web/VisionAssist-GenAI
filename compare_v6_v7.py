
import csv
from collections import Counter
from pathlib import Path

V6_CSV = Path(
    "runs/v6_development/v5_v6_comparison.csv"
)

V7_CSV = Path(
    "runs/v7_development/v7_predictions.csv"
)

OUTPUT_CSV = Path(
    "runs/v7_development/v6_v7_comparison.csv"
)

LABELS = (
    "potential_obstacle",
    "not_path_obstacle",
    "uncertain",
)


def load_csv(path):
    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def record_key(row):
    return (
        row["image"].strip(),
        row["object"].strip().lower(),
        row["instance_id"].strip(),
    )


def build_lookup(rows, source_name):
    lookup = {}

    for row in rows:
        key = record_key(row)

        if key in lookup:
            raise ValueError(
                f"Duplicate instance in {source_name}: {key}"
            )

        lookup[key] = row

    return lookup


def summarize(rows, prediction_column):
    confusion = Counter()

    for row in rows:
        gt = row["ground_truth"]
        pred = row[prediction_column]

        confusion[(gt, pred)] += 1

    total = len(rows)

    correct = sum(
        row["ground_truth"] == row[prediction_column]
        for row in rows
    )

    abstained = sum(
        row[prediction_column] == "uncertain"
        for row in rows
    )

    definite = [
        row for row in rows
        if row["ground_truth"] != "uncertain"
    ]

    covered = sum(
        row[prediction_column] != "uncertain"
        for row in definite
    )

    tp = confusion[
        ("potential_obstacle", "potential_obstacle")
    ]

    fp = confusion[
        ("not_path_obstacle", "potential_obstacle")
    ]

    missed = sum(
        row["ground_truth"] == "potential_obstacle"
        and row[prediction_column] != "potential_obstacle"
        for row in rows
    )

    potential_total = sum(
        row["ground_truth"] == "potential_obstacle"
        for row in rows
    )

    return {
        "correct": correct,
        "total": total,
        "abstained": abstained,
        "covered": covered,
        "definite_total": len(definite),
        "tp": tp,
        "fp": fp,
        "missed": missed,
        "potential_total": potential_total,
    }


def main():
    v6_rows = load_csv(V6_CSV)
    v7_rows = load_csv(V7_CSV)

    v6_lookup = build_lookup(v6_rows, "V6")
    v7_lookup = build_lookup(v7_rows, "V7")

    v7_keys = set(v7_lookup)

    missing = v7_keys - set(v6_lookup)

    if missing:
        raise ValueError(
            f"Instances missing from V6: {sorted(missing)}"
        )

    comparison = []

    for key in sorted(v7_keys):
        old = v6_lookup[key]
        new = v7_lookup[key]

        if old["ground_truth"] != new["ground_truth"]:
            raise ValueError(
                f"Ground-truth mismatch for {key}"
            )

        if old["v6_prediction"] not in LABELS:
            raise ValueError(
                f"Invalid V6 prediction for {key}"
            )

        if new["v7_prediction"] not in LABELS:
            raise ValueError(
                f"Invalid V7 prediction for {key}"
            )

        comparison.append({
            "image": key[0],
            "object": key[1],
            "instance_id": key[2],
            "ground_truth": new["ground_truth"],
            "v6_prediction": old["v6_prediction"],
            "v7_prediction": new["v7_prediction"],
            "changed": (
                old["v6_prediction"]
                != new["v7_prediction"]
            ),
            "corridor_overlap": new["corridor_overlap"],
            "bottom_center_inside": (
                new["bottom_center_inside"]
            ),
        })

    OUTPUT_CSV.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(comparison[0].keys())
        )
        writer.writeheader()
        writer.writerows(comparison)

    v6 = summarize(comparison, "v6_prediction")
    v7 = summarize(comparison, "v7_prediction")

    print("\nVisionAssist V6 vs V7")
    print("=" * 65)
    print("Matched instances:", len(comparison))

    print(
        f"\n{'Metric':<38}"
        f"{'V6':>12}{'V7':>12}"
    )
    print("-" * 65)

    metrics = [
        (
            "Exact label agreement",
            f"{v6['correct']}/{v6['total']}",
            f"{v7['correct']}/{v7['total']}",
        ),
        (
            "Abstentions",
            str(v6["abstained"]),
            str(v7["abstained"]),
        ),
        (
            "Definite-GT prediction coverage",
            f"{v6['covered']}/{v6['definite_total']}",
            f"{v7['covered']}/{v7['definite_total']}",
        ),
        (
            "Correct potential obstacles",
            str(v6["tp"]),
            str(v7["tp"]),
        ),
        (
            "False-positive potential predictions",
            str(v6["fp"]),
            str(v7["fp"]),
        ),
        (
            "Potential obstacles not identified",
            str(v6["missed"]),
            str(v7["missed"]),
        ),
    ]

    for label, old, new in metrics:
        print(f"{label:<38}{old:>12}{new:>12}")

    print("\nChanged predictions")
    print("-" * 65)

    changed = [
        row for row in comparison
        if row["changed"]
    ]

    for row in changed:
        print(
            f"{row['image']} "
            f"{row['object']} #{row['instance_id']}: "
            f"{row['v6_prediction']} -> "
            f"{row['v7_prediction']} "
            f"(GT={row['ground_truth']})"
        )

    print("\nTotal changed predictions:", len(changed))
    print("Saved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
