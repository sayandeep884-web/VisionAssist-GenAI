import csv
from pathlib import Path

V6_PATH = Path("runs/v6_development/v5_v6_comparison.csv")
V7_PATH = Path("runs/v7_development/v6_v7_comparison.csv")

OUTPUT_PATH = Path("runs/v8_development/v8_features.csv")


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key(row):
    return (
        row["image"],
        row["object"].lower(),
        row["instance_id"]
    )


def main():
    v6_rows = read_csv(V6_PATH)
    v7_rows = read_csv(V7_PATH)

    v6_lookup = {}

    for row in v6_rows:
        k = key(row)
        if k in v6_lookup:
            raise ValueError(f"Duplicate V6 key: {k}")
        v6_lookup[k] = row

    results = []
    seen = set()

    for row in v7_rows:
        k = key(row)

        if k in seen:
            raise ValueError(f"Duplicate V7 key: {k}")
        seen.add(k)

        if k not in v6_lookup:
            raise ValueError(f"Missing V6 record: {k}")

        old = v6_lookup[k]

        if old["ground_truth"] != row["ground_truth"]:
            raise ValueError(f"Ground-truth mismatch: {k}")

        results.append({
            "image": row["image"],
            "object": row["object"],
            "instance_id": row["instance_id"],
            "ground_truth": row["ground_truth"],
            "normalized_depth": old["normalized_depth"],
            "bottom_ratio": old["bottom_ratio"],
            "center_overlap": old["center_overlap"],
            "area_ratio": old["area_ratio"],
            "corridor_overlap": row["corridor_overlap"],
            "bottom_center_inside": row["bottom_center_inside"],
            "v6_prediction": row["v6_prediction"],
            "v7_prediction": row["v7_prediction"],
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nV8 Feature Preparation")
    print("=" * 50)
    print("Matched instances:", len(results))
    print("Output:", OUTPUT_PATH)

    print("\nPotential obstacles:")
    for row in results:
        if row["ground_truth"] == "potential_obstacle":
            print(
                row["image"],
                row["object"],
                "depth=", row["normalized_depth"],
                "bottom=", row["bottom_ratio"],
                "center=", row["center_overlap"],
                "area=", row["area_ratio"],
                "corridor=", row["corridor_overlap"],
                "contact=", row["bottom_center_inside"]
            )


if __name__ == "__main__":
    main()
