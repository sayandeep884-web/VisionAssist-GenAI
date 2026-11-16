import csv
from collections import defaultdict

FILE = "runs/runtime_threshold_comparison.csv"

data = defaultdict(dict)

with open(FILE, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        data[row["image"]][float(row["threshold"])] = row

print("\nIMAGES WITH DIFFERENT NAVIGATION DIRECTIONS")
print("=" * 75)

for image, results in sorted(data.items()):

    low = results[0.25]
    high = results[0.50]

    if low["direction"] != high["direction"]:

        print(f"\nImage: {image}")

        print(
            f"0.25: {low['direction']} | "
            f"Closest: {low['closest_object']} | "
            f"Position: {low['closest_position']} | "
            f"Urgency: {low['urgency']}"
        )

        print(
            f"0.50: {high['direction']} | "
            f"Closest: {high['closest_object']} | "
            f"Position: {high['closest_position']} | "
            f"Urgency: {high['urgency']}"
        )