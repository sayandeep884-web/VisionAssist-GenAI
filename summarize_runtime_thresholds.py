import csv
from collections import defaultdict

FILE = "runs/runtime_threshold_comparison.csv"

data = defaultdict(dict)

with open(FILE, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        image = row["image"]
        threshold = float(row["threshold"])
        data[image][threshold] = row

total = len(data)

same_direction = 0
different_direction = 0
same_urgency = 0
no_detection_025 = 0
no_detection_050 = 0

detections_025 = []
detections_050 = []
time_025 = []
time_050 = []

direction_changes = defaultdict(int)

for image, results in data.items():

    a = results[0.25]
    b = results[0.50]

    d025 = int(a["detection_count"])
    d050 = int(b["detection_count"])

    detections_025.append(d025)
    detections_050.append(d050)

    time_025.append(float(a["yolo_time"]))
    time_050.append(float(b["yolo_time"]))

    if a["direction"] == b["direction"]:
        same_direction += 1
    else:
        different_direction += 1
        direction_changes[
            (a["direction"], b["direction"])
        ] += 1

    if a["urgency"] == b["urgency"]:
        same_urgency += 1

    if d025 == 0:
        no_detection_025 += 1

    if d050 == 0:
        no_detection_050 += 1


def average(values):
    return sum(values) / len(values) if values else 0


print("\nRUNTIME THRESHOLD COMPARISON")
print("=" * 40)

print("Images evaluated:", total)

print("\nAverage detections")
print("Confidence 0.25:", round(average(detections_025), 2))
print("Confidence 0.50:", round(average(detections_050), 2))

print("\nNavigation direction")
print("Same direction:", same_direction)
print("Different direction:", different_direction)

print("\nUrgency")
print("Same urgency:", same_urgency)
print("Different urgency:", total - same_urgency)

print("\nZero detections")
print("Confidence 0.25:", no_detection_025)
print("Confidence 0.50:", no_detection_050)

print("\nAverage YOLO inference time")
print("Confidence 0.25:", round(average(time_025), 4), "seconds")
print("Confidence 0.50:", round(average(time_050), 4), "seconds")

print("\nDirection changes (0.25 -> 0.50)")
for pair, count in direction_changes.items():
    print(f"{pair[0]} -> {pair[1]}: {count}")
