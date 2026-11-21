from pathlib import Path
from PIL import Image
import hashlib
import csv

ROOT = Path("datasets/v1355_hazard_collection")

SOURCE = ROOT / "staging/downloads/openimages"
OUTPUT = ROOT / "staging/metadata/v1466_verification.csv"

CLASSES = ["bicycle", "chair", "suitcase", "backpack"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

records = []

print("\nV14.66 - OPEN IMAGES VERIFICATION")
print("=" * 60)

for class_name in CLASSES:

    folder = SOURCE / class_name
    images_dir = folder / "images/val"
    labels_dir = folder / "labels/val"

    print(f"\nCLASS: {class_name.upper()}")

    if not images_dir.exists():
        print("ERROR: Image directory missing")
        continue

    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    valid = 0
    invalid = 0

    for image_path in images:

        issues = []
        label_path = labels_dir / (image_path.stem + ".txt")

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size

            image_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

        except Exception as error:
            issues.append(f"Invalid image: {error}")
            width, height = 0, 0
            image_hash = ""

        box_count = 0

        if not label_path.is_file():
            issues.append("Missing YOLO label")
        else:
            lines = [
                line.strip()
                for line in label_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]

            if not lines:
                issues.append("Empty YOLO label")

            for line in lines:
                try:
                    values = line.split()

                    if len(values) != 5:
                        raise ValueError("Expected five values")

                    class_id = int(values[0])
                    x, y, w, h = map(float, values[1:])

                    if class_id != 0:
                        raise ValueError("Unexpected class ID")

                    if not (
                        0 <= x <= 1
                        and 0 <= y <= 1
                        and 0 < w <= 1
                        and 0 < h <= 1
                        and x - w / 2 >= -1e-5
                        and x + w / 2 <= 1 + 1e-5
                        and y - h / 2 >= -1e-5
                        and y + h / 2 <= 1 + 1e-5
                    ):
                        raise ValueError("Invalid box coordinates")

                    box_count += 1

                except Exception as error:
                    issues.append(f"Invalid annotation: {error}")

        status = "PASS" if not issues else "FAIL"

        if status == "PASS":
            valid += 1
        else:
            invalid += 1

        records.append({
            "class": class_name,
            "image": str(image_path),
            "label": str(label_path),
            "width": width,
            "height": height,
            "sha256": image_hash,
            "box_count": box_count,
            "status": status,
            "issues": "; ".join(issues)
        })

    print("Images found:", len(images))
    print("Valid:", valid)
    print("Invalid:", invalid)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "class", "image", "label",
            "width", "height", "sha256",
            "box_count", "status", "issues"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\nVERIFICATION SUMMARY")
print("=" * 60)
print("Total images:", len(records))
print("Passed:", sum(r["status"] == "PASS" for r in records))
print("Failed:", sum(r["status"] == "FAIL" for r in records))
print("Report:", OUTPUT)
print("Pilot dataset unchanged.")
