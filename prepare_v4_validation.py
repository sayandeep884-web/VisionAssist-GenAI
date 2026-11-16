import csv
from pathlib import Path

from computer_vision.detector import detect_objects


IMAGE_DIR = Path("datasets/navigation_validation/images")
ANNOTATION_DIR = Path("datasets/navigation_validation/annotations")

OUTPUT_FILE = ANNOTATION_DIR / "labels_instances.csv"
MANIFEST_FILE = ANNOTATION_DIR / "image_manifest.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():

    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

    # Avoid accidentally overwriting manual annotations.
    if OUTPUT_FILE.exists():
        print(f"Annotation file already exists: {OUTPUT_FILE}")
        print("No changes made.")
        return

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        print("No validation images found.")
        return

    annotations = []
    manifest = []

    for image_path in images:

        print(f"Processing: {image_path.name}")

        detections = detect_objects(str(image_path))

        class_counts = {}

        for detection in detections:

            object_name = detection["object"]

            class_counts[object_name] = (
                class_counts.get(object_name, 0) + 1
            )

            instance_id = class_counts[object_name]

            x1, y1, x2, y2 = detection["box"]

            annotations.append({
                "image": image_path.name,
                "object": object_name,
                "instance_id": instance_id,
                "x1": round(float(x1), 2),
                "y1": round(float(y1), 2),
                "x2": round(float(x2), 2),
                "y2": round(float(y2), 2),
                "confidence": round(
                    float(detection["confidence"]), 4
                ),
                "scene_category": "",
                "relevance_label": "",
                "review_status": "unreviewed"
            })

        manifest.append({
            "image": image_path.name,
            "detected_instances": len(detections),
            "scene_category": "",
            "scene_hazard_label": "",
            "review_status": "unreviewed"
        })

    annotation_fields = [
        "image",
        "object",
        "instance_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
        "scene_category",
        "relevance_label",
        "review_status"
    ]

    manifest_fields = [
        "image",
        "detected_instances",
        "scene_category",
        "scene_hazard_label",
        "review_status"
    ]

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=annotation_fields
        )

        writer.writeheader()
        writer.writerows(annotations)

    with MANIFEST_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=manifest_fields
        )

        writer.writeheader()
        writer.writerows(manifest)

    print("\n" + "=" * 50)
    print("V4 INDEPENDENT VALIDATION DATASET")
    print("=" * 50)
    print(f"Images processed: {len(images)}")
    print(f"YOLO instances: {len(annotations)}")
    print(f"Instance annotations: {OUTPUT_FILE}")
    print(f"Image manifest: {MANIFEST_FILE}")
    print("\nManual labels are intentionally blank.")


if __name__ == "__main__":
    main()
