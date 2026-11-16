import csv
import json
import time
from pathlib import Path

from genai.moondream_analyzer import analyze_scene


DATASET_DIR = Path("datasets/navigation_relevance")
IMAGE_DIR = DATASET_DIR / "images"
LABEL_FILE = DATASET_DIR / "labels.csv"

OUTPUT_FILE = Path("runs/navigation_v4_context.csv")


def main():

    # Load manual annotations
    with LABEL_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        labels = list(csv.DictReader(file))

    if not labels:
        raise ValueError("No labels found.")

    # Group annotations by image
    labels_by_image = {}

    for label in labels:
        labels_by_image.setdefault(
            label["image"], []
        ).append(label)

    results = []

    # Analyze each image only once
    for index, (image_name, annotations) in enumerate(
        labels_by_image.items(), 1
    ):

        image_path = IMAGE_DIR / image_name

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        print(
            f"\n[{index}/{len(labels_by_image)}] "
            f"Analyzing: {image_name}"
        )

        start = time.perf_counter()

        try:
            scene_info = analyze_scene(str(image_path))

            if not isinstance(scene_info, dict):
                raise TypeError(
                    "analyze_scene must return a dictionary"
                )

            status = str(
                scene_info.get("status", "unknown")
            )

            description = str(
                scene_info.get("description", "")
            )

            hazards = scene_info.get(
                "possible_hazards", []
            )

            uncertainties = scene_info.get(
                "uncertainties", []
            )

            if not isinstance(hazards, list):
                hazards = [str(hazards)]

            if not isinstance(uncertainties, list):
                uncertainties = [str(uncertainties)]

        except Exception as error:

            status = "error"
            description = ""
            hazards = []
            uncertainties = [str(error)]

        elapsed = time.perf_counter() - start

        print("Status:", status)
        print("Description:", description)
        print("Possible hazards:", hazards)
        print("Uncertainties:", uncertainties)
        print(f"Elapsed time: {elapsed:.2f}s")

        for annotation in annotations:

            results.append({
                "image": image_name,
                "object": annotation["object"],
                "scene_category": annotation["scene_category"],
                "relevance_label": annotation["relevance_label"],
                "moondream_status": status,
                "moondream_description": description,
                "moondream_hazards": json.dumps(
                    hazards, ensure_ascii=False
                ),
                "moondream_uncertainties": json.dumps(
                    uncertainties, ensure_ascii=False
                ),
                "moondream_elapsed_seconds": round(
                    elapsed, 3
                )
            })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "image",
        "object",
        "scene_category",
        "relevance_label",
        "moondream_status",
        "moondream_description",
        "moondream_hazards",
        "moondream_uncertainties",
        "moondream_elapsed_seconds"
    ]

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    successful_images = {
        row["image"]
        for row in results
        if row["moondream_status"] == "success"
    }

    print("\n" + "=" * 55)
    print("NAVIGATION V4 SCENE CONTEXT EVALUATION")
    print("=" * 55)

    print(f"Images evaluated: {len(labels_by_image)}")
    print(f"Annotations recorded: {len(results)}")
    print(
        f"Images analyzed successfully: "
        f"{len(successful_images)}"
    )

    print(f"\nResults saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
