import csv
import time
from pathlib import Path

from genai.moondream_analyzer import analyze_scene


IMAGE_DIR = Path("datasets/navigation_validation/images")

OUTPUT_FILE = Path(
    "runs/v4_validation/moondream_context.csv"
)

MANIFEST_FILE = Path(
    "datasets/navigation_validation/annotations/image_manifest.csv"
)


def load_existing_results():
    results = {}

    if not OUTPUT_FILE.exists():
        return results

    with OUTPUT_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        for row in csv.DictReader(file):
            results[row["image"]] = row

    return results


def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    with MANIFEST_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        images = [
            row["image"]
            for row in csv.DictReader(file)
        ]

    existing = load_existing_results()

    fieldnames = [
        "image",
        "status",
        "description",
        "latency"
    ]

    print("Total validation images:", len(images))

    for index, image_name in enumerate(images, start=1):

        previous = existing.get(image_name)

        if (
            previous
            and previous.get("status") == "success"
            and previous.get("description", "").strip()
        ):
            print(
                f"[{index}/{len(images)}] "
                f"Skipping completed: {image_name}"
            )
            continue

        image_path = IMAGE_DIR / image_name

        if not image_path.exists():
            print("Missing image:", image_path)
            continue

        print(
            f"[{index}/{len(images)}] "
            f"Analyzing {image_name}..."
        )

        start = time.perf_counter()

        try:
            result = analyze_scene(str(image_path))

            status = result.get("status", "unknown")
            description = result.get("description", "")
            latency = result.get(
                "latency",
                round(time.perf_counter() - start, 3)
            )

        except Exception as error:
            status = "error"
            description = str(error)
            latency = round(
                time.perf_counter() - start, 3
            )

        existing[image_name] = {
            "image": image_name,
            "status": status,
            "description": description,
            "latency": latency
        }

        # Save after each image so interrupted
        # experiments can be resumed.
        with OUTPUT_FILE.open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            for name in images:
                if name in existing:
                    writer.writerow(existing[name])

        print(
            f"  Status: {status} | "
            f"Latency: {latency}s"
        )

    print("\nFinished.")
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()