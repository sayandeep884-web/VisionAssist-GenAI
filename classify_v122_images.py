import base64
import csv
import re
import time
from collections import Counter
from pathlib import Path

import requests
from PIL import Image

BASE = Path("datasets/v122_independent_test")
IMAGE_DIR = BASE / "images"
ANNOTATIONS = BASE / "annotations" / "ground_truth.csv"
OUTPUT = BASE / "v122_category_review.csv"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "moondream"

CATEGORIES = [
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_existing_labels():
    labels = {}

    if not ANNOTATIONS.exists():
        return labels

    with ANNOTATIONS.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        for row in csv.DictReader(f):
            name = row.get("image", "").strip()
            label = row.get("label", "").strip()

            if name and label in CATEGORIES:
                labels[name] = label

    return labels


def classify_with_moondream(image_path):
    with Image.open(image_path) as img:
        img.thumbnail((1024, 1024))
        import io

        buffer = io.BytesIO()
        img.convert("RGB").save(
            buffer, format="JPEG", quality=85
        )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    prompt = """
Classify the most prominent walking-surface feature
in this photograph into exactly ONE category:

ground_hazard: pothole, broken or uneven pavement,
open drain, physical hole or depression.

raised_object: bollard, pole, box, barrier, or
physical obstacle protruding above the surface.

flat_marking: painted road line, arrow, zebra
crossing, or painted pavement symbol.

shadow: dark region cast by an object onto the
road or walking surface.

If none applies or the image is ambiguous,
answer uncertain.

Return exactly one word from:
ground_hazard
raised_object
flat_marking
shadow
uncertain

Do not provide an explanation.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "images": [encoded],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=120,
    )

    response.raise_for_status()

    answer = response.json().get(
        "response", ""
    ).strip().lower()

    # Exact token matching prevents accidental
    # matching inside longer unrelated text.
    matches = re.findall(
        r"\b(?:ground_hazard|raised_object|"
        r"flat_marking|shadow|uncertain)\b",
        answer,
    )

    if len(matches) == 1:
        return matches[0]

    return "uncertain"


def main():
    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    existing_labels = load_existing_labels()

    print("\nVISIONASSIST V12.2 CATEGORY REVIEW")
    print("=" * 55)
    print("Images found:", len(images))
    print("Existing annotations:", len(existing_labels))

    rows = []

    for index, path in enumerate(images, 1):
        print(
            f"\n[{index}/{len(images)}] {path.name}"
        )

        existing_label = existing_labels.get(
            path.name, ""
        )

        if existing_label:
            predicted = existing_label
            status = "existing_annotation"

        else:
            try:
                start = time.perf_counter()

                predicted = classify_with_moondream(
                    path
                )

                elapsed = time.perf_counter() - start

                print(
                    f"Moondream: {predicted} "
                    f"({elapsed:.2f}s)"
                )

                status = "needs_review"

            except Exception as error:
                predicted = "uncertain"
                status = "error"
                print("ERROR:", error)

        rows.append({
            "image": path.name,
            "existing_label": existing_label,
            "predicted_category": predicted,
            "verified_category": existing_label,
            "status": status,
        })

        # Save progress after every image.
        with OUTPUT.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "image",
                    "existing_label",
                    "predicted_category",
                    "verified_category",
                    "status",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    counts = Counter(
        row["predicted_category"]
        for row in rows
    )

    print("\nCATEGORY DISTRIBUTION")
    print("=" * 55)

    for category in CATEGORIES:
        print(
            f"{category}: "
            f"{counts[category]}/15"
        )

    print("uncertain:", counts["uncertain"])
    print("\nReview CSV:", OUTPUT)
    print(
        "\nIMPORTANT: Predictions are provisional. "
        "Verify categories visually before balancing."
    )


if __name__ == "__main__":
    main()
