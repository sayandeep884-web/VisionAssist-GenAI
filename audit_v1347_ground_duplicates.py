from pathlib import Path
from PIL import Image, ImageOps
import hashlib
import itertools
import pandas as pd

ROOT = Path("datasets/v1338_hazard_expansion")

PILOT = ROOT / "pilot_batch.csv"

DATASETS = {
    "v9_development": Path(
        "datasets/v9_development/images"
    ),
    "v118_validation": Path(
        "datasets/v118_validation/images"
    ),
    "v122_frozen": Path(
        "datasets/v122_balanced_frozen/images"
    ),
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def dhash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("L").resize((9, 8))

        pixels = list(img.getdata())

    bits = 0

    for y in range(8):
        for x in range(8):
            left = pixels[y * 9 + x]
            right = pixels[y * 9 + x + 1]

            bits = (bits << 1) | int(left > right)

    return bits


def hamming(a, b):
    return (a ^ b).bit_count()


def main():

    pilot = pd.read_csv(PILOT)

    ground = pilot[
        pilot["category"] == "ground_hazard"
    ]

    pilot_paths = []

    for row in ground.itertuples(index=False):

        folder = (
            ROOT / "images"
            / row.category
            / row.subtype
        )

        matches = [
            p for p in folder.iterdir()
            if p.is_file()
            and p.stem == row.pilot_id
            and p.suffix.lower() in EXTENSIONS
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one image: {row.pilot_id}"
            )

        pilot_paths.append(
            (row.pilot_id, matches[0])
        )

    reference_paths = []

    for dataset, folder in DATASETS.items():

        if not folder.exists():
            raise FileNotFoundError(folder)

        for path in folder.rglob("*"):

            if (
                path.is_file()
                and path.suffix.lower() in EXTENSIONS
            ):
                reference_paths.append(
                    (dataset, path)
                )

    print("\nV13.47 DUPLICATE AUDIT")
    print("=" * 70)

    print("Pilot images:", len(pilot_paths))
    print("Reference images:", len(reference_paths))

    all_images = [
        ("pilot", pilot_id, path)
        for pilot_id, path in pilot_paths
    ] + [
        (dataset, path.name, path)
        for dataset, path in reference_paths
    ]

    signatures = []

    for dataset, name, path in all_images:

        signatures.append({
            "dataset": dataset,
            "name": name,
            "path": str(path),
            "sha256": sha256(path),
            "dhash": dhash(path),
        })

    pilot_signatures = [
        s for s in signatures
        if s["dataset"] == "pilot"
    ]

    other_signatures = [
        s for s in signatures
        if s["dataset"] != "pilot"
    ]

    comparisons = []

    for pilot_image in pilot_signatures:

        for reference in other_signatures:

            distance = hamming(
                pilot_image["dhash"],
                reference["dhash"]
            )

            comparisons.append({
                "pilot_id": pilot_image["name"],
                "reference_dataset": reference["dataset"],
                "reference_image": reference["name"],
                "exact_duplicate": (
                    pilot_image["sha256"]
                    == reference["sha256"]
                ),
                "dhash_distance": distance,
            })

    # Also compare pilot images with each other.
    for a, b in itertools.combinations(
        pilot_signatures, 2
    ):

        comparisons.append({
            "pilot_id": a["name"],
            "reference_dataset": "pilot",
            "reference_image": b["name"],
            "exact_duplicate": (
                a["sha256"] == b["sha256"]
            ),
            "dhash_distance": hamming(
                a["dhash"], b["dhash"]
            ),
        })

    results = pd.DataFrame(comparisons)

    output = Path("runs/v1347_duplicate_audit")
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "duplicate_comparisons.csv",
        index=False
    )

    flagged = results[
        (results["exact_duplicate"])
        | (results["dhash_distance"] <= 5)
    ].copy()

    print("\nEXACT DUPLICATES")
    print(int(results["exact_duplicate"].sum()))

    print("\nNEAR-DUPLICATE CANDIDATES (dHash <= 5)")
    print(len(flagged))

    if not flagged.empty:
        print(
            flagged[
                [
                    "pilot_id",
                    "reference_dataset",
                    "reference_image",
                    "dhash_distance",
                ]
            ].to_string(index=False)
        )
    else:
        print("No candidates flagged.")

    print("\nSaved:", output / "duplicate_comparisons.csv")
    print("Original images unchanged.")


if __name__ == "__main__":
    main()