
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path

BASE = Path("datasets/v122_independent_test")
ORIGINAL = BASE / "images"
RECOVERED = BASE / "recovered_candidates"
GT = BASE / "annotations" / "ground_truth.csv"
REVIEW = BASE / "v122_category_review.csv"

OUTPUT = Path("datasets/v122_balanced_candidate")

CATEGORIES = [
    "ground_hazard",
    "raised_object",
    "flat_marking",
    "shadow",
]

TARGET = 15

# New candidates reviewed from contact sheets.
NEW_CANDIDATES = {
    "flat_marking": [
        "v122_062.jpg",
        "v122_065.jpg",
        "v122_068.jpg",
        "Cracked_pedestrian_crossing_in_Stuttgart_02.jpg",
        "Directional_arrow_in_Havant_Road_",
        "Stop_line_at_end_of_Firwood_Road_",
    ],
    "shadow": [
        "v122_070.jpg",
        "v122_072.jpg",
        "v122_073.jpg",
        "v122_074.jpg",
        "v122_075.jpg",
        "v122_080.jpg",
        "v122_084.jpg",
        "v122_086.jpg",
    ],
}

# Previously flagged for further manual review.
NEEDS_AUDIT = {
    "v122_001.jpg",
    "v122_004.jpeg",  # Watermark / image quality concern
    "v122_007.jpeg",
    "v122_009.jpeg",
    "v122_014.jpg",
    "v122_016.jpg",
    "v122_021.jpg",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def find_candidate(name):
    exact = RECOVERED / name

    if exact.is_file():
        return exact

    # Resolve the two long downloaded filenames
    # using their distinctive prefixes.
    matches = [
        p for p in RECOVERED.iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and p.name.startswith(name)
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one file matching {name!r}; "
            f"found {len(matches)}"
        )

    return matches[0]


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. "
            "No files were modified."
        )

    review_rows = read_csv(REVIEW)
    gt_rows = read_csv(GT)

    review_by_name = {
        row["image"]: row for row in review_rows
    }
    gt_by_name = {
        row["image"]: row for row in gt_rows
    }

    if len(review_by_name) != len(review_rows):
        raise ValueError("Duplicate filenames in category review.")

    if len(gt_by_name) != len(gt_rows):
        raise ValueError("Duplicate filenames in ground truth.")

    selected = []
    used_names = set()

    def add(path, category, source):
        if path.name in used_names:
            raise ValueError(f"Repeated filename: {path.name}")

        if not path.is_file():
            raise FileNotFoundError(path)

        selected.append({
            "image": path.name,
            "category": category,
            "source": source,
            "path": path,
            "has_annotation": path.name in gt_by_name,
            "needs_audit": path.name in NEEDS_AUDIT,
        })

        used_names.add(path.name)

    # 1. Preserve existing annotated images.
    for row in gt_rows:
        name = row["image"]
        category = row["label"]

        if category not in CATEGORIES:
            raise ValueError(f"Unknown label: {category}")

        add(ORIGINAL / name, category, "existing_annotated")

    counts = Counter(
        item["category"] for item in selected
    )

    # 2. Add new flat-marking and shadow candidates.
    for category, filenames in NEW_CANDIDATES.items():
        for filename in filenames:
            path = find_candidate(filename)

            if counts[category] >= TARGET:
                break

            add(path, category, "recovered_candidate")
            counts[category] += 1

    # 3. Fill remaining slots with existing reviewed images.
    for category in CATEGORIES:
        candidates = sorted(
            (
                row for row in review_rows
                if row.get("verified_category") == category
                and row["image"] not in used_names
            ),
            key=lambda row: row["image"],
        )

        for row in candidates:
            if counts[category] >= TARGET:
                break

            add(
                ORIGINAL / row["image"],
                category,
                "existing_unannotated",
            )
            counts[category] += 1

    # 4. Validate counts BEFORE creating output.
    print("\nPROPOSED V12.2 BALANCED DATASET")
    print("=" * 50)

    for category in CATEGORIES:
        print(f"{category:16s}: {counts[category]}/{TARGET}")

    if any(counts[c] != TARGET for c in CATEGORIES):
        print("\nInsufficient candidates. Nothing was copied.")
        return

    # Check byte-identical duplicates.
    hashes = {}

    for item in selected:
        digest = sha256(item["path"])

        if digest in hashes:
            raise ValueError(
                f"Identical files: {hashes[digest]} "
                f"and {item['image']}"
            )

        hashes[digest] = item["image"]

    # 5. Create separate output.
    output_images = OUTPUT / "images"
    output_annotations = OUTPUT / "annotations"

    output_images.mkdir(parents=True)
    output_annotations.mkdir(parents=True)

    report = []
    copied_gt = []

    for item in selected:
        shutil.copy2(
            item["path"],
            output_images / item["image"],
        )

        name = item["image"]

        if item["has_annotation"]:
            copied_gt.append(gt_by_name[name].copy())

        report.append({
            "image": name,
            "category": item["category"],
            "source": item["source"],
            "annotation_status": (
                "needs_manual_audit"
                if item["needs_audit"]
                else "existing_annotation"
                if item["has_annotation"]
                else "needs_annotation"
            ),
        })

    write_csv(
        output_annotations / "ground_truth.csv",
        ["image", "label", "x1", "y1", "x2", "y2"],
        copied_gt,
    )

    write_csv(
        OUTPUT / "selection_report.csv",
        ["image", "category", "source", "annotation_status"],
        report,
    )

    print("\nSelected images:", len(selected))
    print("Copied annotations:", len(copied_gt))
    print("Images requiring annotation:", 60 - len(copied_gt))
    print("Output:", OUTPUT)
    print("\nOriginal dataset was not modified.")


if __name__ == "__main__":
    main()
