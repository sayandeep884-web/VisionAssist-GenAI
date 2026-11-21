import argparse
import csv
import hashlib
import shutil
from pathlib import Path
from PIL import Image

ROOT = Path("datasets/v1355_hazard_collection")
MANIFEST = ROOT / "image_manifest.csv"

FIELDS = [
    "image_id", "category", "subtype",
    "original_filename", "staged_filename",
    "width", "height", "sha256",
    "source_page_url", "photographer",
    "license", "license_url", "scene_group",
    "validation_status", "review_status"
]

def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--subtype", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    print("V16.1 - AUTOMATED BATCH COLLECTOR")
    print("=" * 65)

    source_dir = Path(args.input)

    if not source_dir.is_dir():
        raise SystemExit("ERROR: Input directory missing.")

    if not MANIFEST.is_file():
        raise SystemExit("ERROR: Main manifest missing.")

    if not 1 <= args.limit <= 20:
        raise SystemExit("ERROR: Limit must be between 1 and 20.")

    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        existing = list(csv.DictReader(f))

    existing_ids = {r["image_id"] for r in existing}
    existing_hashes = {r["sha256"].lower() for r in existing}

    files = sorted(
        p for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if len(files) > args.limit:
        raise SystemExit(
            f"ERROR: Found {len(files)} images; "
            f"limit is {args.limit}. Split into smaller batches."
        )

    if not files:
        raise SystemExit("ERROR: No supported images found.")

    batch_name = f"{args.prefix.lower()}_{args.start:03d}"
    batch_dir = ROOT / "staging" / "batches" / batch_name
    report = batch_dir / "batch_report.csv"

    if batch_dir.exists():
        raise SystemExit(
            "ERROR: Batch directory already exists. "
            "Existing data will not be overwritten."
        )

    # Preflight: validate every image before writing anything.
    prepared = []
    seen_hashes = set()

    for index, path in enumerate(files):
        image_id = f"{args.prefix}{args.start + index:03d}"

        if image_id in existing_ids:
            raise SystemExit(f"ERROR: ID already exists: {image_id}")

        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                width, height = im.size
                fmt = im.format
        except Exception as e:
            raise SystemExit(f"ERROR: Invalid image {path.name}: {e}")

        if fmt not in {"JPEG", "PNG"}:
            raise SystemExit(f"ERROR: Unsupported format: {path.name}")

        if width < 320 or height < 240:
            raise SystemExit(f"ERROR: Image too small: {path.name}")

        sha = file_hash(path)

        if sha in existing_hashes:
            raise SystemExit(f"ERROR: Dataset duplicate: {path.name}")

        if sha in seen_hashes:
            raise SystemExit(f"ERROR: Duplicate within batch: {path.name}")

        seen_hashes.add(sha)

        extension = ".jpg" if fmt == "JPEG" else ".png"
        staged_name = image_id + extension

        prepared.append({
            "image_id": image_id,
            "category": args.category,
            "subtype": args.subtype,
            "original_filename": path.name,
            "staged_filename": staged_name,
            "width": width,
            "height": height,
            "sha256": sha,
            "source_page_url": "",
            "photographer": "",
            "license": "",
            "license_url": "",
            "scene_group": "",
            "validation_status": "passed",
            "review_status": "pending_source_and_visual_review",
            "_source": path
        })

    images_dir = batch_dir / "images"

    try:
        images_dir.mkdir(parents=True)

        for row in prepared:
            destination = images_dir / row["staged_filename"]
            shutil.copy2(row["_source"], destination)

            if file_hash(destination) != row["sha256"]:
                raise RuntimeError(
                    f"Staged hash mismatch: {row['image_id']}"
                )

        with report.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()

            for row in prepared:
                writer.writerow({k: row[k] for k in FIELDS})

    except Exception:
        shutil.rmtree(batch_dir)
        raise

    print("Images validated:", len(prepared))
    print("Duplicates: NONE")
    print("Staged directory:", images_dir)
    print("Report:", report)

    print("\nIMAGE IDs")
    for row in prepared:
        print(row["image_id"], "<-", row["original_filename"])

    print("\nSource attribution: PENDING")
    print("Visual review: PENDING")
    print("Main dataset modified: NO")
    print("\nSTATUS: BATCH STAGING COMPLETE")

if __name__ == "__main__":
    main()
