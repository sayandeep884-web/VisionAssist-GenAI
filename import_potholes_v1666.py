import csv
import hashlib
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from PIL import Image

BASE = Path("datasets/v1355_hazard_collection")
STAGE = BASE / "staging/downloads/v1666"
MANIFEST = BASE / "image_manifest.csv"

PENDING = BASE / (
    "staging/annotations_pending_review/"
    "ground_hazard/v1666_pothole_boxes.csv"
)

FINAL = BASE / (
    "annotations/ground_hazard/v1666_pothole_boxes.csv"
)

DEST = BASE / "images/ground_hazard/pothole"
BACKUPS = BASE / "staging/backups"

CANDIDATES = {
    "PH027": {
        "title": "A pothole in Dilova Street in Kyiv.jpg",
        "photographer": "Роман Рябенко",
        "license": "CC0",
        "license_url": "http://creativecommons.org/publicdomain/zero/1.0/deed.en",
        "size": (1280, 720),
        "sha": "966eefb4ded436973d825848e1c3f32cbe84f9b403b3181a5e5da7e3d0562385",
        "box": (110, 165, 960, 595),
    },
    "PH031": {
        "title": "Pothole in an asphalt pavement.jpg",
        "photographer": "Frankie Fouganthin",
        "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0",
        "size": (1280, 853),
        "sha": "75b270941ab2cba9543d5578fbaa04f7ee5cd60ec723bcbc642627ff6d1fa539",
        "box": (155, 170, 1050, 710),
    },
}

BOX_FIELDS = [
    "image_id", "object_class", "x1", "y1", "x2", "y2"
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_url(title):
    return (
        "https://commons.wikimedia.org/wiki/File:"
        + quote(title.replace(" ", "_"), safe="()_,")
    )


def scene_group(title):
    return "commons_" + hashlib.sha256(
        title.encode("utf-8")
    ).hexdigest()[:16]


def main():
    print("=" * 60)
    print("VISIONASSIST V16.66 POTHOLE CONTROLLED IMPORT")
    print("=" * 60)

    fields, original = read_csv(MANIFEST)
    annotation_fields, annotations = read_csv(PENDING)

    required = {
        "image_id", "category", "subtype", "filename",
        "source_page_url", "photographer", "license",
        "license_url", "scene_group", "sha256",
        "x1", "y1", "x2", "y2", "status", "review_notes"
    }

    if not fields or not required.issubset(fields):
        raise ValueError("Unexpected manifest schema")

    if len(original) != 54:
        raise ValueError("Expected exactly 54 existing records")

    if annotation_fields != BOX_FIELDS:
        raise ValueError("Unexpected annotation schema")

    if len(annotations) != 2:
        raise ValueError("Expected exactly two annotations")

    if {r["image_id"] for r in annotations} != set(CANDIDATES):
        raise ValueError("Annotation IDs mismatch")

    if FINAL.exists():
        raise FileExistsError(FINAL)

    existing_ids = [r["image_id"] for r in original]
    existing_hashes = {
        r["sha256"].strip().lower()
        for r in original if r["sha256"].strip()
    }
    existing_urls = {
        r["source_page_url"].strip()
        for r in original if r["source_page_url"].strip()
    }
    existing_groups = {
        r["scene_group"].strip()
        for r in original if r["scene_group"].strip()
    }

    if len(existing_ids) != len(set(existing_ids)):
        raise ValueError("Existing manifest has duplicate IDs")

    new_rows = []
    copy_jobs = []
    new_hashes = set()
    new_urls = set()
    new_groups = set()

    # Validate everything before writing.
    for image_id, data in CANDIDATES.items():
        print("\nChecking:", image_id)

        src = STAGE / f"{image_id}_preview.jpg"
        dst = DEST / f"{image_id}.jpg"

        if image_id in existing_ids:
            raise ValueError(f"ID already exists: {image_id}")

        if not src.is_file():
            raise FileNotFoundError(src)

        if dst.exists():
            raise FileExistsError(dst)

        sha = digest(src)

        if sha != data["sha"]:
            raise ValueError(f"SHA mismatch: {image_id}")

        if sha in existing_hashes or sha in new_hashes:
            raise ValueError(f"Duplicate hash: {image_id}")

        with Image.open(src) as image:
            image.verify()

        with Image.open(src) as image:
            size = image.size

        if size != data["size"]:
            raise ValueError(f"Resolution mismatch: {image_id}")

        matches = [
            r for r in annotations
            if r["image_id"] == image_id
        ]

        if len(matches) != 1:
            raise ValueError(f"Annotation count mismatch: {image_id}")

        box = matches[0]

        if box["object_class"] != "pothole":
            raise ValueError(f"Wrong object class: {image_id}")

        coords = tuple(
            int(box[k])
            for k in ("x1", "y1", "x2", "y2")
        )

        if coords != data["box"]:
            raise ValueError(f"Box mismatch: {image_id}")

        x1, y1, x2, y2 = coords
        width, height = size

        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid coordinates: {image_id}")

        url = source_url(data["title"])
        group = scene_group(data["title"])

        if url in existing_urls or url in new_urls:
            raise ValueError(f"Duplicate source URL: {image_id}")

        if group in existing_groups or group in new_groups:
            raise ValueError(f"Scene group collision: {image_id}")

        row = {field: "" for field in fields}

        row.update({
            "image_id": image_id,
            "category": "ground_hazard",
            "subtype": "pothole",
            "filename": dst.as_posix(),
            "source_page_url": url,
            "photographer": data["photographer"],
            "license": data["license"],
            "license_url": data["license_url"],
            "scene_group": group,
            "sha256": sha,
            "x1": str(x1),
            "y1": str(y1),
            "x2": str(x2),
            "y2": str(y2),
            "status": "pilot_qualified",
            "review_notes": (
                "V16.66 import; reviewed pothole box; "
                "annotation in annotations/ground_hazard/"
                "v1666_pothole_boxes.csv; "
                "Commons metadata checked; visual review passed"
            )
        })

        new_rows.append(row)
        copy_jobs.append((src, dst))
        new_hashes.add(sha)
        new_urls.add(url)
        new_groups.add(group)

        print("Resolution:", size)
        print("SHA-256: MATCH")
        print("Bounding box:", coords)
        print("Validation: PASS")

    # Create a backup before any dataset changes.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = BACKUPS / f"v1666_pothole_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    backup = backup_dir / "image_manifest_before.csv"
    shutil.copy2(MANIFEST, backup)

    print("\nBackup created:", backup)

    created = []
    manifest_replaced = False

    try:
        DEST.mkdir(parents=True, exist_ok=True)
        FINAL.parent.mkdir(parents=True, exist_ok=True)

        for src, dst in copy_jobs:
            with src.open("rb") as source, dst.open("xb") as target:
                created.append(dst)
                shutil.copyfileobj(source, target)

            if digest(src) != digest(dst):
                raise ValueError(f"Copy verification failed: {dst}")

            print("Imported:", dst.name)

        # Save annotations without overwriting.
        with FINAL.open(
            "x", newline="", encoding="utf-8"
        ) as f:
            created.append(FINAL)
            writer = csv.DictWriter(f, fieldnames=BOX_FIELDS)
            writer.writeheader()
            writer.writerows(annotations)

        fd, temporary = tempfile.mkstemp(
            prefix="v1666_pothole_",
            suffix=".csv",
            dir=MANIFEST.parent
        )
        os.close(fd)
        temp_path = Path(temporary)

        try:
            with temp_path.open(
                "w", newline="", encoding="utf-8-sig"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(original + new_rows)

            if digest(MANIFEST) != digest(backup):
                raise RuntimeError("Manifest changed during import")

            os.replace(temp_path, MANIFEST)
            manifest_replaced = True

        finally:
            if temp_path.exists():
                temp_path.unlink()

        # Verify the completed import.
        new_fields, updated = read_csv(MANIFEST)
        saved_fields, saved_boxes = read_csv(FINAL)

        if new_fields != fields or len(updated) != 56:
            raise ValueError("Post-import manifest validation failed")

        if updated[:54] != original:
            raise ValueError("Original 54 records were modified")

        if updated[54:] != new_rows:
            raise ValueError("Imported records mismatch")

        if saved_fields != BOX_FIELDS or saved_boxes != annotations:
            raise ValueError("Saved annotations mismatch")

        if len({r["image_id"] for r in updated}) != 56:
            raise ValueError("Duplicate image IDs")

        for src, dst in copy_jobs:
            if digest(src) != digest(dst):
                raise ValueError(f"Post-import hash mismatch: {dst}")

        print("\n" + "=" * 60)
        print("V16.66 POTHOLE IMPORT: PASS")
        print("=" * 60)
        print("Manifest records:", len(updated))
        print("Imported images:", len(new_rows))
        print("Imported boxes:", len(saved_boxes))
        print("Original 54 records preserved: YES")
        print("Duplicate image IDs: NONE")
        print("Backup:", backup)

    except Exception:
        print("\nIMPORT FAILED - attempting rollback")

        if manifest_replaced:
            shutil.copy2(backup, MANIFEST)

        for path in reversed(created):
            if path.exists():
                path.unlink()

        print("Rollback attempted.")
        print("Backup remains available:", backup)
        raise


if __name__ == "__main__":
    main()
