import csv
import hashlib
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from PIL import Image

# ============================================================
# VISIONASSIST V16.66 - CONTROLLED SUITCASE IMPORT
# ============================================================

BASE = Path("datasets/v1355_hazard_collection")
STAGE = BASE / "staging/downloads/v1666"

MANIFEST = BASE / "image_manifest.csv"

PENDING_BOXES = BASE / (
    "staging/annotations_pending_review/"
    "raised_object/v1666_suitcase_boxes.csv"
)

FINAL_BOXES = BASE / (
    "annotations/raised_object/v1666_suitcase_boxes.csv"
)

DEST_DIR = BASE / "images/raised_object/suitcase"

BACKUP_ROOT = BASE / "staging/backups"

BOX_FIELDS = [
    "image_id", "object_class", "x1", "y1", "x2", "y2"
]

CANDIDATES = {
    "SC027": {
        "title": (
            "Traveler Walking Along a Midtown Manhattan "
            "Sidewalk Past French and American Flags, "
            "New York City.jpg"
        ),
        "photographer": "Wiki.cullin",
        "license": "CC0",
        "license_url": (
            "http://creativecommons.org/"
            "publicdomain/zero/1.0/deed.en"
        ),
        "size": (1280, 1707),
        "sha256": (
            "e62605987a2c6573d3efd6ee8d7ccf5b851"
            "f024486c4eeefca51d6fdfddbdd0b"
        ),
        "box": (176, 1201, 484, 1679),
    },

    "SC028": {
        "title": (
            "Woman with a trolley walking away from the "
            "camera on a snowy walkway, Promenadeplatz, "
            "Munich, Germany julesvernex2.jpg"
        ),
        "photographer": "Jules Verne Times Two",
        "license": "CC BY-SA 4.0",
        "license_url": (
            "https://creativecommons.org/licenses/"
            "by-sa/4.0"
        ),
        "size": (1280, 1808),
        "sha256": (
            "4d49c7c1fd1917bc86af59746a4d713717"
            "bb97d37479818ce0bb047605b82cc1"
        ),
        "box": (629, 1115, 717, 1196),
    },

    "SC029": {
        "title": (
            "A man walking in the street in the night "
            "holding a suitcase.jpg"
        ),
        "photographer": "Nenad Stojkovic",
        "license": "CC BY 2.0",
        "license_url": (
            "https://creativecommons.org/licenses/by/2.0"
        ),
        "size": (1280, 855),
        "sha256": (
            "60e7fe370dd1ecdace0bcb36c7846e01df"
            "b723a2ea47457498c5d6c0455bdee2"
        ),
        "box": (686, 650, 753, 833),
    },
}


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def scene_group(title):
    digest = hashlib.sha256(
        title.encode("utf-8")
    ).hexdigest()[:16]

    return "commons_" + digest


def source_url(title):
    from urllib.parse import quote

    return (
        "https://commons.wikimedia.org/wiki/File:"
        + quote(title.replace(" ", "_"), safe="()_,")
    )


def write_csv(path, fields, rows):
    with path.open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def main():

    print("=" * 60)
    print("VISIONASSIST V16.66 SUITCASE CONTROLLED IMPORT")
    print("=" * 60)

    # --------------------------------------------------------
    # STEP 1: Validate existing manifest
    # --------------------------------------------------------

    fields, original = read_csv(MANIFEST)
    box_fields, annotations = read_csv(PENDING_BOXES)

    required = {
        "image_id", "category", "subtype", "filename",
        "source_page_url", "photographer", "license",
        "license_url", "scene_group", "sha256",
        "x1", "y1", "x2", "y2",
        "status", "review_notes"
    }

    if not fields or not required.issubset(fields):
        raise ValueError("Unexpected manifest schema")

    if len(original) != 51:
        raise ValueError(
            f"Expected 51 records, found {len(original)}"
        )

    if box_fields != BOX_FIELDS:
        raise ValueError("Unexpected annotation schema")

    if len(annotations) != 3:
        raise ValueError("Expected exactly 3 annotations")

    if {
        row["image_id"] for row in annotations
    } != set(CANDIDATES):
        raise ValueError("Annotation IDs do not match")

    if FINAL_BOXES.exists():
        raise FileExistsError(
            f"Final annotation CSV already exists: {FINAL_BOXES}"
        )

    existing_ids = {
        row["image_id"] for row in original
    }

    if len(existing_ids) != len(original):
        raise ValueError("Duplicate existing image IDs")

    existing_hashes = {
        row["sha256"].strip().lower()
        for row in original
        if row["sha256"].strip()
    }

    existing_urls = {
        row["source_page_url"].strip()
        for row in original
        if row["source_page_url"].strip()
    }

    existing_groups = {
        row["scene_group"].strip()
        for row in original
        if row["scene_group"].strip()
    }

    new_rows = []
    new_hashes = set()
    new_groups = set()
    new_urls = set()
    copy_jobs = []

    # --------------------------------------------------------
    # STEP 2: Validate all suitcase candidates
    # --------------------------------------------------------

    for image_id, data in CANDIDATES.items():

        print("\nChecking:", image_id)

        source = STAGE / f"{image_id}_preview.jpg"
        destination = DEST_DIR / f"{image_id}.jpg"

        if image_id in existing_ids:
            raise ValueError(f"ID already exists: {image_id}")

        if not source.is_file():
            raise FileNotFoundError(source)

        if destination.exists():
            raise FileExistsError(destination)

        digest = sha256(source)

        if digest != data["sha256"]:
            raise ValueError(f"SHA mismatch: {image_id}")

        if digest in existing_hashes or digest in new_hashes:
            raise ValueError(f"Duplicate hash: {image_id}")

        with Image.open(source) as image:
            image.verify()

        with Image.open(source) as image:
            width, height = image.size

        if (width, height) != data["size"]:
            raise ValueError(
                f"Resolution mismatch: {image_id}"
            )

        matching = [
            row for row in annotations
            if row["image_id"] == image_id
        ]

        if len(matching) != 1:
            raise ValueError(
                f"Annotation count mismatch: {image_id}"
            )

        annotation = matching[0]

        if annotation["object_class"] != "suitcase":
            raise ValueError(
                f"Incorrect object class: {image_id}"
            )

        coords = tuple(
            int(annotation[key])
            for key in ("x1", "y1", "x2", "y2")
        )

        if coords != data["box"]:
            raise ValueError(
                f"Bounding box mismatch: {image_id}"
            )

        x1, y1, x2, y2 = coords

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            raise ValueError(
                f"Invalid bounding box: {image_id}"
            )

        group = scene_group(data["title"])
        url = source_url(data["title"])

        if group in existing_groups or group in new_groups:
            raise ValueError(
                f"Scene group collision: {image_id}"
            )

        if url in existing_urls or url in new_urls:
            raise ValueError(
                f"Duplicate source URL: {image_id}"
            )

        row = {field: "" for field in fields}

        row.update({
            "image_id": image_id,
            "category": "raised_object",
            "subtype": "suitcase",
            "filename": destination.as_posix(),
            "source_page_url": url,
            "photographer": data["photographer"],
            "license": data["license"],
            "license_url": data["license_url"],
            "scene_group": group,
            "sha256": digest,
            "x1": str(x1),
            "y1": str(y1),
            "x2": str(x2),
            "y2": str(y2),
            "status": "pilot_qualified",
            "review_notes": (
                "V16.66 import; 1 reviewed suitcase box; "
                "annotation in annotations/raised_object/"
                "v1666_suitcase_boxes.csv; "
                "Wikimedia metadata checked; "
                "visual review passed"
            )
        })

        new_rows.append(row)
        new_hashes.add(digest)
        new_groups.add(group)
        new_urls.add(url)
        copy_jobs.append((source, destination))

        print("Resolution:", width, "x", height)
        print("SHA-256: MATCH")
        print("Bounding box:", coords)
        print("Scene group:", group)
        print("Validation: PASS")

    print("\nPRE-IMPORT VALIDATION: PASS")
    print("Existing records:", len(original))
    print("New images:", len(new_rows))
    print("Expected records:", 54)

    # --------------------------------------------------------
    # STEP 3: Create timestamped backup
    # --------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_dir = BACKUP_ROOT / f"v1666_suitcase_{timestamp}"

    backup_dir.mkdir(
        parents=True, exist_ok=False
    )

    backup = backup_dir / "image_manifest_before.csv"

    shutil.copy2(MANIFEST, backup)

    print("\nBackup created:", backup)

    created_files = []
    manifest_replaced = False

    try:

        # ----------------------------------------------------
        # STEP 4: Copy images without overwriting
        # ----------------------------------------------------

        DEST_DIR.mkdir(
            parents=True, exist_ok=True
        )

        for source, destination in copy_jobs:

            with source.open("rb") as src, \
                 destination.open("xb") as dst:

                created_files.append(destination)
                shutil.copyfileobj(src, dst)

            if sha256(source) != sha256(destination):
                raise ValueError(
                    f"Copy verification failed: {destination}"
                )

            print("Imported:", destination.name)

        # ----------------------------------------------------
        # STEP 5: Save reviewed annotations
        # ----------------------------------------------------

        FINAL_BOXES.parent.mkdir(
            parents=True, exist_ok=True
        )

        # Track before writing so partial files are removable.
        created_files.append(FINAL_BOXES)

        write_csv(
            FINAL_BOXES,
            BOX_FIELDS,
            annotations
        )

        # ----------------------------------------------------
        # STEP 6: Atomically replace manifest
        # ----------------------------------------------------

        fd, temp_name = tempfile.mkstemp(
            prefix="v1666_suitcase_",
            suffix=".csv",
            dir=MANIFEST.parent
        )

        os.close(fd)
        temp_path = Path(temp_name)

        try:
            with temp_path.open(
                "w", newline="", encoding="utf-8-sig"
            ) as file:

                writer = csv.DictWriter(
                    file, fieldnames=fields
                )

                writer.writeheader()
                writer.writerows(original + new_rows)

            # Ensure manifest hasn't changed since preflight.
            if sha256(MANIFEST) != sha256(backup):
                raise RuntimeError(
                    "Manifest changed during import"
                )

            os.replace(temp_path, MANIFEST)
            manifest_replaced = True

        finally:
            if temp_path.exists():
                temp_path.unlink()

        # ----------------------------------------------------
        # STEP 7: Post-import verification
        # ----------------------------------------------------

        verified_fields, updated = read_csv(MANIFEST)
        saved_fields, saved_boxes = read_csv(FINAL_BOXES)

        if verified_fields != fields:
            raise ValueError("Manifest schema changed")

        if len(updated) != 54:
            raise ValueError("Expected 54 manifest records")

        if updated[:51] != original:
            raise ValueError("Original records modified")

        if updated[51:] != new_rows:
            raise ValueError("New records mismatch")

        if saved_fields != BOX_FIELDS:
            raise ValueError("Annotation schema changed")

        if saved_boxes != annotations:
            raise ValueError("Saved annotations mismatch")

        if len({
            row["image_id"] for row in updated
        }) != 54:
            raise ValueError("Duplicate IDs after import")

        for source, destination in copy_jobs:
            if sha256(source) != sha256(destination):
                raise ValueError(
                    f"Post-import hash mismatch: {destination}"
                )

        print("\n" + "=" * 60)
        print("V16.66 SUITCASE IMPORT: PASS")
        print("=" * 60)

        print("Manifest records:", len(updated))
        print("Imported images:", len(new_rows))
        print("Imported boxes:", len(saved_boxes))
        print("Original 51 records preserved: YES")
        print("Duplicate image IDs: NONE")
        print("Backup:", backup)

    except Exception:

        print("\nIMPORT FAILED - attempting rollback")

        if manifest_replaced:
            shutil.copy2(backup, MANIFEST)

        for path in reversed(created_files):
            if path.exists():
                path.unlink()

        print("Rollback attempted.")
        print("Backup remains available:", backup)

        raise


if __name__ == "__main__":
    main()