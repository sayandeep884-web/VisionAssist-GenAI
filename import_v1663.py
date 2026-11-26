from pathlib import Path
from collections import Counter
from datetime import datetime
import csv
import hashlib
import shutil
import sys

# ============================================================
# VISIONASSIST V16.63 - CONTROLLED DATASET IMPORT
# ============================================================

ROOT = Path(__file__).resolve().parent

BASE = ROOT / "datasets/v1355_hazard_collection"
STAGING = BASE / "staging"

BATCH = (
    STAGING
    / "downloads/raised_object/batch_v1657"
)

MANIFEST = BASE / "image_manifest.csv"

BOXES_SOURCE = (
    STAGING
    / "annotations_pending_review/raised_object/v1659_boxes.csv"
)

BOXES_DEST = (
    BASE
    / "annotations/raised_object/v1663_boxes.csv"
)

CANDIDATES = BATCH / "candidate_report.csv"

LICENSES = BATCH / "v1662_license_verification.csv"

IDS = {
    "BL026": "bollard",
    "TC026": "traffic_cone",
    "TC027": "traffic_cone",
    "BC026": "bicycle",
}

EXPECTED_BOXES = {
    "BL026": 2,
    "TC026": 2,
    "TC027": 1,
    "BC026": 1,
}


# ============================================================
# CSV UTILITIES
# ============================================================

def read_csv(path):
    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)

        return (
            list(reader.fieldnames or []),
            list(reader)
        )


def write_csv(path, fields, rows):
    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# SHA-256 VERIFICATION
# ============================================================

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


# ============================================================
# MAIN IMPORT FUNCTION
# ============================================================

def main():

    print("=" * 60)
    print("VISIONASSIST V16.63 CONTROLLED IMPORT")
    print("=" * 60)

    # --------------------------------------------------------
    # STEP 1: READ EXISTING DATA
    # --------------------------------------------------------

    fields, existing = read_csv(MANIFEST)

    box_fields, all_boxes = read_csv(
        BOXES_SOURCE
    )

    _, candidates = read_csv(
        CANDIDATES
    )

    _, licenses = read_csv(
        LICENSES
    )

    require(
        len(existing) == 45,
        "Expected exactly 45 existing manifest rows"
    )

    require(
        len({
            r["image_id"]
            for r in existing
        }) == 45,
        "Duplicate image IDs in existing manifest"
    )

    require(
        set(box_fields) == {
            "image_id",
            "object_class",
            "x1",
            "y1",
            "x2",
            "y2"
        },
        "Unexpected annotation CSV schema"
    )

    candidate_map = {
        r["candidate_id"]: r
        for r in candidates
    }

    license_map = {
        r["candidate_id"]: r
        for r in licenses
    }

    require(
        set(IDS).issubset(candidate_map),
        "Missing candidate metadata"
    )

    require(
        set(IDS).issubset(license_map),
        "Missing license verification metadata"
    )

    # --------------------------------------------------------
    # STEP 2: VALIDATE BOUNDING BOXES
    # --------------------------------------------------------

    selected_boxes = [
        r for r in all_boxes
        if r["image_id"] in IDS
    ]

    counts = Counter(
        r["image_id"]
        for r in selected_boxes
    )

    require(
        dict(counts) == EXPECTED_BOXES,
        f"Unexpected bounding-box counts: {dict(counts)}"
    )

    destinations = {}
    new_rows = []

    # --------------------------------------------------------
    # STEP 3: VALIDATE EACH IMAGE
    # --------------------------------------------------------

    for image_id, subtype in IDS.items():

        print(f"\nChecking {image_id}...")

        require(
            not any(
                r["image_id"] == image_id
                for r in existing
            ),
            f"Duplicate manifest ID: {image_id}"
        )

        candidate = candidate_map[image_id]
        license_row = license_map[image_id]

        require(
            candidate["subtype"] == subtype,
            f"Subtype mismatch: {image_id}"
        )

        require(
            license_row["status"] == "VERIFIED",
            f"License not verified: {image_id}"
        )

        require(
            candidate["license"]
            == license_row["commons_license"],
            f"License mismatch: {image_id}"
        )

        require(
            candidate["photographer"]
            == license_row["commons_artist"],
            f"Photographer mismatch: {image_id}"
        )

        require(
            candidate["source_page_url"]
            == license_row["commons_source_url"],
            f"Source URL mismatch: {image_id}"
        )

        source = BATCH / f"{image_id}.jpg"

        destination = (
            BASE
            / "images/raised_object"
            / subtype
            / f"{image_id}.jpg"
        )

        require(
            source.is_file(),
            f"Missing image: {source}"
        )

        require(
            not destination.exists(),
            f"Destination already exists: {destination}"
        )

        actual_sha = sha256(source)

        require(
            actual_sha.lower()
            == candidate["sha256"].lower(),
            f"SHA-256 mismatch: {image_id}"
        )

        width = int(candidate["width"])
        height = int(candidate["height"])

        image_boxes = [
            r for r in selected_boxes
            if r["image_id"] == image_id
        ]

        for box in image_boxes:

            x1, y1, x2, y2 = (
                int(box[k])
                for k in (
                    "x1",
                    "y1",
                    "x2",
                    "y2"
                )
            )

            require(
                0 <= x1 < x2 <= width
                and 0 <= y1 < y2 <= height,
                f"Invalid bounding box: {image_id}"
            )

            require(
                box["object_class"] == subtype,
                f"Annotation class mismatch: {image_id}"
            )

        primary = image_boxes[0]

        relative_path = (
            destination
            .relative_to(ROOT)
            .as_posix()
        )

        # ----------------------------------------------------
        # CORRECTED SCENE GROUP
        #
        # Matches the V16.54 import convention.
        # Hash Wikimedia file_title, NOT source_page_url.
        # ----------------------------------------------------

        scene_group = (
            "commons_"
            + hashlib.sha256(
                candidate["file_title"].encode("utf-8")
            ).hexdigest()[:16]
        )

        row = {
            "image_id": image_id,
            "category": "raised_object",
            "subtype": subtype,
            "filename": relative_path,
            "source_page_url": candidate["source_page_url"],
            "photographer": candidate["photographer"],
            "license": candidate["license"],
            "license_url": candidate["license_url"],
            "scene_group": scene_group,
            "sha256": actual_sha,
            "x1": primary["x1"],
            "y1": primary["y1"],
            "x2": primary["x2"],
            "y2": primary["y2"],
            "status": "pilot_qualified",
            "review_notes": (
                f"V16.63 import; {len(image_boxes)} box(es); "
                "all boxes in "
                "annotations/raised_object/v1663_boxes.csv; "
                "Wikimedia metadata verified"
            ),
        }

        require(
            set(row) == set(fields),
            "Manifest schema mismatch"
        )

        new_rows.append(row)

        destinations[image_id] = (
            source,
            destination
        )

        print("SHA-256: MATCH")
        print("Metadata: VERIFIED")
        print("Bounding boxes:", len(image_boxes))
        print("Scene group:", scene_group)

    # --------------------------------------------------------
    # STEP 4: DUPLICATE HASH CHECK
    # --------------------------------------------------------

    require(
        not BOXES_DEST.exists(),
        "V16.63 annotation destination already exists"
    )

    existing_hashes = {
        r["sha256"].lower()
        for r in existing
        if r.get("sha256")
    }

    for row in new_rows:

        require(
            row["sha256"].lower()
            not in existing_hashes,
            f"Existing image hash duplicated: {row['image_id']}"
        )

    require(
        len({
            r["sha256"]
            for r in new_rows
        }) == 4,
        "Duplicate hashes among new images"
    )

    # --------------------------------------------------------
    # STEP 5: PRE-IMPORT SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PRE-IMPORT VALIDATION: PASS")
    print("=" * 60)

    print("Existing rows:", len(existing))
    print("New images:", len(new_rows))
    print("New boxes:", len(selected_boxes))
    print("Expected final rows:", len(existing) + len(new_rows))

    answer = input(
        "\nType IMPORT to proceed: "
    ).strip()

    if answer != "IMPORT":
        print(
            "\nImport cancelled. No changes made."
        )
        return

    # --------------------------------------------------------
    # STEP 6: CREATE BACKUP
    # --------------------------------------------------------

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_dir = (
        STAGING
        / "backups"
        / f"v1663_{stamp}"
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    manifest_backup = (
        backup_dir
        / "image_manifest_before.csv"
    )

    shutil.copy2(
        MANIFEST,
        manifest_backup
    )

    print("\nBackup created:")
    print(manifest_backup)

    # --------------------------------------------------------
    # STEP 7: CONTROLLED IMPORT
    # --------------------------------------------------------

    created = []

    try:

        for image_id, (
            source,
            destination
        ) in destinations.items():

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Track destination before copying, so even a
            # partially written copy can be removed on failure.
            created.append(destination)

            shutil.copy2(
                source,
                destination
            )

            require(
                sha256(source) == sha256(destination),
                f"Copied image integrity failure: {image_id}"
            )

            print("Imported image:", image_id)

        # Save all six bounding boxes.
        created.append(BOXES_DEST)

        write_csv(
            BOXES_DEST,
            box_fields,
            selected_boxes
        )

        # Prepare updated manifest.
        updated = existing + new_rows

        temp_manifest = MANIFEST.with_name(
            "image_manifest.v1663.tmp"
        )

        try:

            write_csv(
                temp_manifest,
                fields,
                updated
            )

            temp_fields, temp_rows = read_csv(
                temp_manifest
            )

            require(
                temp_fields == fields,
                "Temporary manifest schema mismatch"
            )

            require(
                len(temp_rows) == 49,
                "Temporary manifest count mismatch"
            )

            temp_manifest.replace(
                MANIFEST
            )

        finally:
            temp_manifest.unlink(
                missing_ok=True
            )

        # ----------------------------------------------------
        # STEP 8: POST-IMPORT VERIFICATION
        # ----------------------------------------------------

        final_fields, final_rows = read_csv(
            MANIFEST
        )

        require(
            final_fields == fields,
            "Final manifest schema changed"
        )

        require(
            len(final_rows) == 49,
            "Final manifest count mismatch"
        )

        require(
            final_rows[:45] == existing,
            "Original 45 manifest rows changed"
        )

        require(
            len({
                r["image_id"]
                for r in final_rows
            }) == 49,
            "Duplicate IDs after import"
        )

        _, final_boxes = read_csv(
            BOXES_DEST
        )

        require(
            final_boxes == selected_boxes,
            "Bounding-box verification failed"
        )

        for image_id, (
            source,
            destination
        ) in destinations.items():

            require(
                destination.is_file(),
                f"Missing imported image: {image_id}"
            )

            require(
                sha256(source) == sha256(destination),
                f"Post-import hash mismatch: {image_id}"
            )

        # ----------------------------------------------------
        # SUCCESS
        # ----------------------------------------------------

        print("\n" + "=" * 60)
        print("V16.63 IMPORT: PASS")
        print("=" * 60)

        print("Manifest rows:", len(final_rows))
        print("Imported images:", len(new_rows))
        print("Imported boxes:", len(final_boxes))
        print("Original records preserved: YES")
        print("Duplicate IDs: NONE")
        print("Backup:", manifest_backup)

    except Exception:

        print(
            "\nIMPORT FAILED - attempting rollback"
        )

        shutil.copy2(
            manifest_backup,
            MANIFEST
        )

        for path in reversed(created):
            path.unlink(missing_ok=True)

        raise


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print("\nERROR:", exc)
        sys.exit(1)
