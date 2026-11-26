import csv
import hashlib
import os
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path("datasets/v1355_hazard_collection")
BATCH = ROOT / "staging/downloads/raised_object/batch_v1640"
ANN_SOURCE = ROOT / "staging/annotations_pending_review/raised_object/v1643_boxes.csv"
REPORT = BATCH / "candidate_report.csv"
VERIFY = BATCH / "v1652_license_verification.csv"
MANIFEST = ROOT / "image_manifest.csv"

ANN_DEST = ROOT / "annotations/raised_object/v1654_boxes.csv"
BACKUP_DIR = ROOT / "staging/backups/v1654"

IDS = [
    "BL021", "BL022", "BL024", "BL025",
    "TC024", "TC025", "BC023"
]

SUBTYPES = {
    "BL": "bollard",
    "TC": "traffic_cone",
    "BC": "bicycle"
}

FIELDS = [
    "image_id", "category", "subtype", "filename",
    "source_page_url", "photographer", "license",
    "license_url", "scene_group", "sha256",
    "x1", "y1", "x2", "y2", "status", "review_notes"
]

BOX_FIELDS = [
    "image_id", "object_class",
    "x1", "y1", "x2", "y2"
]

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def atomic_csv(path, fields, rows):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="",
            dir=path.parent, suffix=".tmp", delete=False
        ) as f:
            temp = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def main():
    print("\nVISIONASSIST V16.54 CONTROLLED IMPORT")
    print("=" * 65)

    mf_fields, old_rows = read_csv(MANIFEST)
    _, candidates = read_csv(REPORT)
    _, verification = read_csv(VERIFY)
    _, annotations = read_csv(ANN_SOURCE)

    require(mf_fields == FIELDS, "Manifest schema mismatch")
    require(len(old_rows) == 38, "Expected 38 existing records")

    candidate_map = {r["candidate_id"]: r for r in candidates}
    verify_map = {r["candidate_id"]: r for r in verification}

    require(len(candidate_map) == len(candidates),
            "Duplicate candidate IDs in report")
    require(len(verify_map) == len(verification),
            "Duplicate verification IDs")

    groups = defaultdict(list)
    for row in annotations:
        groups[row["image_id"]].append(row)

    existing_ids = {r["image_id"] for r in old_rows}
    existing_hashes = {
        r["sha256"].lower()
        for r in old_rows if r.get("sha256")
    }

    require(len(existing_ids) == len(old_rows),
            "Existing manifest has duplicate IDs")

    require(not ANN_DEST.exists(),
            "Destination annotation CSV already exists")

    new_rows = []
    new_boxes = []
    copies = []
    batch_hashes = set()

    print("\nPreflight checks:")

    for image_id in IDS:
        require(image_id not in existing_ids,
                f"{image_id} already imported")

        require(image_id in candidate_map,
                f"{image_id} missing from candidate report")

        require(
            verify_map.get(image_id, {}).get("status") == "VERIFIED",
            f"{image_id} source metadata not verified"
        )

        candidate = candidate_map[image_id]
        prefix = image_id[:2]
        subtype = SUBTYPES[prefix]

        require(candidate["subtype"] == subtype,
                f"{image_id} subtype mismatch")

        for field in ("source_page_url", "photographer",
                      "license", "license_url", "file_title"):
            require(candidate.get(field, "").strip(),
                    f"{image_id} missing {field}")

        src = BATCH / (image_id + ".jpg")
        require(src.is_file(),
                f"Missing source image: {src}")

        dst = (
            ROOT / "images" / "raised_object" /
            subtype / (image_id + ".jpg")
        )

        require(not dst.exists(),
                f"Destination already exists: {dst}")

        with Image.open(src) as im:
            im.verify()

        with Image.open(src) as im:
            width, height = im.size

        sha = digest(src)

        require(sha not in existing_hashes,
                f"{image_id} duplicates existing dataset hash")

        require(sha not in batch_hashes,
                f"{image_id} duplicates another candidate")

        reported_sha = candidate.get("sha256", "").strip()
        require(
            not reported_sha or sha == reported_sha.lower(),
            f"{image_id} source SHA mismatch"
        )

        batch_hashes.add(sha)

        boxes = groups.get(image_id, [])
        require(boxes, f"{image_id} has no annotations")

        for b in boxes:
            require(
                b.get("object_class", "").strip() == subtype,
                f"{image_id} annotation class mismatch"
            )

            coords = [
                float(b[k])
                for k in ("x1", "y1", "x2", "y2")
            ]

            x1, y1, x2, y2 = coords

            require(
                0 <= x1 < x2 <= width and
                0 <= y1 < y2 <= height,
                f"{image_id} invalid bounding box"
            )

            new_boxes.append({
                k: b[k] for k in BOX_FIELDS
            })

        first = boxes[0]

        new_rows.append({
            "image_id": image_id,
            "category": "raised_object",
            "subtype": subtype,
            "filename": dst.as_posix(),
            "source_page_url": candidate["source_page_url"],
            "photographer": candidate["photographer"],
            "license": candidate["license"],
            "license_url": candidate["license_url"],
            "scene_group": "commons_" + hashlib.sha256(
                candidate["file_title"].encode("utf-8")
            ).hexdigest()[:16],
            "sha256": sha,
            "x1": first["x1"],
            "y1": first["y1"],
            "x2": first["x2"],
            "y2": first["y2"],
            "status": "pilot_qualified",
            "review_notes": (
                f"V16.54 import; {len(boxes)} box(es); "
                "all boxes in annotations/raised_object/"
                "v1654_boxes.csv; Wikimedia metadata verified"
            )
        })

        copies.append((src, dst))

        print(f"{image_id}: PASS | {len(boxes)} box(es)")

    require(len(new_rows) == 7, "Incorrect image count")
    require(len(new_boxes) == 8, "Incorrect box count")

    # Verify source image IDs and destination paths are unique.
    require(
        len({r["filename"] for r in new_rows}) == 7,
        "Duplicate destination paths"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    backup = BACKUP_DIR / f"manifest_before_{timestamp}.csv"

    shutil.copy2(MANIFEST, backup)
    require(digest(backup) == digest(MANIFEST),
            "Manifest backup verification failed")

    created_files = []

    try:
        # Stage all new images before updating the manifest.
        for src, dst in copies:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            created_files.append(dst)

            require(digest(src) == digest(dst),
                    f"Copied image hash mismatch: {dst}")

        ANN_DEST.parent.mkdir(parents=True, exist_ok=True)
        write_csv(ANN_DEST, BOX_FIELDS, new_boxes)
        created_files.append(ANN_DEST)

        _, checked_boxes = read_csv(ANN_DEST)
        require(len(checked_boxes) == 8,
                "Annotation write verification failed")

        # Publish the updated manifest last.
        atomic_csv(
            MANIFEST,
            FIELDS,
            old_rows + new_rows
        )

        fields_after, rows_after = read_csv(MANIFEST)

        require(fields_after == FIELDS,
                "Post-import schema mismatch")
        require(len(rows_after) == 45,
                "Post-import count mismatch")
        require(rows_after[:38] == old_rows,
                "Existing records changed")

        for row in new_rows:
            require(
                any(r == row for r in rows_after),
                f"Missing imported record: {row['image_id']}"
            )

        print("\n" + "=" * 65)
        print("V16.54 IMPORT SUCCESSFUL")
        print("Previous images:", len(old_rows))
        print("Imported images:", len(new_rows))
        print("Total images:", len(rows_after))
        print("Imported bounding boxes:", len(new_boxes))
        print("Held bicycle images: BC022, BC024, BC025")
        print("Manifest backup:", backup)
        print("Annotation file:", ANN_DEST)
        print("Existing 38 records preserved: YES")

    except Exception:
        print("\nImport failed. Restoring original manifest.")

        shutil.copy2(backup, MANIFEST)

        for path in reversed(created_files):
            if path.exists():
                path.unlink()

        print("Rollback completed for tracked import files.")
        raise

if __name__ == "__main__":
    main()
