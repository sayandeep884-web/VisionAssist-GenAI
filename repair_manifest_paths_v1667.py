import csv
import hashlib
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

BASE = Path("datasets/v1355_hazard_collection")
MANIFEST = BASE / "image_manifest.csv"
BACKUPS = BASE / "staging/backups"

CORRECTIONS = {
    "BP021": "images/broken_pavement/BP021.jpg",
    "BP022": "images/broken_pavement/BP022.jpg",
    "BP023": "images/broken_pavement/BP023.jpg",
    "BP024": "images/broken_pavement/BP024.jpg",
    "BP025": "images/broken_pavement/BP025.jpg",
    "OD021": "images/ground_hazard/open_drain/OD021.jpeg",
    "OD023": "images/ground_hazard/open_drain/OD023.jpg",
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_manifest(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)

def main():
    print("=" * 65)
    print("V16.67 CONTROLLED MANIFEST PATH REPAIR")
    print("=" * 65)

    fields, original = read_manifest(MANIFEST)

    if len(original) != 56:
        raise ValueError("Expected exactly 56 records")

    if not fields or "filename" not in fields:
        raise ValueError("Missing filename column")

    ids = [r["image_id"] for r in original]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image IDs")

    if not set(CORRECTIONS).issubset(ids):
        raise ValueError("One or more target IDs are missing")

    updated = [row.copy() for row in original]

    print("\nPre-repair verification:")

    for row in updated:
        image_id = row["image_id"]

        if image_id not in CORRECTIONS:
            continue

        old_path = row["filename"]
        new_path = BASE / CORRECTIONS[image_id]

        if Path(old_path).is_file():
            raise ValueError(
                f"{image_id}: original path already works"
            )

        if not new_path.is_file():
            raise FileNotFoundError(new_path)

        actual_hash = sha256(new_path)
        expected_hash = row["sha256"].strip().lower()

        if actual_hash != expected_hash:
            raise ValueError(
                f"{image_id}: SHA-256 mismatch"
            )

        row["filename"] = new_path.as_posix()

        print(
            f"{image_id}: {old_path} -> "
            f"{row['filename']} PASS"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_dir = (
        BACKUPS / f"v1667_path_repair_{timestamp}"
    )

    backup_dir.mkdir(parents=True, exist_ok=False)

    backup = backup_dir / "image_manifest_before.csv"
    shutil.copy2(MANIFEST, backup)

    print("\nBackup:", backup)

    temp_path = None
    replaced = False

    try:
        fd, temp_name = tempfile.mkstemp(
            prefix="v1667_manifest_",
            suffix=".csv",
            dir=MANIFEST.parent
        )
        os.close(fd)
        temp_path = Path(temp_name)

        with temp_path.open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fields
            )
            writer.writeheader()
            writer.writerows(updated)

        if sha256(MANIFEST) != sha256(backup):
            raise RuntimeError(
                "Manifest changed during repair"
            )

        os.replace(temp_path, MANIFEST)
        replaced = True

        new_fields, verified = read_manifest(MANIFEST)

        if new_fields != fields:
            raise ValueError("Manifest schema changed")

        if len(verified) != 56:
            raise ValueError("Record count changed")

        for before, after in zip(original, verified):
            image_id = before["image_id"]

            if before["image_id"] != after["image_id"]:
                raise ValueError("Record order changed")

            expected = before.copy()

            if image_id in CORRECTIONS:
                expected["filename"] = (
                    BASE / CORRECTIONS[image_id]
                ).as_posix()

            if after != expected:
                raise ValueError(
                    f"Unexpected change: {image_id}"
                )

        print("\n" + "=" * 65)
        print("V16.67 MANIFEST PATH REPAIR: PASS")
        print("=" * 65)
        print("Manifest records:", len(verified))
        print("Paths corrected:", len(CORRECTIONS))
        print("Other fields preserved: YES")
        print("Backup:", backup)

    except Exception:
        if replaced:
            shutil.copy2(backup, MANIFEST)
            print("Rollback attempted from backup.")
        raise

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

if __name__ == "__main__":
    main()

