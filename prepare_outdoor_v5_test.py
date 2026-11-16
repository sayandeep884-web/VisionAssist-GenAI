from pathlib import Path
import shutil

MANIFEST = Path(
    "datasets/navigation_test_v5/visualizations/"
    "outdoor_candidates.txt"
)

DESTINATION = Path(
    "datasets/navigation_test_v5/images"
)

EXCLUDED = {18, 19, 29, 30}

DESTINATION.mkdir(parents=True, exist_ok=True)

copied = 0

with MANIFEST.open("r", encoding="utf-8") as f:
    for line in f:
        number, source = line.strip().split(",", 1)
        number = int(number)

        if number in EXCLUDED:
            continue

        source_path = Path(source)

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        destination_name = (
            f"outdoor_{number:02d}.jpg"
        )

        shutil.copy2(
            source_path,
            DESTINATION / destination_name
        )

        copied += 1

print("Images copied:", copied)
print("Destination:", DESTINATION)
