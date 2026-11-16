import csv
from pathlib import Path

CSV_PATH = Path(
    "datasets/navigation_validation/annotations/image_manifest.csv"
)

# Provisional scene-level annotations.
# These must be manually confirmed before evaluation.

SCENE_LABELS = {
    "000000007977.jpg": ("open_pavement", "uncertain"),
    "000000018837.jpg": ("roadside", "uncertain"),
    "000000021839.jpg": ("urban_street", "uncertain"),
    "000000022705.jpg": ("kitchen", "uncertain"),
    "000000025393.jpg": ("night_street", "uncertain"),

    "000000032941.jpg": ("urban_road", "potential_hazard"),
    "000000057244.jpg": ("industrial_equipment", "uncertain"),
    "000000072852.jpg": ("pedestrian_walkway", "potential_hazard"),
    "000000097988.jpg": ("park", "uncertain"),
    "000000098497.jpg": ("building_exterior", "uncertain"),

    "000000127476.jpg": ("tabletop", "no_visible_hazard"),
    "000000148783.jpg": ("animal_enclosure", "uncertain"),
    "000000153797.jpg": ("sports_field", "uncertain"),
    "000000245102.jpg": ("snowy_passage", "potential_hazard"),
    "000000303863.jpg": ("railway_station", "potential_hazard"),

    "000000316404.jpg": ("sports_portrait", "uncertain"),
    "000000322844.jpg": ("outdoor_bench", "uncertain"),
    "000000365745.jpg": ("urban_road", "uncertain"),
    "000000407646.jpg": ("sports_court", "uncertain"),
    "000000441442.jpg": ("equestrian_field", "uncertain"),

    "000000454978.jpg": ("rural_road", "potential_hazard"),
    "000000471869.jpg": ("indoor_object", "no_visible_hazard"),
    "000000521052.jpg": ("urban_road", "uncertain"),
    "000000551350.jpg": ("outdoor_park", "uncertain"),
    "000000571857.jpg": ("open_field", "uncertain"),
}


def main():

    with CSV_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)

    if not fields:
        raise ValueError("Missing CSV headers")

    expected_images = set(SCENE_LABELS)
    actual_images = {row["image"] for row in rows}

    if expected_images != actual_images:
        raise ValueError(
            f"Image mismatch. "
            f"Missing: {expected_images - actual_images}. "
            f"Unexpected: {actual_images - expected_images}"
        )

    if any(row["review_status"] != "unreviewed" for row in rows):
        raise ValueError(
            "Some scenes are already annotated. "
            "Refusing to overwrite them."
        )

    backup = CSV_PATH.with_name(
        "image_manifest.before_scene_annotations.csv"
    )

    if not backup.exists():
        backup.write_bytes(CSV_PATH.read_bytes())

    for row in rows:

        image = row["image"]
        category, hazard_label = SCENE_LABELS[image]

        row["scene_category"] = category
        row["scene_hazard_label"] = hazard_label
        row["review_status"] = "suggested"

    with CSV_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Scene annotations prepared:", len(rows))
    print("Status: suggested")
    print("Backup:", backup)


if __name__ == "__main__":
    main()
