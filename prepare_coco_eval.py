import random
import shutil
from pathlib import Path

# Source directories
image_source = Path(r"D:\downlodes\val2017\val2017")
label_source = Path(
    r"D:\downlodes\coco2017labels\coco\labels\val2017"
)

# Destination directories
dataset_root = Path("datasets/coco_eval")
image_dest = dataset_root / "images" / "val"
label_dest = dataset_root / "labels" / "val"

image_dest.mkdir(parents=True, exist_ok=True)
label_dest.mkdir(parents=True, exist_ok=True)

# Reproducible random selection
random.seed(42)

all_images = sorted(image_source.glob("*.jpg"))

if len(all_images) != 5000:
    raise ValueError(f"Expected 5000 images, found {len(all_images)}")

selected_images = random.sample(all_images, 100)

negative_count = 0

for image in selected_images:
    label = label_source / f"{image.stem}.txt"

    shutil.copy2(image, image_dest / image.name)

    destination_label = label_dest / f"{image.stem}.txt"

    if label.exists():
        shutil.copy2(label, destination_label)
    else:
        destination_label.write_text("", encoding="utf-8")
        negative_count += 1

print("Dataset preparation completed!")
print("Images copied:", len(selected_images))
print("Empty labels created:", negative_count)
print("Images folder:", image_dest)
print("Labels folder:", label_dest)
