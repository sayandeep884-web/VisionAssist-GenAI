from pathlib import Path
import random
import math
import cv2
import matplotlib.pyplot as plt

DATASET = Path(
    r"D:\downlodes\outdoor_navigation_dataset"
)

OUTPUT = Path(
    "datasets/navigation_test_v5/visualizations/"
    "outdoor_candidate_sheet.png"
)

test_images = sorted(
    (DATASET / "test/images").glob("*.jpg")
)

valid_images = sorted(
    (DATASET / "valid/images").glob("*.jpg")
)

# Reproducible random selection
random.seed(42)

selected_valid = random.sample(
    valid_images,
    min(25, len(valid_images))
)

selected = test_images + selected_valid

cols = 5
rows = math.ceil(len(selected) / cols)

fig, axes = plt.subplots(
    rows,
    cols,
    figsize=(20, rows * 3.5)
)

axes = axes.flatten()

for index, (ax, path) in enumerate(
    zip(axes, selected), start=1
):
    image = cv2.imread(str(path))

    if image is not None:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )
        ax.imshow(image)

    split = path.parent.parent.name

    ax.set_title(
        f"{index:02d} | {split}",
        fontsize=11
    )

    ax.axis("off")

for ax in axes[len(selected):]:
    ax.axis("off")

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.tight_layout()
plt.savefig(OUTPUT, dpi=130)
plt.close()

print("Test images:", len(test_images))
print("Validation images selected:", len(selected_valid))
print("Total candidates:", len(selected))
print("Contact sheet:", OUTPUT)

# Save selection manifest
manifest = OUTPUT.parent / "outdoor_candidates.txt"

with open(manifest, "w", encoding="utf-8") as f:
    for index, path in enumerate(selected, start=1):
        f.write(f"{index:02d},{path}\n")

print("Selection manifest:", manifest)
