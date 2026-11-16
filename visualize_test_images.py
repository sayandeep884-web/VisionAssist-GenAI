import cv2
import math
from pathlib import Path
import matplotlib.pyplot as plt

IMAGE_DIR = Path("datasets/navigation_test_v5/images")

OUTPUT = Path(
    "datasets/navigation_test_v5/visualizations/"
    "rod_contact_sheet.png"
)

images = sorted(IMAGE_DIR.glob("IMG_*.jpg"))

cols = 5
rows = math.ceil(len(images) / cols)

fig, axes = plt.subplots(
    rows,
    cols,
    figsize=(20, 4 * rows)
)

axes = axes.flatten()

for ax, path in zip(axes, images):
    image = cv2.imread(str(path))

    if image is not None:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(image)
    else:
        ax.text(
            0.5, 0.5,
            "Unable to read image",
            ha="center",
            va="center"
        )

    ax.set_title(path.name, fontsize=11)
    ax.axis("off")

for ax in axes[len(images):]:
    ax.axis("off")

plt.tight_layout()

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    OUTPUT,
    dpi=130,
    bbox_inches="tight"
)

plt.close()

print("Images found:", len(images))
print("Contact sheet saved:", OUTPUT)
