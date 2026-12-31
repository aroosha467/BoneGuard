
from pathlib import Path
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "results" / "similar_images_report.csv"

df = pd.read_csv(CSV_PATH)

parent = {}

def find(x):
    parent.setdefault(x, x)
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

for _, row in df.iterrows():
    union(row["image_1"], row["image_2"])

groups = defaultdict(list)

for image in parent:
    groups[find(image)].append(Path(image))

# Separate groups by class
for class_name in ["fractured", "not fractured"]:

    class_groups = [
        images for images in groups.values()
        if images and images[0].parent.name == class_name
    ]

    # Show the 3 largest groups of each class
    largest_groups = sorted(
        class_groups,
        key=len,
        reverse=True
    )[:3]

    print(f"\nShowing largest groups: {class_name}")

    for group_number, images in enumerate(largest_groups, 1):

        columns = 5
        rows = (len(images) + columns - 1) // columns

        fig, axes = plt.subplots(
            rows, columns,
            figsize=(15, 3 * rows)
        )

        axes = list(axes.flat) if hasattr(axes, "flat") else [axes]

        for ax, image_path in zip(axes, images):
            image = Image.open(image_path).convert("RGB")
            ax.imshow(image)
            ax.set_title(image_path.name, fontsize=8)
            ax.axis("off")

        for ax in axes[len(images):]:
            ax.axis("off")

        fig.suptitle(
            f"{class_name.upper()} - Group {group_number} "
            f"({len(images)} images)",
            fontsize=14
        )

        plt.tight_layout()
        plt.show()

print("\nGallery complete. No images were changed.")
