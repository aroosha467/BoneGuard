
from pathlib import Path
from collections import defaultdict
import random
import shutil
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Bone_Fracture_Binary_Classification_deduplicated"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Bone_Fracture_Binary_Classification_grouped"
)

CSV_PATH = PROJECT_DIR / "results" / "similar_images_report.csv"

SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

CLASSES = ["fractured", "not fractured"]
SPLITS = ["train", "val", "test"]


# Safety checks
if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Source dataset not found: {SOURCE_DIR}")

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Similarity report not found: {CSV_PATH}")

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.rglob("*")):
    raise FileExistsError(
        f"Output folder is not empty: {OUTPUT_DIR}\n"
        "Do not delete it automatically. Rename it or choose a new folder."
    )

# Read similarity pairs
df = pd.read_csv(CSV_PATH)

# Union-Find grouping
parent = {}

def find(image):
    parent.setdefault(image, image)

    if parent[image] != image:
        parent[image] = find(parent[image])

    return parent[image]


def union(image1, image2):
    root1 = find(image1)
    root2 = find(image2)

    if root1 != root2:
        parent[root2] = root1


for _, row in df.iterrows():
    union(row["image_1"], row["image_2"])

groups = defaultdict(list)

for image in parent:
    groups[find(image)].append(Path(image))


# Include images not present in the similarity report
all_groups = defaultdict(list)

for root, images in groups.items():
    all_groups[root].extend(images)

for class_name in CLASSES:
    for split in SPLITS:
        folder = SOURCE_DIR / split / class_name

        for image_path in folder.glob("*"):
            if image_path.is_file() and str(image_path) not in parent:
                all_groups[str(image_path)].append(image_path)


# Verify groups do not mix classes
random.seed(SEED)

class_groups = {class_name: [] for class_name in CLASSES}

for images in all_groups.values():
    existing_images = [p for p in images if p.exists()]

    if not existing_images:
        continue

    class_names = {p.parent.name for p in existing_images}

    if len(class_names) != 1:
        raise ValueError(
            f"Mixed-class group found: {existing_images}"
        )

    class_name = next(iter(class_names))

    if class_name not in CLASSES:
        raise ValueError(f"Unknown class: {class_name}")

    class_groups[class_name].append(existing_images)


# Create output folders
for split in SPLITS:
    for class_name in CLASSES:
        (OUTPUT_DIR / split / class_name).mkdir(
            parents=True,
            exist_ok=True
        )


# Split whole groups, not individual images
summary = {}

for class_name, groups_list in class_groups.items():

    random.shuffle(groups_list)

    total_images = sum(len(group) for group in groups_list)

    train_target = round(total_images * TRAIN_RATIO)
    val_target = round(total_images * VAL_RATIO)

    split_groups = {
        "train": [],
        "val": [],
        "test": []
    }

    train_count = 0
    val_count = 0

    for group in groups_list:
        group_size = len(group)

        if train_count < train_target:
            split_name = "train"
            train_count += group_size

        elif val_count < val_target:
            split_name = "val"
            val_count += group_size

        else:
            split_name = "test"

        split_groups[split_name].append(group)

    # Copy files without changing originals
    for split_name, assigned_groups in split_groups.items():

        for group in assigned_groups:
            for source_image in group:
                destination = (
                    OUTPUT_DIR
                    / split_name
                    / class_name
                    / source_image.name
                )

                if destination.exists():
                    raise FileExistsError(
                        f"Filename collision: {destination}"
                    )

                shutil.copy2(source_image, destination)

    summary[class_name] = {
        split: sum(
            len(group) for group in split_groups[split]
        )
        for split in SPLITS
    }


# Final report
print("\n===== GROUPED DATASET CREATED =====")

for class_name in CLASSES:
    print(f"\n{class_name.upper()}")

    for split in SPLITS:
        print(
            f"{split}: {summary[class_name][split]} images"
        )

print("\nOutput location:", OUTPUT_DIR)
print("Original dataset remains unchanged.")
