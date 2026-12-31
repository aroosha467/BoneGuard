
from pathlib import Path
from collections import defaultdict
import hashlib
import random
import shutil

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Bone_Fracture_Binary_Classification"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Bone_Fracture_Binary_Classification_deduplicated"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES = ["fractured", "not fractured"]
SEED = 42

# Stop if source dataset is missing
if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE_DIR}")

# Never overwrite an existing output dataset
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output folder already contains files: {OUTPUT_DIR}"
    )

# Find exact duplicate images
hash_groups = defaultdict(list)

for split in ["train", "val", "test"]:
    split_dir = SOURCE_DIR / split

    for class_name in CLASSES:
        class_dir = split_dir / class_name

        if not class_dir.exists():
            raise FileNotFoundError(f"Missing folder: {class_dir}")

        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in EXTENSIONS:
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                hash_groups[digest].append((image_path, class_name))

# Keep one copy of each unique image
unique_images = []

for digest, group in hash_groups.items():
    group_classes = {class_name for _, class_name in group}

    # Stop if identical files have conflicting labels
    if len(group_classes) != 1:
        raise ValueError(
            f"Same image has different class labels. Hash: {digest}"
        )

    source_path, class_name = group[0]

    unique_images.append({
        "path": source_path,
        "class_name": class_name,
        "hash": digest
    })

# Split each class separately to maintain class balance
random.seed(SEED)

for class_name in CLASSES:
    class_images = [
        item for item in unique_images
        if item["class_name"] == class_name
    ]

    random.shuffle(class_images)

    total = len(class_images)
    train_end = int(total * 0.80)
    val_end = train_end + int(total * 0.10)

    split_groups = {
        "train": class_images[:train_end],
        "val": class_images[train_end:val_end],
        "test": class_images[val_end:]
    }

    for split, images in split_groups.items():
        destination_dir = OUTPUT_DIR / split / class_name
        destination_dir.mkdir(parents=True, exist_ok=True)

        for item in images:
            source_path = item["path"]

            # Use hash in filename to avoid filename collisions
            new_name = f"{item['hash'][:12]}{source_path.suffix.lower()}"
            destination = destination_dir / new_name

            shutil.copy2(source_path, destination)

# Print final dataset counts
print("\n===== CLEAN DATASET CREATED =====")
print("Unique images:", len(unique_images))
print("Duplicate copies excluded:", sum(
    len(group) - 1 for group in hash_groups.values()
))

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()} DATASET")

    total = 0

    for class_name in CLASSES:
        folder = OUTPUT_DIR / split / class_name
        count = sum(
            1 for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        total += count
        print(f"{class_name}: {count} images")

    print("Total images:", total)

print("\nNew dataset location:", OUTPUT_DIR)
print("Original dataset remains unchanged.")
