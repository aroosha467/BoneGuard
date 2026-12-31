
from pathlib import Path

# Dataset ka path
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification"

splits = ["train", "val", "test"]
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("BONEGUARD DATASET CHECK")
print("=" * 40)

for split in splits:
    split_path = DATASET_DIR / split

    print(f"\n{split.upper()} DATASET")

    if not split_path.exists():
        print("Folder not found!")
        continue

    total_images = 0

    for class_folder in sorted(split_path.iterdir()):
        if class_folder.is_dir():
            images = [
                file for file in class_folder.rglob("*")
                if file.is_file() and file.suffix.lower() in image_extensions
            ]

            print(f"{class_folder.name}: {len(images)} images")
            total_images += len(images)

    print(f"Total images: {total_images}")

print("\nDataset check completed!")
