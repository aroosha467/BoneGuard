
from pathlib import Path
from PIL import Image, ImageFile
import shutil

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification"
BACKUP_DIR = PROJECT_DIR / "results" / "image_backups"

damaged_names = {
    "IMG0004134.jpg",
    "IMG0004143.jpg",
    "IMG0004148.jpg",
    "IMG0004149.jpg",
    "IMG0004308.jpg",
    "IMG0004347.jpg",
}

ImageFile.LOAD_TRUNCATED_IMAGES = True

repaired = 0
failed = 0

for split in ["train", "val", "test"]:
    for image_path in (DATASET_DIR / split).rglob("*"):
        if image_path.name not in damaged_names:
            continue

        try:
            with Image.open(image_path) as img:
                img.load()
                repaired_image = img.convert("RGB")

            relative_path = image_path.relative_to(DATASET_DIR)
            backup_path = BACKUP_DIR / relative_path
            backup_path.parent.mkdir(parents=True, exist_ok=True)

            if not backup_path.exists():
                shutil.copy2(image_path, backup_path)

            temp_path = image_path.with_name(image_path.stem + "_fixed.jpg")
            repaired_image.save(temp_path, format="JPEG", quality=95)
            temp_path.replace(image_path)

            repaired += 1
            print("Repaired:", relative_path)

        except Exception as error:
            failed += 1
            print("Failed:", image_path, error)

print("\nREPAIR COMPLETED")
print("Repaired files:", repaired)
print("Failed files:", failed)
print("Backups saved in:", BACKUP_DIR)
