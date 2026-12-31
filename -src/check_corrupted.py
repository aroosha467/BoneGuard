
from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification"

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

corrupted = []
checked = 0

for split in ["train", "val", "test"]:
    split_path = DATASET_DIR / split

    for image_path in split_path.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in extensions:
            checked += 1

            try:
                with Image.open(image_path) as img:
                    img.load()
                    img.convert("RGB")

            except Exception as error:
                corrupted.append(image_path)
                print("Problem image:", image_path)
                print("Error:", error)

print("\nFULL IMAGE CHECK COMPLETED")
print("Total checked:", checked)
print("Problem images:", len(corrupted))
