
from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification"

# Training dataset se ek image select karna
train_folder = DATASET_DIR / "train"

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = [
    file for file in train_folder.rglob("*")
    if file.is_file() and file.suffix.lower() in image_extensions
]

if not images:
    print("No images found!")
else:
    image_path = images[0]

    try:
        with Image.open(image_path) as img:
            print("IMAGE LOADED SUCCESSFULLY!")
            print("Image name:", image_path.name)
            print("Image format:", img.format)
            print("Image size:", img.size)
            print("Image mode:", img.mode)

    except Exception as error:
        print("Image loading failed:", error)
