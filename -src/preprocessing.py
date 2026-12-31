
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification"

IMAGE_SIZE = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Train folder se ek fractured image lena
image_path = next(
    file for file in (DATASET_DIR / "train" / "fractured").rglob("*")
    if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
)

# Image load aur resize
with Image.open(image_path) as img:
    img = img.convert("RGB")
    img = img.resize(IMAGE_SIZE)
    image_array = np.array(img, dtype=np.float32) / 255.0

print("PREPROCESSING SUCCESSFUL!")
print("Image:", image_path.name)
print("Image shape:", image_array.shape)
print("Minimum pixel value:", image_array.min())
print("Maximum pixel value:", image_array.max())
