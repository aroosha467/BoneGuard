from pathlib import Path
from collections import defaultdict
from PIL import Image
import imagehash
import csv

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Bone_Fracture_Binary_Classification_deduplicated"
)

REPORT_PATH = PROJECT_DIR / "results" / "similar_images_report.csv"

SPLITS = ["train", "val", "test"]
CLASSES = ["fractured", "not fractured"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Lower threshold = more similar images required
HASH_THRESHOLD = 5

images = []

print("Scanning images and calculating perceptual hashes...")

for split in SPLITS:
    for class_name in CLASSES:
        folder = DATASET_DIR / split / class_name

        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                try:
                    with Image.open(path) as img:
                        image_hash = imagehash.phash(img.convert("RGB"))

                    images.append({
                        "path": path,
                        "split": split,
                        "class": class_name,
                        "hash": image_hash
                    })

                except Exception as error:
                    print("Could not read:", path, error)

# Compare images from different splits
similar_groups = []
checked_pairs = set()

for i in range(len(images)):
    for j in range(i + 1, len(images)):
        first = images[i]
        second = images[j]

        if first["split"] == second["split"]:
            continue

        distance = first["hash"] - second["hash"]

        if distance <= HASH_THRESHOLD:
            pair = (i, j)

            if pair not in checked_pairs:
                checked_pairs.add(pair)

                similar_groups.append({
                    "image_1": str(first["path"]),
                    "split_1": first["split"],
                    "class_1": first["class"],
                    "image_2": str(second["path"]),
                    "split_2": second["split"],
                    "class_2": second["class"],
                    "hash_distance": distance
                })

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_1", "split_1", "class_1",
            "image_2", "split_2", "class_2",
            "hash_distance"
        ]
    )
    writer.writeheader()
    writer.writerows(similar_groups)

print("\n===== SIMILAR IMAGE CHECK COMPLETE =====")
print("Images scanned:", len(images))
print("Potential similar pairs:", len(similar_groups))
print("Report saved at:", REPORT_PATH)
print("No images were deleted or moved.")
