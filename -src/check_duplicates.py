from pathlib import Path
from collections import defaultdict
import hashlib

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

hashes = defaultdict(list)
extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for split in ["train", "val", "test"]:
    split_path = DATASET_DIR / split

    for image_path in split_path.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in extensions:
            class_name = image_path.parent.name

            with open(image_path, "rb") as file:
                image_hash = hashlib.sha256(file.read()).hexdigest()

            hashes[image_hash].append((split, class_name, image_path))

cross_split = []
class_conflicts = []

for image_hash, paths in hashes.items():
    splits = {item[0] for item in paths}
    classes = {item[1] for item in paths}

    if len(splits) > 1:
        cross_split.append(paths)

    if len(classes) > 1:
        class_conflicts.append(paths)

report_path = RESULTS_DIR / "duplicate_report.txt"

with open(report_path, "w", encoding="utf-8") as report:
    report.write(f"Total image files: {sum(len(p) for p in hashes.values())}\n")
    report.write(f"Unique image contents: {len(hashes)}\n")
    report.write(f"Cross-split duplicate groups: {len(cross_split)}\n")
    report.write(f"Different-class duplicate groups: {len(class_conflicts)}\n\n")

    report.write("===== CROSS-SPLIT DUPLICATES =====\n")
    for group in cross_split:
        for split, class_name, path in group:
            report.write(f"{split} | {class_name} | {path}\n")
        report.write("\n")

    report.write("===== DIFFERENT-CLASS DUPLICATES =====\n")
    for group in class_conflicts:
        for split, class_name, path in group:
            report.write(f"{split} | {class_name} | {path}\n")
        report.write("\n")

print("Duplicate report created successfully!")
print("Cross-split duplicate groups:", len(cross_split))
print("Different-class duplicate groups:", len(class_conflicts))
print("Report saved at:", report_path)