from pathlib import Path
from collections import defaultdict
import hashlib

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification"

hashes = defaultdict(list)
extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for split in ["train", "val", "test"]:
    for path in (DATASET_DIR / split).rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            hashes[digest].append((split, path))

cross_split = [
    paths for paths in hashes.values()
    if len({split for split, path in paths}) > 1
]

print("===== DUPLICATE BREAKDOWN =====")
for split in ["train", "val", "test"]:
    groups = sum(
        1 for paths in cross_split
        if any(item[0] == split for item in paths)
    )
    copies = sum(
        sum(1 for item in paths if item[0] == split)
        for paths in cross_split
    )
    print(f"{split}: {groups} groups, {copies} image copies")

print("Total cross-split groups:", len(cross_split))