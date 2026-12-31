
from pathlib import Path
from collections import defaultdict
import hashlib

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Bone_Fracture_Binary_Classification_deduplicated"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

hashes = defaultdict(list)

print("Checking clean dataset for exact duplicates...\n")

for split in ["train", "val", "test"]:
    for path in (DATASET_DIR / split).rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest].append(path)

duplicate_groups = 0
cross_split_groups = 0

for digest, paths in hashes.items():
    if len(paths) > 1:
        duplicate_groups += 1

        splits = {
            path.relative_to(DATASET_DIR).parts[0]
            for path in paths
        }

        if len(splits) > 1:
            cross_split_groups += 1

print("===== VERIFICATION RESULTS =====")
print("Total unique image contents:", len(hashes))
print("Duplicate groups:", duplicate_groups)
print("Duplicates across splits:", cross_split_groups)

if duplicate_groups == 0:
    print("\nSUCCESS: No exact duplicate images found!")
else:
    print("\nWARNING: Exact duplicates still exist.")
