
from pathlib import Path
from collections import defaultdict
import hashlib
import shutil

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification"
QUARANTINE_DIR = PROJECT_DIR / "results" / "duplicate_quarantine"

QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

hashes = defaultdict(list)
extensions = {".jpg", ".jpeg", ".png", ".bmp"}

# Find all exact duplicate images
for split in ["train", "val", "test"]:
    for path in (DATASET_DIR / split).rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()

            hashes[digest].append(path)

moved_count = 0

for paths in hashes.values():
    if len(paths) <= 1:
        continue

    # Keep one copy, preferring train, then val, then test
    paths.sort(key=lambda p: ["train", "val", "test"].index(
        p.relative_to(DATASET_DIR).parts[0]
    ))

    # Keep the first image; move all other exact copies
    for duplicate_path in paths[1:]:
        relative_path = duplicate_path.relative_to(DATASET_DIR)
        destination = QUARANTINE_DIR / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)

        shutil.move(str(duplicate_path), str(destination))
        moved_count += 1

print("===== CLEANUP COMPLETE =====")
print("Unique images retained:", len(hashes))
print("Duplicate copies moved:", moved_count)
print("Quarantine folder:", QUARANTINE_DIR)
