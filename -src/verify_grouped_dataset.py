
from pathlib import Path
from collections import defaultdict
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "dataset"
    / "Bone_Fracture_Binary_Classification_grouped"
)

CSV_PATH = PROJECT_DIR / "results" / "similar_images_report.csv"

df = pd.read_csv(CSV_PATH)

parent = {}

def find(x):
    parent.setdefault(x, x)
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

for _, row in df.iterrows():
    union(Path(row["image_1"]).name, Path(row["image_2"]).name)

groups = defaultdict(list)

for image in parent:
    groups[find(image)].append(image)

leakage_groups = 0

for images in groups.values():
    locations = set()

    for split in ["train", "val", "test"]:
        for class_name in ["fractured", "not fractured"]:
            folder = DATASET_DIR / split / class_name

            if any((folder / name).exists() for name in images):
                locations.add(split)

    if len(locations) > 1:
        leakage_groups += 1

print("\n===== FINAL DATASET VERIFICATION =====")

total = 0

for split in ["train", "val", "test"]:
    for class_name in ["fractured", "not fractured"]:
        folder = DATASET_DIR / split / class_name
        count = sum(1 for p in folder.iterdir() if p.is_file())
        total += count
        print(f"{split} | {class_name}: {count}")

print("Total images:", total)
print("Similar groups crossing splits:", leakage_groups)

if leakage_groups == 0 and total == 3888:
    print("\nSUCCESS: Grouped dataset verification passed!")
else:
    print("\nWARNING: Verification needs attention.")
