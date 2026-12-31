
from pathlib import Path
from collections import defaultdict
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_DIR / "dataset" / "Bone_Fracture_Binary_Classification_deduplicated"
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
    union(row["image_1"], row["image_2"])

groups = defaultdict(list)

for image in parent:
    groups[find(image)].append(Path(image))

print("===== GROUP PREVIEW =====")
print("Similar groups:", len(groups))

for class_name in ["fractured", "not fractured"]:
    class_groups = [
        images for images in groups.values()
        if images and images[0].parent.name == class_name
    ]

    print(f"\n{class_name.upper()}")
    print("Groups:", len(class_groups))
    print("Images in groups:", sum(map(len, class_groups)))

    largest = sorted(class_groups, key=len, reverse=True)[:5]

    print("Five largest group sizes:", [len(g) for g in largest])

print("\nNo files were moved, copied, or deleted.")
