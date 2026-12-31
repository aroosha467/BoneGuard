
import pandas as pd
from collections import defaultdict, Counter

CSV_PATH = "results/similar_images_report.csv"

df = pd.read_csv(CSV_PATH)

# Each image starts as its own group
parent = {}

def find(x):
    parent.setdefault(x, x)

    if parent[x] != x:
        parent[x] = find(parent[x])

    return parent[x]

def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[root_b] = root_a


# Join images that appear in a similar-image pair
for _, row in df.iterrows():
    union(row["image_1"], row["image_2"])


# Collect connected groups
groups = defaultdict(list)

for image in parent:
    groups[find(image)].append(image)


# Store information about each image
image_info = {}

for _, row in df.iterrows():
    image_info[row["image_1"]] = {
        "split": row["split_1"],
        "class": row["class_1"]
    }

    image_info[row["image_2"]] = {
        "split": row["split_2"],
        "class": row["class_2"]
    }


# Analyze groups
cross_split_groups = 0
mixed_class_groups = 0

for images in groups.values():
    splits = {
        image_info[img]["split"]
        for img in images
    }

    classes = {
        image_info[img]["class"]
        for img in images
    }

    if len(splits) > 1:
        cross_split_groups += 1

    if len(classes) > 1:
        mixed_class_groups += 1


sizes = [len(images) for images in groups.values()]

print("\n===== SIMILAR IMAGE GROUP ANALYSIS =====")
print("Total similar pairs:", len(df))
print("Total connected groups:", len(groups))
print("Groups spanning multiple splits:", cross_split_groups)
print("Groups containing multiple classes:", mixed_class_groups)
print("Largest group size:", max(sizes) if sizes else 0)

print("\nGroup size distribution:")
print(Counter(sizes))

print("\nAnalysis complete. No images were moved or deleted.")
