
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

CSV_PATH = "results/similar_images_report.csv"

# Read similarity report
df = pd.read_csv(CSV_PATH)

# Show pairs with the lowest hash distance first
df = df.sort_values("hash_distance").head(6)

# Display images side by side
fig, axes = plt.subplots(len(df), 2, figsize=(10, 4 * len(df)))

if len(df) == 1:
    axes = [axes]

for index, (_, row) in enumerate(df.iterrows()):

    image1 = Image.open(row["image_1"]).convert("RGB")
    image2 = Image.open(row["image_2"]).convert("RGB")

    axes[index][0].imshow(image1)
    axes[index][0].set_title(
        f'{row["split_1"]} | {row["class_1"]}'
    )
    axes[index][0].axis("off")

    axes[index][1].imshow(image2)
    axes[index][1].set_title(
        f'{row["split_2"]} | {row["class_2"]}'
    )
    axes[index][1].axis("off")

    print(
        f'Pair {index + 1}: Hash distance = {row["hash_distance"]}'
    )

plt.tight_layout()
plt.show()

