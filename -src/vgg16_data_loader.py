
from pathlib import Path
import tensorflow as tf

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "dataset"
    / "Bone_Fracture_Binary_Classification_grouped"
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42


def load_vgg16_dataset(split):
    dataset_path = DATASET_DIR / split

    dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        labels="inferred",
        label_mode="binary",
        class_names=["fractured", "not fractured"],
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=(split == "train"),
        seed=SEED
    )

    dataset = dataset.map(
        lambda images, labels: (
            tf.keras.applications.vgg16.preprocess_input(
                tf.cast(images, tf.float32)
            ),
            labels
        )
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    train_data = load_vgg16_dataset("train")
    val_data = load_vgg16_dataset("val")
    test_data = load_vgg16_dataset("test")

    print("\nVGG16 DATA LOADING SUCCESSFUL!")

    for images, labels in train_data.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
