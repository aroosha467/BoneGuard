
import tensorflow as tf
from tensorflow.keras import layers, models

# CNN Model
def build_cnn_model():
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),

        # First convolution block
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Second convolution block
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Third convolution block
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Classification layers
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    cnn_model = build_cnn_model()

    print("BONEGUARD CNN MODEL")
    print("=" * 40)
    cnn_model.summary()
