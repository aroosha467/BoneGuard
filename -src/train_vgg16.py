
from pathlib import Path
import tensorflow as tf

from vgg16_data_loader import load_vgg16_dataset
from vgg16_model import build_vgg16_model

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 3

print("Loading grouped VGG16 datasets...")

train_data = load_vgg16_dataset("train")
val_data = load_vgg16_dataset("val")

print("\nBuilding VGG16 model...")
model = build_vgg16_model()

checkpoint_path = MODEL_DIR / "best_vgg16.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1
    )
]

print("\nStarting VGG16 training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

final_model_path = MODEL_DIR / "final_vgg16.keras"
model.save(final_model_path)

print("\nVGG16 TRAINING COMPLETED!")
print("Best model saved at:", checkpoint_path)
print("Final model saved at:", final_model_path)
