
from pathlib import Path
import tensorflow as tf

from resnet50_data_loader import load_resnet50_dataset
from resnet50_model import build_resnet50_model

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Training configuration
EPOCHS = 3

print("Loading grouped ResNet50 datasets...")

train_data = load_resnet50_dataset("train")
val_data = load_resnet50_dataset("val")

print("\nBuilding ResNet50 model...")

model = build_resnet50_model()

checkpoint_path = MODEL_DIR / "best_resnet50.keras"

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

print("\nStarting ResNet50 training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

final_model_path = MODEL_DIR / "final_resnet50.keras"
model.save(final_model_path)

print("\nRESNET50 TRAINING COMPLETED!")
print("Best model saved at:", checkpoint_path)
print("Final model saved at:", final_model_path)
