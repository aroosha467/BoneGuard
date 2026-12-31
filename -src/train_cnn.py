
from pathlib import Path
import tensorflow as tf

from data_loader import load_dataset
from cnn_model import build_cnn_model

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Training settings
EPOCHS = 10

print("Loading grouped datasets...")

train_data = load_dataset("train")
val_data = load_dataset("val")

print("\nBuilding CNN model...")
model = build_cnn_model()

# Save the best model based on validation accuracy
checkpoint_path = MODEL_DIR / "best_cnn.keras"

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
        patience=3,
        restore_best_weights=True,
        verbose=1
    )
]

print("\nStarting FINAL CNN training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Save final model
final_model_path = MODEL_DIR / "final_cnn.keras"
model.save(final_model_path)

print("\nFINAL CNN TRAINING COMPLETED!")
print("Best model saved at:", checkpoint_path)
print("Final model saved at:", final_model_path)
