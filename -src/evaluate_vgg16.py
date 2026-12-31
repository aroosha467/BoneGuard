
from pathlib import Path
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from vgg16_data_loader import load_vgg16_dataset

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Loading VGG16 best model...")

model = tf.keras.models.load_model(
    MODEL_DIR / "best_vgg16.keras"
)

print("Loading grouped test dataset...")

test_data = load_vgg16_dataset("test")

print("\nEvaluating VGG16...")

test_loss, test_accuracy = model.evaluate(test_data, verbose=1)

print("\nVGG16 Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("VGG16 Test Loss:", round(test_loss, 4))

print("\nGenerating predictions...")

y_true = np.concatenate([
    labels.numpy().reshape(-1)
    for _, labels in test_data
])

predictions = model.predict(test_data, verbose=1)
y_pred = (predictions.reshape(-1) >= 0.5).astype(int)

class_names = ["Fractured", "Not Fractured"]

print("\nClassification Report:")
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)
print(report)

print("\nConfusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print(cm)

with open(RESULTS_DIR / "vgg16_classification_report.txt", "w") as file:
    file.write(report)
    file.write(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
    file.write(f"\nTest Loss: {test_loss:.4f}")

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("VGG16 Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "vgg16_confusion_matrix.png")
plt.show()

print("\nVGG16 TESTING COMPLETED!")
print("Results saved in:", RESULTS_DIR)
