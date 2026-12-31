
from pathlib import Path
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from resnet50_data_loader import load_resnet50_dataset


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best_resnet50.keras"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Load best trained ResNet50 model
print("Loading saved ResNet50 model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("ResNet50 model loaded successfully!")


# Load test dataset
print("\nLoading test dataset...")
test_data = load_resnet50_dataset("test")


# Get actual labels before prediction
print("\nPreparing actual labels...")
y_true = np.concatenate([
    labels.numpy().flatten()
    for images, labels in test_data
]).astype(int)


# Predict test images
print("\nPredicting test images...")
predictions = model.predict(test_data)

y_pred = (predictions >= 0.5).astype(int).flatten()


# Calculate accuracy
accuracy = accuracy_score(y_true, y_pred)


# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)


# Classification report
class_names = ["fractured", "not fractured"]

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=class_names,
    digits=4
)


# Display results
print("\n===== BONEGUARD RESNET50 TEST RESULTS =====")

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClass Order: fractured, not fractured")

print("\nClassification Report:")
print(report)


# Save classification report
report_path = RESULTS_DIR / "resnet50_classification_report.txt"

with open(report_path, "w") as file:
    file.write(report)


# Save confusion matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("ResNet50 Confusion Matrix")
plt.tight_layout()

cm_path = RESULTS_DIR / "resnet50_confusion_matrix.png"
plt.savefig(cm_path)
plt.show()


print("\nResNet50 testing completed!")
print("Classification report saved at:", report_path)
print("Confusion matrix saved at:", cm_path)
