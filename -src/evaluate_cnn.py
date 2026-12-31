from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from data_loader import load_dataset

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best_cnn.keras"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load best CNN model
print("Loading best CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Load test dataset
print("Loading test dataset...")
test_data = load_dataset("test")

# Evaluate model
print("\nEvaluating CNN on test data...")
test_loss, test_accuracy = model.evaluate(test_data, verbose=1)

print(f"\nCNN Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"CNN Test Loss: {test_loss:.4f}")

# Actual labels
y_true = np.concatenate([
    labels.numpy().ravel()
    for _, labels in test_data
])

# Predicted probabilities
y_prob = model.predict(test_data, verbose=1).ravel()
y_pred = (y_prob >= 0.5).astype(int)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

# Classification report
report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Fractured", "Not Fractured"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save report
with open(RESULTS_DIR / "cnn_classification_report.txt", "w") as file:
    file.write(report)

# Save confusion matrix image
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fractured", "Not Fractured"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("CNN Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "cnn_confusion_matrix.png")
plt.show()

print("\nCNN evaluation completed!")
print("Results saved in:", RESULTS_DIR)