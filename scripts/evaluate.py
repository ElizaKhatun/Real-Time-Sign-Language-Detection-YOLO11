
from ultralytics import YOLO
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import json

# Load newly trained clean model
model = YOLO("runs/classify/runs/classify/bdsl_yolo11n_clean/weights/best.pt")

test_dir = Path("dataset/split_clean/test")
output_dir = Path("outputs/evaluation_clean")
output_dir.mkdir(parents=True, exist_ok=True)

y_true = []
y_pred = []

extensions = {".jpg", ".jpeg", ".png"}

for class_dir in sorted(test_dir.iterdir()):
    if not class_dir.is_dir():
        continue

    for image_path in class_dir.iterdir():
        if image_path.suffix.lower() not in extensions:
            continue

        result = model.predict(
            source=str(image_path),
            verbose=False
        )[0]

        predicted_index = int(result.probs.top1)
        predicted_class = model.names[predicted_index]

        y_true.append(class_dir.name)
        y_pred.append(predicted_class)

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
report = classification_report(
    y_true,
    y_pred,
    output_dict=True,
    zero_division=0
)

class_names = sorted(set(y_true) | set(y_pred))
cm = confusion_matrix(y_true, y_pred, labels=class_names)

print("\n========== CLEAN TEST RESULTS ==========")
print("Total Test Images:", len(y_true))
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, zero_division=0))
print("Confusion Matrix:")
print(cm)

# Save metrics
metrics = {
    "total_test_images": len(y_true),
    "accuracy": accuracy,
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "class_names": class_names
}

with open(output_dir / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Save confusion matrix image
plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation="nearest")
plt.title("YOLO11 Clean Test Confusion Matrix")
plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=45)
plt.yticks(range(len(class_names)), class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.tight_layout()
plt.savefig(output_dir / "confusion_matrix.png")
plt.close()

print("\nResults saved in:", output_dir)
