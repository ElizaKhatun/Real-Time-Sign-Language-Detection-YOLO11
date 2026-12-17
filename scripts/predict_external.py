
from ultralytics import YOLO
from pathlib import Path
import csv

model = YOLO("models/best_clean.pt")
test_dir = Path("external_test")

results_data = []

print("\n===== EXTERNAL TEST RESULTS =====\n")

for folder in sorted(test_dir.iterdir()):
    if not folder.is_dir():
        continue

    for img in folder.iterdir():
        if img.suffix.lower() not in [".jpg", ".jpeg", ".png", ".webp"]:
            continue

        result = model.predict(str(img), imgsz=224, verbose=False)[0]

        actual = folder.name
        predicted = model.names[int(result.probs.top1)]
        confidence = float(result.probs.top1conf) * 100

        correct = actual == predicted

        results_data.append([
            img.name, actual, predicted,
            round(confidence, 2), correct
        ])

        print(f"{img.name} | Actual: {actual} | "
              f"Predicted: {predicted} | "
              f"Confidence: {confidence:.2f}% | "
              f"{'Correct' if correct else 'Incorrect'}")

output = Path("outputs/external_test_results.csv")
output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Image", "Actual", "Predicted", "Confidence", "Correct"])
    writer.writerows(results_data)

print("\nTotal images:", len(results_data))
print("Results saved:", output)
