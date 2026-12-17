
from ultralytics import YOLO
from pathlib import Path

# Load trained YOLO11 model
model = YOLO("models/best.pt")

# Ask user for image path
image_path = input("Enter image path: ").strip().strip('"')

if not Path(image_path).is_file():
    print("Error: Image not found!")
else:
    results = model.predict(
        source=image_path,
        imgsz=224,
        conf=0.25,
        save=True
    )

    for result in results:
        class_id = int(result.probs.top1)
        class_name = model.names[class_id]
        confidence = float(result.probs.top1conf)

        print("\n===== PREDICTION RESULT =====")
        print("Predicted Sign:", class_name)
        print(f"Confidence: {confidence * 100:.2f}%")
        print("=============================")
