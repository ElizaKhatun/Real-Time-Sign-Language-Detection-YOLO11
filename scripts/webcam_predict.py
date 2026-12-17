from ultralytics import YOLO
import cv2

model = YOLO("models/best_clean.pt")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not found!")
    exit()

print("Webcam started. Press Q to exit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(frame, imgsz=224, conf=0.50, verbose=False)

    result = results[0]

    if result.probs is not None:
        class_id = int(result.probs.top1)
        confidence = float(result.probs.top1conf)
        class_name = model.names[class_id]

        text = f"{class_name}: {confidence * 100:.2f}%"

        cv2.putText(frame, text, (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0), 2)

    cv2.imshow("Real-Time Sign Language Recognition - YOLO11", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
