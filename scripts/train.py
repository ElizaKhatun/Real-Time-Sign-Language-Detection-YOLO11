
from ultralytics import YOLO

model = YOLO("yolo11n-cls.pt")

results = model.train(
    data="dataset/split_clean",
    epochs=30,
    imgsz=224,
    batch=8,
    workers=0,
    project="runs/classify",
    name="bdsl_yolo11n_clean",
    exist_ok=True,
    patience=8,
    seed=42
)

print("Clean dataset training completed!")
