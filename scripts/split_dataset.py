
import random
import shutil
from pathlib import Path

# Project paths
SOURCE_DIR = Path("dataset/bdsl_original")
OUTPUT_DIR = Path("dataset/split")

# Reproducible split
random.seed(42)

# Split ratio: 70% train, 20% validation, 10% test
splits = {
    "train": 0.70,
    "val": 0.20,
    "test": 0.10
}

classes = sorted(
    folder.name for folder in SOURCE_DIR.iterdir()
    if folder.is_dir()
)

if len(classes) != 10:
    raise ValueError(f"Expected 10 classes, found {len(classes)}")

for class_name in classes:
    image_files = [
        file for file in (SOURCE_DIR / class_name).iterdir()
        if file.is_file()
        and file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    random.shuffle(image_files)

    total = len(image_files)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.20)

    split_files = {
        "train": image_files[:train_end],
        "val": image_files[train_end:val_end],
        "test": image_files[val_end:]
    }

    for split_name, files in split_files.items():
        destination = OUTPUT_DIR / split_name / class_name
        destination.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy2(file, destination / file.name)

    print(
        f"{class_name}: "
        f"Train={len(split_files['train'])}, "
        f"Val={len(split_files['val'])}, "
        f"Test={len(split_files['test'])}"
    )

print("\nDataset splitting completed!")
