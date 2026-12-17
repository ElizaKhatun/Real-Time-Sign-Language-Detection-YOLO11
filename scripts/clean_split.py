
import random
import shutil
import hashlib
from pathlib import Path

SOURCE = Path("dataset/bdsl_original")
OUTPUT = Path("dataset/split_clean")

random.seed(42)

extensions = {".jpg", ".jpeg", ".png"}

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

for class_dir in sorted(SOURCE.iterdir()):
    if not class_dir.is_dir():
        continue

    unique_images = {}
    
    for image in class_dir.iterdir():
        if image.suffix.lower() not in extensions:
            continue

        digest = hashlib.sha256(image.read_bytes()).hexdigest()

        if digest not in unique_images:
            unique_images[digest] = image

    images = list(unique_images.values())
    random.shuffle(images)

    n = len(images)
    train_end = int(n * 0.70)
    val_end = train_end + int(n * 0.20)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, files in splits.items():
        destination = OUTPUT / split_name / class_dir.name
        destination.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy2(file, destination / file.name)

    print(
        f"{class_dir.name}: Unique={n}, "
        f"Train={len(splits['train'])}, "
        f"Val={len(splits['val'])}, "
        f"Test={len(splits['test'])}"
    )

print("\nClean dataset created successfully!")
