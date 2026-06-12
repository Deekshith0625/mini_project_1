import os
import shutil
import random

# Source (your original dataset)
source_dir = "dataset"

# New YOLO dataset
target_dir = "dataset_yolo"

classes = ["good", "bad"]
split_ratio = 0.8  # 80% train, 20% val

for cls in classes:
    print(f"Processing class: {cls}")

    # Create folders
    os.makedirs(f"{target_dir}/train/{cls}", exist_ok=True)
    os.makedirs(f"{target_dir}/val/{cls}", exist_ok=True)

    images = os.listdir(f"{source_dir}/{cls}")
    random.shuffle(images)

    split_index = int(len(images) * split_ratio)

    train_images = images[:split_index]
    val_images = images[split_index:]

    # Copy train images
    for img in train_images:
        shutil.copy(
            f"{source_dir}/{cls}/{img}",
            f"{target_dir}/train/{cls}/{img}"
        )

    # Copy validation images
    for img in val_images:
        shutil.copy(
            f"{source_dir}/{cls}/{img}",
            f"{target_dir}/val/{cls}/{img}"
        )

print("\n✅ Dataset successfully split into dataset_yolo/")