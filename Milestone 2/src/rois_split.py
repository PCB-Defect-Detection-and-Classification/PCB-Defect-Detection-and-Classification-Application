import os
import shutil
import random

SRC_DIR = "roi_dataset"
DST_DIR = "roi_split"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)

classes = os.listdir(SRC_DIR)

for cls in classes:
    images = os.listdir(os.path.join(SRC_DIR, cls))
    random.shuffle(images)

    n = len(images)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, imgs in splits.items():
        split_dir = os.path.join(DST_DIR, split, cls)
        os.makedirs(split_dir, exist_ok=True)

        for img in imgs:
            shutil.copy(
                os.path.join(SRC_DIR, cls, img),
                os.path.join(split_dir, img)
            )

print("ROI dataset split completed.")
