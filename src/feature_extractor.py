import os
import pickle
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

from config import (
    COCO_TRAIN_IMG,
    COCO_VAL_IMG,
    TRAIN_FEATURE_FILE,
    VAL_FEATURE_FILE,
    FEATURE_DIR,
    IMAGE_SIZE
)

# ==============================
# GPU MEMORY GROWTH
# ==============================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("[INFO] GPU detected ✔")
else:
    print("[INFO] Running on CPU")

# ==============================
# LOAD RESNET MODEL
# ==============================
print("[INFO] Loading ResNet50 model...")
model = ResNet50(weights="imagenet", include_top=False, pooling="avg")

# ==============================
# FEATURE EXTRACTION
# ==============================
def extract_features(image_dir, save_path, batch_size=64):

    features = {}
    image_files = sorted(os.listdir(image_dir))
    total_images = len(image_files)

    print(f"[INFO] Processing {total_images} images from {image_dir}")

    for i in tqdm(range(0, total_images, batch_size)):

        batch_files = image_files[i:i+batch_size]
        batch_images = []
        batch_ids = []

        for img_name in batch_files:
            try:
                img_path = os.path.join(image_dir, img_name)
                image_id = int(img_name.split(".")[0])

                image = load_img(img_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
                image = img_to_array(image)

                batch_images.append(image)
                batch_ids.append(image_id)

            except Exception:
                continue

        if not batch_images:
            continue

        batch_images = np.array(batch_images, dtype="float32")
        batch_images = preprocess_input(batch_images)

        batch_features = model.predict(batch_images, verbose=0)

        for idx, img_id in enumerate(batch_ids):
            features[img_id] = batch_features[idx].flatten()

        # save progress every ~100 batches
        if (i // batch_size) % 100 == 0 and i > 0:
            with open(save_path, "wb") as f:
                pickle.dump(features, f)

    return features

# ==============================
# SAVE FEATURES
# ==============================
def save_features(features, file_path):
    os.makedirs(FEATURE_DIR, exist_ok=True)

    with open(file_path, "wb") as f:
        pickle.dump(features, f)

    print(f"[INFO] Features saved at: {file_path}")

# ==============================
# MAIN
# ==============================
if __name__ == "__main__":

    print("[INFO] Starting COCO feature extraction...")

    # TRAIN FEATURES
    train_features = extract_features(
        COCO_TRAIN_IMG,
        TRAIN_FEATURE_FILE,
        batch_size=64
    )

    save_features(train_features, TRAIN_FEATURE_FILE)

    # VALIDATION FEATURES
    val_features = extract_features(
        COCO_VAL_IMG,
        VAL_FEATURE_FILE,
        batch_size=64
    )

    save_features(val_features, VAL_FEATURE_FILE)

    print("[DONE] COCO feature extraction completed ✔")