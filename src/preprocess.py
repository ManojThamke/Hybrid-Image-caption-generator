# src/preprocess.py

import os
import json
import string
import pickle
from collections import defaultdict

from config import (
    TRAIN_CAPTIONS,
    VAL_CAPTIONS,
    TOKENIZER_DIR
)

# ==============================
# LOAD COCO JSON CAPTIONS
# ==============================
def load_coco_captions(json_path):

    mapping = defaultdict(list)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for annotation in data["annotations"]:

        image_id = annotation["image_id"]
        caption = annotation["caption"]

        mapping[image_id].append(caption)

    return mapping


# ==============================
# CLEAN CAPTIONS
# ==============================
def clean_captions(mapping):

    table = str.maketrans("", "", string.punctuation)

    for image_id, captions in mapping.items():

        cleaned_list = []

        for caption in captions:

            caption = caption.lower()

            caption = caption.translate(table)

            words = caption.split()

            words = [
                word for word in words
                if len(word) > 1
            ]

            if not words:
                continue

            caption = " ".join(words)

            caption = "<start> " + caption + " <end>"

            cleaned_list.append(caption)

        mapping[image_id] = cleaned_list


# ==============================
# SAVE CLEANED CAPTIONS
# ==============================
def save_captions(mapping, filename):

    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    path = os.path.join(
        TOKENIZER_DIR,
        filename
    )

    with open(path, "wb") as f:
        pickle.dump(mapping, f)

    print(f"[INFO] Saved: {path}")


# ==============================
# MAIN
# ==============================
if __name__ == "__main__":

    print("[INFO] Loading COCO train captions...")

    train_mapping = load_coco_captions(
        TRAIN_CAPTIONS
    )

    print("[INFO] Cleaning train captions...")

    clean_captions(train_mapping)

    print("[INFO] Saving cleaned train captions...")

    save_captions(
        train_mapping,
        "cleaned_train_captions.pkl"
    )

    print("[INFO] Loading COCO validation captions...")

    val_mapping = load_coco_captions(
        VAL_CAPTIONS
    )

    print("[INFO] Cleaning validation captions...")

    clean_captions(val_mapping)

    print("[INFO] Saving cleaned validation captions...")

    save_captions(
        val_mapping,
        "cleaned_val_captions.pkl"
    )

    print("\n[DONE] COCO caption preprocessing completed ✔")