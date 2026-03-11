import os

# ==============================
# BASE DIRECTORY
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==============================
# COCO DATASET (WINDOWS PATH)
# ==============================
COCO_DIR = "/mnt/c/Users/Manoj/Downloads/image-caption-generator/data/coco"

COCO_TRAIN_IMG = os.path.join(COCO_DIR, "images", "train2017")
COCO_VAL_IMG   = os.path.join(COCO_DIR, "images", "val2017")

# ==============================
# COCO ANNOTATIONS
# ==============================
ANNOTATION_DIR = os.path.join(COCO_DIR, "annotations")

TRAIN_CAPTIONS = os.path.join(ANNOTATION_DIR, "captions_train2017.json")
VAL_CAPTIONS   = os.path.join(ANNOTATION_DIR, "captions_val2017.json")

# ==============================
# SAVE DIRECTORIES (LINUX SIDE)
# ==============================
FEATURE_DIR   = os.path.join(BASE_DIR, "features")
MODEL_DIR     = os.path.join(BASE_DIR, "models")
TOKENIZER_DIR = os.path.join(BASE_DIR, "tokenizer")

os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TOKENIZER_DIR, exist_ok=True)

# ==============================
# FEATURE FILES
# ==============================
TRAIN_FEATURE_FILE = os.path.join(FEATURE_DIR, "coco_train_features.pkl")
VAL_FEATURE_FILE   = os.path.join(FEATURE_DIR, "coco_val_features.pkl")

# ==============================
# MODEL / TOKENIZER FILES
# ==============================
MODEL_PATH     = os.path.join(MODEL_DIR, "coco_caption_model.h5")
TOKENIZER_PATH = os.path.join(TOKENIZER_DIR, "tokenizer_coco.pkl")

# ==============================
# MODEL PARAMETERS
# ==============================

IMAGE_SIZE = 224
EMBEDDING_DIM = 256
LSTM_UNITS = 256

BATCH_SIZE = 128
EPOCHS = 3

# ==============================
# TEXT PARAMETERS
# ==============================

MAX_CAPTION_LENGTH = 51
VOCAB_SIZE = 30000