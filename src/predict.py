# src/predict.py

import pickle
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

from config import MODEL_PATH, TOKENIZER_PATH, MAX_CAPTION_LENGTH
from model import build_model


# ==============================
# LOAD TOKENIZER
# ==============================

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)


# ==============================
# LOAD MODEL
# ==============================

model = build_model()
model.load_weights(MODEL_PATH)


# ==============================
# CNN FEATURE EXTRACTOR
# ==============================

cnn_model = ResNet50(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)


# ==============================
# FEATURE EXTRACTION
# ==============================

def extract_feature(image):

    img = image.resize((224,224))

    img = img_to_array(img)

    img = np.expand_dims(img, axis=0)

    img = preprocess_input(img)

    feature = cnn_model.predict(img, verbose=0)

    return feature.flatten()


# ==============================
# BEAM SEARCH
# ==============================

def beam_search(feature, beam_size=7):

    start_token = tokenizer.word_index["<start>"]
    end_token = tokenizer.word_index["<end>"]

    sequences = [[[start_token], 0.0]]

    for _ in range(MAX_CAPTION_LENGTH):

        all_candidates = []

        for seq, score in sequences:

            if seq[-1] == end_token:
                all_candidates.append((seq, score))
                continue

            padded = pad_sequences([seq], maxlen=MAX_CAPTION_LENGTH)

            yhat = model.predict(
                [feature.reshape(1,-1), padded],
                verbose=0
            )[0]

            top_indices = np.argsort(yhat)[-beam_size:]

            for idx in top_indices:

                prob = yhat[idx]

                candidate = [
                    seq + [idx],
                    score - np.log(prob + 1e-10)
                ]

                all_candidates.append(candidate)

        ordered = sorted(all_candidates, key=lambda tup: tup[1])

        sequences = ordered[:beam_size]

    return sequences


# ==============================
# DECODE CAPTION
# ==============================

def decode_sequence(seq):

    words = []

    for idx in seq:

        word = tokenizer.index_word.get(idx)

        if word == "<start>":
            continue

        if word == "<end>":
            break

        if word:
            words.append(word)

    return " ".join(words)


# ==============================
# MAIN CAPTION FUNCTION
# ==============================

def generate_caption(image):

    feature = extract_feature(image)

    sequences = beam_search(feature, beam_size=7)

    captions = []

    for seq, score in sequences:

        caption = decode_sequence(seq)

        captions.append(caption)

    return captions