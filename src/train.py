import os
import json
import time
import pickle
import random
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

from nltk.translate.bleu_score import corpus_bleu

from config import (
    TRAIN_FEATURE_FILE,
    VAL_FEATURE_FILE,
    TOKENIZER_PATH,
    MAX_CAPTION_LENGTH,
    MODEL_PATH
)

from model import build_model


BATCH_SIZE = 128
EPOCHS = 3


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def data_generator(features, captions_dict, tokenizer, batch_size):

    image_ids = list(captions_dict.keys())

    while True:

        random.shuffle(image_ids)

        X1, X2, y = [], [], []

        for image_id in image_ids:

            if image_id not in features:
                continue

            feature = features[image_id]
            captions = captions_dict[image_id]

            for caption in captions:

                seq = tokenizer.texts_to_sequences([caption])[0]

                for i in range(1, len(seq)):

                    in_seq = pad_sequences(
                        [seq[:i]],
                        maxlen=MAX_CAPTION_LENGTH
                    )[0]

                    out_seq = seq[i]

                    X1.append(feature)
                    X2.append(in_seq)
                    y.append(out_seq)

                    if len(X1) == batch_size:

                        yield (
                            (np.array(X1), np.array(X2)),
                            np.array(y)
                        )

                        X1, X2, y = [], [], []


def evaluate_bleu(model, features, captions, tokenizer):

    actual, predicted = [], []

    for image_id in list(captions.keys())[:1000]:

        feature = features.get(image_id)

        if feature is None:
            continue

        in_text = "<start>"

        for _ in range(MAX_CAPTION_LENGTH):

            seq = tokenizer.texts_to_sequences([in_text])[0]

            seq = pad_sequences([seq], maxlen=MAX_CAPTION_LENGTH)

            yhat = model.predict(
                [feature.reshape(1, -1), seq],
                verbose=0
            )

            word_id = np.argmax(yhat)

            word = tokenizer.index_word.get(word_id)

            if word is None:
                break

            in_text += " " + word

            if word == "<end>":
                break

        refs = [c.split()[1:-1] for c in captions[image_id]]

        actual.append(refs)
        predicted.append(in_text.split()[1:-1])

    bleu1 = corpus_bleu(actual, predicted, weights=(1,0,0,0))

    bleu4 = corpus_bleu(actual, predicted, weights=(0.25,0.25,0.25,0.25))

    return bleu1, bleu4


def save_charts(history):

    os.makedirs("results/charts", exist_ok=True)

    plt.figure()
    plt.plot(history.history["accuracy"])
    plt.plot(history.history["val_accuracy"])
    plt.legend(["Train","Validation"])
    plt.title("Accuracy")
    plt.savefig("results/charts/accuracy.png")
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.legend(["Train","Validation"])
    plt.title("Loss")
    plt.savefig("results/charts/loss.png")
    plt.close()


if __name__ == "__main__":

    os.makedirs("results", exist_ok=True)

    print("Loading data...")

    tokenizer = load_pickle(TOKENIZER_PATH)

    features = load_pickle(TRAIN_FEATURE_FILE)

    captions = load_pickle("tokenizer/cleaned_train_captions.pkl")

    image_ids = list(captions.keys())

    random.shuffle(image_ids)

    split = int(len(image_ids) * 0.8)

    train_ids = image_ids[:split]
    val_ids = image_ids[split:]

    train_caps = {i: captions[i] for i in train_ids}
    val_caps = {i: captions[i] for i in val_ids}

    train_gen = data_generator(features, train_caps, tokenizer, BATCH_SIZE)
    val_gen = data_generator(features, val_caps, tokenizer, BATCH_SIZE)

    model = build_model()

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

    start = time.time()

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        steps_per_epoch=3000,
        validation_steps=800,
        epochs=EPOCHS,
        callbacks=[early_stop],
        verbose=1
    )

    train_time = round((time.time() - start)/60,2)

    bleu1, bleu4 = evaluate_bleu(model, features, val_caps, tokenizer)

    save_charts(history)

    result = {
        "training_time_minutes": train_time,
        "train_accuracy": float(history.history["accuracy"][-1]),
        "val_accuracy": float(history.history["val_accuracy"][-1]),
        "bleu_1": float(bleu1),
        "bleu_4": float(bleu4)
    }

    with open("results/training_metrics.json","w") as f:
        json.dump(result,f,indent=4)

    model.save(MODEL_PATH)

    print("Training completed and model saved.")