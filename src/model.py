# src/model.py

import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Dense,
    Embedding,
    LSTM,
    Dropout,
    Concatenate
)

from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from src.config import (
    VOCAB_SIZE,
    EMBEDDING_DIM,
    LSTM_UNITS,
    MAX_CAPTION_LENGTH
)


# ==============================
# ATTENTION BLOCK
# ==============================
def attention_block(image_features, lstm_output):

    image_proj = Dense(
        LSTM_UNITS,
        activation="relu"
    )(image_features)

    merged = Concatenate()(
        [image_proj, lstm_output]
    )

    attention = Dense(
        LSTM_UNITS,
        activation="tanh"
    )(merged)

    return attention


# ==============================
# BUILD MODEL
# ==============================
def build_model():

    # -------- Image Input --------
    image_input = Input(
        shape=(2048,),
        name="image_features"
    )

    img_dense = Dense(
        512,
        activation="relu"
    )(image_input)

    img_dense = Dropout(0.5)(img_dense)

    img_dense = Dense(
        EMBEDDING_DIM,
        activation="relu"
    )(img_dense)


    # -------- Caption Input --------
    caption_input = Input(
        shape=(MAX_CAPTION_LENGTH,),
        name="caption_input"
    )

    embedding = Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBEDDING_DIM,
        mask_zero=True
    )(caption_input)

    lstm_out = LSTM(
        LSTM_UNITS,
        dropout=0.3,
        recurrent_dropout=0.3
    )(embedding)


    # -------- Attention --------
    attn_out = attention_block(
        img_dense,
        lstm_out
    )


    # -------- Fusion --------
    combined = Concatenate()(
        [img_dense, attn_out]
    )

    combined = Dense(
        LSTM_UNITS,
        activation="relu"
    )(combined)

    combined = Dropout(0.4)(combined)


    outputs = Dense(
        VOCAB_SIZE,
        activation="softmax"
    )(combined)


    model = Model(
        inputs=[image_input, caption_input],
        outputs=outputs
    )

    model.compile(

        loss="sparse_categorical_crossentropy",

        optimizer=Adam(
            learning_rate=0.0005
        ),

        metrics=["accuracy"]
    )

    return model


# ==============================
# TEST MODEL
# ==============================
if __name__ == "__main__":

    model = build_model()

    model.summary()