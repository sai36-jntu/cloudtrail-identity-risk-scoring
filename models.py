import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)

def seed_all(s=42):
    np.random.seed(s); tf.random.set_seed(s); keras.utils.set_random_seed(s)

def lstm_autoencoder(T=7, m=13, latent=16):
    inp = keras.Input((T, m))
    x = layers.LSTM(64, return_sequences=True)(inp)
    x = layers.LSTM(32, return_sequences=False)(x)
    z = layers.Dense(latent, name="latent")(x)
    x = layers.RepeatVector(T)(z)
    x = layers.LSTM(32, return_sequences=True)(x)
    x = layers.LSTM(64, return_sequences=True)(x)
    out = layers.TimeDistributed(layers.Dense(m))(x)
    mdl = keras.Model(inp, out, name="lstm_ae"); mdl.compile(keras.optimizers.Adam(1e-3), "mse"); return mdl

def cnn_autoencoder(T=7, m=13, latent=16):
    inp = keras.Input((T, m))
    x = layers.Conv1D(32, 3, padding="same", activation="relu")(inp)
    x = layers.Conv1D(16, 3, padding="same", activation="relu")(x)
    x = layers.Flatten()(x); z = layers.Dense(latent, name="latent")(x)
    x = layers.Dense(T * 16, activation="relu")(z); x = layers.Reshape((T, 16))(x)
    x = layers.Conv1D(32, 3, padding="same", activation="relu")(x)
    out = layers.Conv1D(m, 3, padding="same")(x)
    mdl = keras.Model(inp, out, name="cnn_ae"); mdl.compile(keras.optimizers.Adam(1e-3), "mse"); return mdl

def cnn_classifier(T=7, m=13, k=3):
    inp = keras.Input((T, m))
    x = layers.Conv1D(32, 3, padding="same", activation="relu")(inp)
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = layers.GlobalMaxPooling1D()(x); x = layers.Dense(64, activation="relu")(x); x = layers.Dropout(0.3)(x)
    out = layers.Dense(k, activation="softmax")(x)
    mdl = keras.Model(inp, out, name="cnn1d"); mdl.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"]); return mdl

class PosEmb(layers.Layer):
    def __init__(self, T, d, **kw):
        super().__init__(**kw); self.emb = layers.Embedding(T, d); self.T = T
    def call(self, x):
        return x + self.emb(tf.range(self.T))[None]

def transformer_classifier(T=7, m=13, k=3, d=32, heads=4, layers_n=2):
    inp = keras.Input((T, m)); x = layers.Dense(d)(inp); x = PosEmb(T, d)(x)
    for _ in range(layers_n):
        a = layers.MultiHeadAttention(heads, d // heads)(x, x); x = layers.LayerNormalization()(x + layers.Dropout(0.1)(a))
        f = layers.Dense(64, activation="relu")(x); f = layers.Dense(d)(f); x = layers.LayerNormalization()(x + layers.Dropout(0.1)(f))
    x = layers.GlobalAveragePooling1D()(x); x = layers.Dense(32, activation="relu")(x); x = layers.Dropout(0.3)(x)
    out = layers.Dense(k, activation="softmax")(x)
    mdl = keras.Model(inp, out, name="transformer"); mdl.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"]); return mdl

def fit_ae(mdl, Xtr, epochs=40, bs=128):
    cb = [keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_loss")]
    h = mdl.fit(Xtr, Xtr, epochs=epochs, batch_size=bs, validation_split=0.1, shuffle=True, verbose=0, callbacks=cb); return h

def recon_error(mdl, X):
    Xh = mdl.predict(X, verbose=0, batch_size=256)
    return ((X - Xh) ** 2).sum(axis=2).mean(axis=1)       # RE(i) = (1/T) sum_t ||x - x_hat||^2

def fit_clf(mdl, X, y, epochs=40, bs=64):
    cls = np.unique(y); w = len(y) / (len(cls) * np.bincount(y, minlength=len(cls)).clip(1))
    cw = {int(c): float(w[c]) for c in cls}
    cb = [keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss")]
    return mdl.fit(X, y, epochs=epochs, batch_size=bs, validation_split=0.15, class_weight=cw, verbose=0, callbacks=cb)
