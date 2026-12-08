"""Fixed version of the original Keras notebook (neural-network baseline).

Fixes vs. the original notebook:
  * validation set overlapped the training set (X[100:900] vs X[:800]) -> proper 3-way split
  * all 10 informative features used (original dropped both on-road prices)
  * target is standardised so the network trains from the first epoch
  * pateince typo in ReduceLROnPlateau -> patience
  * seeds set so results are reproducible

    python -m src.train_keras
"""
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, InputLayer, Normalization
from tensorflow.keras.optimizers import Adam

from .config import ALL_FEATURES, MODELS, SEED, TARGET
from .data import load

tf.keras.utils.set_random_seed(SEED)

df = load()
X, y = df[ALL_FEATURES].values.astype("float32"), df[[TARGET]].values.astype("float32")
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.1, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=1 / 9, random_state=SEED)

y_mu, y_sd = y_train.mean(), y_train.std()
norm = Normalization()
norm.adapt(X_train)

model = tf.keras.Sequential([
    InputLayer(shape=(X.shape[1],)), norm,
    Dense(64, activation="relu"), Dense(64, activation="relu"), Dense(1),
])
model.compile(optimizer=Adam(1e-3), loss="mae")
model.fit(
    X_train, (y_train - y_mu) / y_sd, validation_data=(X_val, (y_val - y_mu) / y_sd),
    epochs=300, batch_size=32, verbose=0,
    callbacks=[EarlyStopping(patience=25, restore_best_weights=True),
               ReduceLROnPlateau(patience=8, factor=0.5, min_lr=1e-5)],
)
pred = model.predict(X_test, verbose=0) * y_sd + y_mu
print(f"Keras NN  test R2 = {r2_score(y_test, pred):.4f}   MAE = {mean_absolute_error(y_test, pred):,.0f}")
MODELS.mkdir(exist_ok=True)
model.save(MODELS / "keras_model.keras")
