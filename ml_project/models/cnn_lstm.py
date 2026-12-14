"""CNN + LSTM hybrid model for MPU6050 gesture recognition.

Combines 1D CNN for feature extraction from raw time-series with LSTM
for modeling temporal dependencies. This hybrid architecture often
outperforms pure CNN or pure LSTM for gesture recognition.
"""

from typing import Dict, Any, Optional
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model as KerasModel
from tensorflow.keras.layers import Input, Dense
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from ..preprocessing import encode_classes_y, decode_classes_y


class CNNLSTMModel:
    """CNN-LSTM hybrid model for gesture recognition.

    Parameters
    ----------
    n_timesteps : int
        Number of timesteps in each sequence.
    n_features : int, default=6
        Number of features per timestep (ax, ay, az, gx, gy, gz).
    n_classes : int, default=6
        Number of gesture classes.
    cnn_filters : int, default=32
        Number of filters in the Conv1D layer.
    cnn_kernel_size : int, default=3
        Kernel size for the Conv1D layer.
    cnn_pool_size : int, default=2
        Pool size for the MaxPooling1D layer.
    lstm_units : int, default=64
        Number of units in the LSTM layer.
    dropout : float, default=0.3
        Dropout rate regularization.
    lstm_dropout : float, default=0.0
        Dropout rate for recurrent connections in LSTM.
    learning_rate : float, default=0.001
        Optimizer learning rate.
    """

    def __init__(
        self,
        n_timesteps: int,
        n_features: int = 6,
        n_classes: int = 6,
        cnn_filters: int = 32,
        cnn_kernel_size: int = 3,
        cnn_pool_size: int = 2,
        lstm_units: int = 64,
        dropout: float = 0.3,
        lstm_dropout: float = 0.0,
        learning_rate: float = 0.001,
    ) -> None:
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.n_classes = n_classes
        self.cnn_filters = cnn_filters
        self.cnn_kernel_size = cnn_kernel_size
        self.cnn_pool_size = cnn_pool_size
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.lstm_dropout = lstm_dropout
        self.learning_rate = learning_rate
        self.model: Optional[KerasModel] = None
        self.history: Dict[str, Any] = {}

    def build(self) -> "CNNLSTMModel":
        """Build the CNN-LSTM hybrid architecture."""
        inputs = Input(shape=(self.n_timesteps, self.n_features))

        # CNN feature extractor
        x = layers.Conv1D(
            filters=self.cnn_filters,
            kernel_size=self.cnn_kernel_size,
            activation="relu",
            padding="same",
        )(inputs)
        x = layers.MaxPooling1D(pool_size=self.cnn_pool_size)(x)
        x = layers.Dropout(self.dropout)(x)

        # LSTM for temporal modeling
        x = layers.LSTM(
            units=self.lstm_units,
            dropout=self.dropout,
            recurrent_dropout=self.lstm_dropout,
            return_sequences=False,
        )(x)

        # Additional dropout
        x = layers.Dropout(self.dropout)(x)

        # Output layer
        outputs = Dense(self.n_classes, activation="softmax")(x)

        self.model = keras.Model(inputs=inputs, outputs=outputs, name="CNNLSTM_Gesture")

        # Compile
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return self

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: tuple = None,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: int = 1,
    ) -> "CNNLSTMModel":
        """Train the CNN-LSTM model.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_timesteps, n_features)
            Training sequences.
        y : np.ndarray of shape (n_samples,)
            Integer class labels.
        validation_data : tuple of (X_val, y_val), optional
        epochs : int, default=50
            Maximum number of training epochs.
        batch_size : int, default=32
            Batch size for training.
        verbose : int, default=1
            Verbosity mode.

        Returns
        -------
        self : CNNLSTMModel
        """
        if self.model is None:
            self.build()

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
                verbose=0,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=0,
            ),
        ]

        history = self.model.fit(
            X,
            y,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=callbacks,
        )

        self.history = {
            "loss": history.history["loss"],
            "accuracy": history.history["accuracy"],
            "val_loss": history.history.get("val_loss", []),
            "val_accuracy": history.history.get("val_accuracy", []),
        }
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_timesteps, n_features)

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
            Predicted class labels.
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet. Call fit() first.")
        proba = self.model.predict(X, verbose=0)
        return np.argmax(proba, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for X."""
        if self.model is None:
            raise RuntimeError("Model not trained yet.")
        return self.model.predict(X, verbose=0)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Evaluate model performance.

        Returns dict with accuracy, precision, recall, f1-score.
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet.")

        y_pred = self.predict(X)
        from sklearn.metrics import precision_recall_fscore_support as prfs

        accuracy = accuracy_score(y, y_pred)
        precision, recall, f1, _ = prfs(y, y_pred, average="weighted", zero_division=0)
        per_class = prfs(y, y_pred, average=None, zero_division=0)

        self.history["accuracy"] = accuracy
        self.history["precision"] = precision
        self.history["recall"] = recall
        self.history["f1"] = f1
        self.history["per_class"] = {
            cls: score for cls, score in zip(GESTURE_CLASSES, per_class[0])
        }

        return dict(self.history)

    def get_params_summary(self) -> Dict[str, Any]:
        """Return a summary of model parameters."""
        total_params = self.model.count_params() if self.model else 0
        return {
            "model_type": "CNN+LSTM",
            "n_timesteps": self.n_timesteps,
            "n_features": self.n_features,
            "cnn_filters": self.cnn_filters,
            "cnn_kernel_size": self.cnn_kernel_size,
            "cnn_pool_size": self.cnn_pool_size,
            "lstm_units": self.lstm_units,
            "dropout": self.dropout,
            "lstm_dropout": self.lstm_dropout,
            "learning_rate": self.learning_rate,
            "total_parameters": total_params,
            "input_shape": (self.n_timesteps, self.n_features),
        }


GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
