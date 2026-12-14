"""1D Convolutional Neural Network for MPU6050 gesture recognition.

1D CNN can automatically learn local patterns and temporal features
from raw time-series data without manual feature engineering.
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


class CNN1DModel:
    """1D Convolutional Neural Network for gesture recognition.

    Parameters
    ----------
    n_timesteps : int
        Number of timesteps in each sequence.
    n_features : int, default=6
        Number of features per timestep (accel + gyro axes).
    n_classes : int, default=6
        Number of gesture classes.
    filters : list of int, default=[32, 64]
        Number of filters in each Conv1D layer.
    kernel_sizes : list of int, default=[3, 3]
        Kernel size for each Conv1D layer.
    pool_sizes : list of int, default=[2, 2]
        Pool size for each MaxPooling1D layer.
    dense_units : int, default=64
        Number of units in the dense (fully connected) layer.
    dropout : float, default=0.3
        Dropout rate regularization.
    learning_rate : float, default=0.001
        Optimizer learning rate.
    """

    def __init__(
        self,
        n_timesteps: int,
        n_features: int = 6,
        n_classes: int = 6,
        filters: list = [32, 64],
        kernel_sizes: list = [3, 3],
        pool_sizes: list = [2, 2],
        dense_units: int = 64,
        dropout: float = 0.3,
        learning_rate: float = 0.001,
    ) -> None:
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.n_classes = n_classes
        self.filters = filters
        self.kernel_sizes = kernel_sizes
        self.pool_sizes = pool_sizes
        self.dense_units = dense_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.model: Optional[KerasModel] = None
        self.history: Dict[str, Any] = {}

    def build(self) -> "CNN1DModel":
        """Build the 1D CNN architecture."""
        inputs = Input(shape=(self.n_timesteps, self.n_features))

        # Conv block 1
        x = layers.Conv1D(
            filters=self.filters[0],
            kernel_size=self.kernel_sizes[0],
            activation="relu",
            padding="same",
        )(inputs)
        x = layers.MaxPooling1D(pool_size=self.pool_sizes[0])(x)
        x = layers.Dropout(self.dropout)(x)

        # Conv block 2
        x = layers.Conv1D(
            filters=self.filters[1],
            kernel_size=self.kernel_sizes[1],
            activation="relu",
            padding="same",
        )(x)
        x = layers.MaxPooling1D(pool_size=self.pool_sizes[1])(x)
        x = layers.Dropout(self.dropout)(x)

        # Flatten and dense layers
        x = layers.Flatten()(x)
        x = Dense(self.dense_units, activation="relu")(x)
        x = layers.Dropout(self.dropout)(x)

        # Output layer
        outputs = Dense(self.n_classes, activation="softmax")(x)

        self.model = keras.Model(inputs=inputs, outputs=outputs, name="CNN1D_Gesture")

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
    ) -> "CNN1DModel":
        """Train the CNN model.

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
        self : CNN1DModel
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
            "model_type": "1D CNN",
            "n_timesteps": self.n_timesteps,
            "n_features": self.n_features,
            "filters": self.filters,
            "kernel_sizes": self.kernel_sizes,
            "pool_sizes": self.pool_sizes,
            "dense_units": self.dense_units,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "total_parameters": total_params,
            "input_shape": (self.n_timesteps, self.n_features),
        }


GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
