"""Multi-Layer Perceptron for MPU6050 gesture recognition.

MLP applied to flattened sequence data (timesteps * features).
A baseline deep learning model for comparison.
"""

from typing import Dict, Any, Optional
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model as KerasModel
from tensorflow.keras.layers import Input, Dense, Dropout
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from ..preprocessing import encode_classes_y, decode_classes_y


class MLPModel:
    """Multi-Layer Perceptron for gesture recognition.

    Parameters
    ----------
    n_timesteps : int
        Number of timesteps in each sequence.
    n_features : int, default=6
        Number of features per timestep (ax, ay, az, gx, gy, gz).
    hidden_units : list of int, default=[128, 64]
        Number of units in each hidden layer.
    n_classes : int, default=6
        Number of gesture classes.
    activation : str, default="relu"
        Activation function for hidden layers.
    dropout : float, default=0.3
        Dropout rate regularization.
    learning_rate : float, default=0.001
        Optimizer learning rate.
    n_layers : int, default=3
        Number of dense layers (excluding output).
    batch_norm : bool, default=False
        Whether to use batch normalization.
    """

    def __init__(
        self,
        n_timesteps: int,
        n_features: int = 6,
        hidden_units: list = [128, 64],
        n_classes: int = 6,
        activation: str = "relu",
        dropout: float = 0.3,
        learning_rate: float = 0.001,
        n_layers: int = 3,
        batch_norm: bool = False,
    ) -> None:
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.hidden_units = hidden_units
        self.n_classes = n_classes
        self.activation = activation
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.n_layers = n_layers
        self.batch_norm = batch_norm
        self.model: Optional[KerasModel] = None
        self.history: Dict[str, Any] = {}

    def build(self) -> "MLPModel":
        """Build the MLP architecture.

        Input: flattened sequence of shape (n_timesteps * n_features,)
        """
        inputs = Input(shape=(self.n_timesteps * self.n_features,))

        # First hidden layer
        x = Dense(self.hidden_units[0], activation=self.activation)(inputs)
        if self.batch_norm:
            x = layers.BatchNormalization()(x)
        x = Dropout(self.dropout)(x)

        # Additional hidden layers
        for i in range(1, min(self.n_layers, len(self.hidden_units))):
            x = Dense(self.hidden_units[i] if i < len(self.hidden_units) else self.hidden_units[-1], activation=self.activation)(x)
            if self.batch_norm:
                x = layers.BatchNormalization()(x)
            x = Dropout(self.dropout)(x)

        # Output layer
        outputs = Dense(self.n_classes, activation="softmax")(x)

        self.model = keras.Model(inputs=inputs, outputs=outputs, name="MLP_Gesture")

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
    ) -> "MLPModel":
        """Train the MLP model.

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
        self : MLPModel
        """
        if self.model is None:
            self.build()

        # Flatten sequences
        n_samples = X.shape[0]
        X_flat = X.reshape(n_samples, -1)

        # Callbacks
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
            X_flat,
            y,
            validation_data=(
                (validation_data[0].reshape(-1, self.n_timesteps * self.n_features), validation_data[1])
                if validation_data
                else None
            ),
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
        n_samples = X.shape[0]
        X_flat = X.reshape(n_samples, -1)
        proba = self.model.predict(X_flat, verbose=0)
        return np.argmax(proba, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_timesteps, n_features)

        Returns
        -------
        proba : np.ndarray of shape (n_samples, n_classes)
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet.")
        n_samples = X.shape[0]
        X_flat = X.reshape(n_samples, -1)
        return self.model.predict(X_flat, verbose=0)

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
            "model_type": "MLP",
            "n_timesteps": self.n_timesteps,
            "n_features": self.n_features,
            "hidden_units": self.hidden_units,
            "n_layers": self.n_layers,
            "activation": self.activation,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "batch_norm": self.batch_norm,
            "total_parameters": total_params,
            "input_shape": (self.n_timesteps * self.n_features,),
        }


GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
