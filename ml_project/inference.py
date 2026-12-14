"""Real-time gesture prediction inference for MPU6050 models.

Handles loading trained models, preparing sequences from sensor data,
and predicting gestures with confidence scores.
"""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import time

from ml_project.data_loading import create_sequences, load_dataset
from ml_project.preprocessing import normalize_data, encode_classes_y, decode_classes_y
from ml_project.models import (
    MLPModel,
    CNN1DModel,
    LSTMModel,
    GRUModel,
    CNNLSTMModel,
)


# Gesture class mapping
GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
N_CLASSES = 6


class GesturePredictor:
    """Predict gestures from MPU6050 sensor data using trained models.

    Parameters
    ----------
    model : tf.keras.Model or subclass model
        Trained model for prediction.
    model_type : str
        Type of model: 'mlp', 'cnn1d', 'lstm', 'gru', or 'cnn_lstm'.
    sequence_length : int
        Number of timesteps expected by the model.
    n_features : int, default=6
        Number of IMU features (ax, ay, az, gx, gy, gz).
    idx_to_class : dict, optional
        Mapping from class index to class name.
    """

    def __init__(
        self,
        model: any,
        model_type: str,
        sequence_length: int,
        n_features: int = 6,
        idx_to_class: Optional[Dict[int, str]] = None,
    ) -> None:
        self.model = model
        self.model_type = model_type.lower()
        self.sequence_length = sequence_length
        self.n_features = n_features

        if idx_to_class is None:
            self.idx_to_class = {i: cls for i, cls in enumerate(GESTURE_CLASSES)}
        else:
            self.idx_to_class = idx_to_class

        self.class_to_idx = {cls: i for i, cls in enumerate(GESTURE_CLASSES)}

    def predict(self, sequence: np.ndarray) -> Dict[str, any]:
        """Predict gesture from a single sequence.

        Parameters
        ----------
        sequence : np.ndarray of shape (n_timesteps, n_features)
            IMU sensor data for one gesture sequence.

        Returns
        -------
        result : dict
            {
                "gesture": str,       # Predicted gesture class name
                "confidence": float,  # Maximum predicted probability
                "probabilities": dict,  # Per-class confidence scores
                "inference_time": float  # Time taken for prediction
            }
        """
        if sequence.shape[0] < self.sequence_length:
            # Pad sequence if too short
            padded = np.pad(
                sequence,
                ((self.sequence_length - sequence.shape[0], 0), (0, 0)),
                mode="constant",
            )
            sequence = padded
        elif sequence.shape[0] > self.sequence_length:
            # Take the most recent timesteps
            sequence = sequence[-self.sequence_length:]

        # Add batch dimension
        sequence_batch = np.expand_dims(sequence, axis=0)  # shape (1, seq_len, n_features)

        # Measure inference time
        start_time = time.time()

        # Get prediction based on model type
        if self.model_type == "mlp":
            # MLP expects flattened input
            n_samples = sequence_batch.shape[0]
            model_input = sequence_batch.reshape(n_samples, -1)
        elif self.model_type in ["cnn1d", "lstm", "gru", "cnn_lstm"]:
            model_input = sequence_batch
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        # Appel direct du modèle Keras : beaucoup plus rapide que model.predict()
        # (important pour l'inférence en temps réel toutes les 10 ms).
        try:
            proba = np.asarray(self.model(model_input, training=False))[0]
        except Exception:
            # Fallback pour les modèles qui ne sont pas appelables directement.
            proba = self.model.predict(model_input, verbose=0)[0]

        inference_time = time.time() - start_time

        # Get predicted class
        predicted_idx = int(np.argmax(proba))
        predicted_class = self.idx_to_class.get(predicted_idx, "unknown")
        confidence = float(proba[predicted_idx])

        # Build per-class probabilities dict
        probabilities = {}
        for i, cls in enumerate(GESTURE_CLASSES):
            probabilities[cls] = float(proba[i])

        return {
            "gesture": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities,
            "inference_time": inference_time,
        }

    def predict_from_raw_data(
        self,
        raw_data: np.ndarray,
        normalize: bool = True,
    ) -> Dict[str, any]:
        """Predict from raw sensor data array.

        Parameters
        ----------
        raw_data : np.ndarray of shape (n_timesteps, n_features) or list
            Raw IMU data (accelerations and gyroscope readings).
        normalize : bool, default=True
            Whether to normalize the data before prediction.

        Returns
        -------
        result : dict
            Same format as predict().
        """
        sequence = np.array(raw_data, dtype=float)

        if normalize:
            # Normalize using the same approach as training
            # For simplicity, use z-score normalization per feature
            mean = np.mean(sequence, axis=0, keepdims=True)
            std = np.std(sequence, axis=0, keepdims=True)
            std = np.where(std == 0, 1e-8, std)
            sequence = (sequence - mean) / std
        else:
            # Simple min-max normalization
            min_val = np.min(sequence, axis=0, keepdims=True)
            max_val = np.max(sequence, axis=0, keepdims=True)
            range_val = max_val - min_val
            range_val = np.where(range_val == 0, 1e-8, range_val)
            sequence = (sequence - min_val) / range_val

        return self.predict(sequence)


def load_model_for_inference(
    model_path: str,
    model_type: str,
    sequence_length: int,
    n_features: int = 6,
    idx_to_class: Optional[Dict[int, str]] = None,
) -> GesturePredictor:
    """Load a trained model for inference.

    Parameters
    ----------
    model_path : str
        Path to the saved model file (.h5 or .keras).
    model_type : str
        Type of model: 'mlp', 'cnn1d', 'lstm', 'gru', or 'cnn_lstm'.
    sequence_length : int
        Number of timesteps the model expects.
    n_features : int, default=6
        Number of IMU features.
    idx_to_class : dict, optional
        Mapping from class index to class name.

    Returns
    -------
    predictor : GesturePredictor
        Initialized predictor ready for use.
    """
    import tensorflow as tf

    # Load the model
    model = tf.keras.models.load_model(model_path)

    # Build predictor
    predictor = GesturePredictor(
        model=model,
        model_type=model_type,
        sequence_length=sequence_length,
        n_features=n_features,
        idx_to_class=idx_to_class,
    )

    return predictor


def quick_predict(
    model,
    model_type: str,
    sequence: np.ndarray,
    sequence_length: int,
    n_features: int = 6,
) -> Dict[str, any]:
    """Quick prediction function for simple use cases.

    Parameters
    ----------
    model : tf.keras.Model
        Trained model.
    model_type : str
        Model type string.
    sequence : np.ndarray
        Input sequence of shape (n_timesteps, n_features).
    sequence_length : int
        Expected sequence length.
    n_features : int, default=6
        Number of features.

    Returns
    -------
    dict
        Prediction result.
    """
    predictor = GesturePredictor(
        model=model,
        model_type=model_type,
        sequence_length=sequence_length,
        n_features=n_features,
    )
    return predictor.predict(sequence)


__all__ = [
    "GesturePredictor",
    "load_model_for_inference",
    "quick_predict",
]
