"""Data preprocessing for MPU6050 gesture recognition."""

import numpy as np
from typing import Tuple, Optional, Dict


def normalize_data(
    X: np.ndarray,
    method: str = "z-score",
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize input data.

    Supports:
    - 'z-score': (x - mean) / std, computed from training data
    - 'min-max': (x - min) / (max - min)
    - 'none': no normalization

    Important: To avoid data leakage, fit on training data only,
    then transform validation/test data using the same parameters.

    Args:
        X: Input data of shape (n_samples, n_timesteps, n_features)
        method: Normalization method ('z-score', 'min-max', 'none')
        mean: Pre-computed mean (for transforming, not fitting)
        std: Pre-computed std (for transforming, not fitting)

    Returns:
        X_normalized: Normalized data
        mean: Computed mean (if fitting)
        std: Computed std (if fitting)
    """
    if method == "none":
        return X, np.zeros(X.shape[-1]), np.ones(X.shape[-1])

    if method == "z-score":
        mean = np.mean(X, axis=(0, 1), keepdims=True)  # per-axis over all timesteps and samples
        std = np.std(X, axis=(0, 1), keepdims=True)
        # Avoid division by zero
        std = np.where(std == 0, 1e-8, std)
        X_normalized = (X - mean) / std
        return X_normalized, mean[0], std[0]  # squeeze the batch dim

    if method == "min-max":
        min_val = np.min(X, axis=(0, 1), keepdims=True)
        max_val = np.max(X, axis=(0, 1), keepdims=True)
        range_val = max_val - min_val
        range_val = np.where(range_val == 0, 1e-8, range_val)
        X_normalized = (X - min_val) / range_val
        return X_normalized, min_val[0], range_val[0]

    raise ValueError(f"Unknown normalization method: {method}")


def denormalize_data(
    X_normalized: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Denormalize data back to original scale."""
    return X_normalized * std + mean


def train_test_normalize(
    X_train: np.ndarray,
    X_test: np.ndarray,
    method: str = "z-score",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize training and test data without leakage.

    Fits normalization on training data only, then transforms both.

    Returns:
        X_train_norm, X_test_norm, mean, std (or min/range for min-max)
    """
    if method == "z-score":
        mean = np.mean(X_train, axis=(0, 1), keepdims=True)
        std = np.std(X_train, axis=(0, 1), keepdims=True)
        std = np.where(std == 0, 1e-8, std)

        X_train_norm = (X_train - mean) / std
        X_test_norm = (X_test - mean) / std
        return X_train_norm, X_test_norm, mean, std

    raise ValueError(f"Unsupported normalization for leakage prevention: {method}")


def encode_classes_y(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Encode class labels as one-hot vectors or integer indices.

    For compatibility with various model architectures.

    Returns:
        y_encoded: Integer labels (0 to n_classes-1)
    """
    # Return integer labels; models can convert to one-hot internally
    return y.astype(np.int64)


def decode_classes_y(y_encoded: np.ndarray, idx_to_class: Dict[int, str]) -> np.ndarray:
    """Decode integer labels back to class names."""
    return np.array([idx_to_class.get(int(i), "unknown") for i in y_encoded.flatten()]).reshape(y_encoded.shape)


# Alias for backwards compatibility
np_max = np.max
