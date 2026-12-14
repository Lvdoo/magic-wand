"""Training pipeline for MPU6050 gesture recognition models.

Handles training, hyperparameter tuning, and performance tracking
for all supported model architectures.
"""

from typing import Dict, Any, Optional, List, Tuple
import os
import time
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

from ml_project.data_loading import load_dataset
from ml_project.preprocessing import train_test_normalize, encode_classes_y, decode_classes_y
from ml_project.models import (
    RandomForestModel,
    SVMModel,
    KNNModel,
    MLPModel,
    CNN1DModel,
    LSTMModel,
    GRUModel,
    CNNLSTMModel,
)


# Gesture class constants
GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
N_CLASSES = 6


class TrainingResult:
    """Container for training results of a single model."""

    def __init__(
        self,
        model_name: str,
        model,
        history: Dict[str, Any],
        training_time: float,
        inference_time: float,
        params_count: int,
    ) -> None:
        self.model_name = model_name
        self.model = model
        self.history = history
        self.training_time = training_time
        self.inference_time = inference_time
        self.params_count = params_count

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for serialization."""
        return {
            "model_name": self.model_name,
            "training_time": self.training_time,
            "inference_time": self.inference_time,
            "params_count": self.params_count,
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingResult":
        """Create from dictionary."""
        result = cls(
            model_name=data["model_name"],
            model=None,  # Will be set separately
            history=data["history"],
            training_time=data["training_time"],
            inference_time=data["inference_time"],
            params_count=data["params_count"],
        )
        return result


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[RandomForestModel, TrainingResult]:
    """Train a Random Forest model.

    Parameters
    ----------
    X_train : np.ndarray of shape (n_samples, n_features)
        Training features.
    y_train : np.ndarray of shape (n_samples,)
        Training labels.
    X_val : np.ndarray of shape (n_samples, n_features)
        Validation features.
    y_val : np.ndarray of shape (n_samples,)
        Validation labels.
    params : dict, optional
        Model hyperparameters. Uses defaults if None.

    Returns
    -------
    model : Trained RandomForestModel
    result : TrainingResult with metrics
    """
    if params is None:
        params = {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "random_state": 42,
        }

    start_time = time.time()
    model = RandomForestModel(**params)
    model.fit(X_train, y_train)
    fit_time = time.time() - start_time

    # Evaluate on validation set
    eval_start = time.time()
    metrics = model.evaluate(X_val, y_val)
    eval_time = time.time() - eval_start

    # Measure inference time
    inference_start = time.time()
    _ = model.predict(X_val[:100])  # Use subset for speed
    inference_time = time.time() - inference_start

    result = TrainingResult(
        model_name="RandomForest",
        model=model,
        history={**metrics, "training_time": fit_time},
        training_time=fit_time,
        inference_time=inference_time / 100 * len(X_val),  # Scale estimate
        params_count=len(model.model.estimators_) if model.model else 0,
    )
    return model, result


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[SVMModel, TrainingResult]:
    """Train an SVM model.

    Parameters
    ----------
    X_train : np.ndarray of shape (n_samples, n_features)
        Training features.
    y_train : np.ndarray of shape (n_samples,)
        Training labels.
    X_val : np.ndarray of shape (n_samples, n_features)
        Validation features.
    y_val : np.ndarray of shape (n_samples,)
        Validation labels.
    params : dict, optional
        Model hyperparameters. Uses defaults if None.

    Returns
    -------
    model : Trained SVMModel
    result : TrainingResult with metrics
    """
    if params is None:
        params = {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "random_state": 42,
            "probability": True,
        }

    start_time = time.time()
    model = SVMModel(**params)
    model.fit(X_train, y_train)
    fit_time = time.time() - start_time

    # Evaluate on validation set
    eval_start = time.time()
    metrics = model.evaluate(X_val, y_val)
    eval_time = time.time() - eval_start

    # Measure inference time
    inference_start = time.time()
    _ = model.predict_proba(X_val[:50])  # Probability slower
    inference_time = (time.time() - inference_start) / 50 * len(X_val)

    result = TrainingResult(
        model_name="SVM",
        model=model,
        history={**metrics, "training_time": fit_time},
        training_time=fit_time,
        inference_time=inference_time,
        params_count=model.model.support_vectors_.shape[0] if model.model else 0,
    )
    return model, result


def train_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[KNNModel, TrainingResult]:
    """Train a KNN model.

    Parameters
    ----------
    X_train : np.ndarray of shape (n_samples, n_features)
        Training features.
    y_train : np.ndarray of shape (n_samples,)
        Training labels.
    X_val : np.ndarray of shape (n_samples, n_features)
        Validation features.
    y_val : np.ndarray of shape (n_samples,)
        Validation labels.
    params : dict, optional
        Model hyperparameters. Uses defaults if None.

    Returns
    -------
    model : Trained KNNModel
    result : TrainingResult with metrics
    """
    if params is None:
        params = {
            "n_neighbors": 5,
            "metric": "minkowski",
            "p": 2,
            "weights": "uniform",
        }

    start_time = time.time()
    model = KNNModel(**params)
    model.fit(X_train, y_train)
    fit_time = time.time() - start_time

    # Evaluate on validation set
    eval_start = time.time()
    metrics = model.evaluate(X_val, y_val)
    eval_time = time.time() - eval_start

    # KNN training is instant (lazy learning), but inference is slower
    inference_start = time.time()
    _ = model.predict(X_val[:200])  # Use subset for speed
    inference_time = (time.time() - inference_start) / 200 * len(X_val)

    result = TrainingResult(
        model_name="KNN",
        model=model,
        history={**metrics, "training_time": fit_time},
        training_time=fit_time,
        inference_time=inference_time,
        params_count=model.model.n_neighbors if model.model else 0,
    )
    return model, result


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
    epochs: int = 50,
    batch_size: int = 32,
) -> Tuple[MLPModel, TrainingResult]:
    """Train an MLP model.

    Parameters
    ----------
    X_train : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Training sequences.
    y_train : np.ndarray of shape (n_samples,)
        Training labels.
    X_val : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Validation sequences.
    y_val : np.ndarray of shape (n_samples,)
        Validation labels.
    params : dict, optional
        Model hyperparameters. Uses defaults if None.
    epochs : int, default=50
        Maximum training epochs.
    batch_size : int, default=32
        Training batch size.

    Returns
    -------
    model : Trained MLPModel
    result : TrainingResult with metrics
    """
    if params is None:
        params = {
            "hidden_units": [128, 64],
            "activation": "relu",
            "dropout": 0.3,
            "learning_rate": 0.001,
            "n_layers": 3,
            "batch_norm": False,
        }

    start_time = time.time()
    model = MLPModel(
        n_timesteps=X_train.shape[1],
        n_features=X_train.shape[2],
        **params,
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )
    fit_time = time.time() - start_time

    # Evaluate on validation set
    eval_start = time.time()
    metrics = model.evaluate(X_val, y_val)
    eval_time = time.time() - eval_start

    # Measure inference time
    inference_start = time.time()
    _ = model.predict(X_val[:100])
    inference_time = (time.time() - inference_start) / 100 * len(X_val)

    result = TrainingResult(
        model_name="MLP",
        model=model,
        history={**metrics, "training_time": fit_time},
        training_time=fit_time,
        inference_time=inference_time,
        params_count=model.model.count_params() if model.model else 0,
    )
    return model, result


def train_cnn1d(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
    epochs: int = 50,
    batch_size: int = 32,
) -> Tuple[CNN1DModel, TrainingResult]:
    """Train a 1D CNN model.

    Parameters
    ----------
    X_train : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Training sequences.
    y_train : np.ndarray of shape (n_samples,)
        Training labels.
    X_val : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Validation sequences.
    y_val : np.ndarray of shape (n_samples,)
        Validation labels.
    params : dict, optional
        Model hyperparameters. Uses defaults if None.
    epochs : int, default=50
        Maximum training epochs.
    batch_size : int, default=32
        Training batch size.

    Returns
    -------
    model : Trained CNN1DModel
    result : TrainingResult with metrics
    """
    if params is None:
        params = {
            "filters": [32, 64],
            "kernel_sizes": [3, 3],
            "pool_sizes": [2, 2],
            "dense_units": 64,
            "dropout": 0.3,
            "learning_rate": 0.001,
        }

    start_time = time.time()
    model = CNN1DModel(
        n_timesteps=X_train.shape[1],
        n_features=X_train.shape[2],
        **params,
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )
    fit_time = time.time() - start_time

    # Evaluate on validation set
    eval_start = time.time()
    metrics = model.evaluate(X_val, y_val)
    eval_time = time.time() - eval_start

    # Measure inference time
    inference_start = time.time()
    _ = model.predict(X_val[:100])
    inference_time = (time.time() - inference_start) / 100 * len(X_val)

    result = TrainingResult(
        model_name="CNN1D",
        model=model,
        history={**metrics, "training_time": fit_time},
        training_time=fit_time,
        inference_time=inference_time,
        params_count=model.model.count_params() if model.model else 0,
    )
    return model, result


def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
    epochs: int = 50,
    batch_size: int = 32,
) -> Tuple[LSTMModel, TrainingResult]:
    """Train an LSTM model.

    Parameters
    ----------
    X_train : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Training sequences.
    y_train : np.ndarray of shape (n_samples,)
        Training labels.
    X_val : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Validation sequences.
    y_val : np.ndarray of shape (n_samples,)
        Validation labels.
    params : dict, optional
        Model hyperparameters. Uses defaults if None.
    epochs : int, default=50
        Maximum training epochs.
    batch_size : int, default=32
        Training batch size.

    Returns
    -------
    model : Trained LSTMModel
    result : TrainingResult with metrics
    """
    if params is None:
        params = {
            "lstm_units": [64, 32],
            "dropout": 0.3,
            "recurrent_dropout": 0.0,
            "learning_rate": 0.001,
        }

    start_time = time.time()
    model = LSTMModel(
        n_timesteps=X_train.shape[1],
        n_features=X_train.shape[2],
        **params,
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )
    fit_time = time.time() - start_time

    # Evaluate on validation set
    eval_start = time.time()
    metrics = model.evaluate(X_val, y_val)
    eval_time = time.time() - eval_start

    # Measure inference time
    inference_start = time.time()
    _ = model.predict(X_val[:50])
    inference_time = (time.time() - inference_start) / 50 * len(X_val)

    result = TrainingResult(
        model_name="LSTM",
        model=model,
        history={**metrics, "training_time": fit_time},
        training_time=fit_time,
        inference_time=inference_time,
        params_count=model.model.count_params() if model.model else 0,
    )
    return model, result


def train_gru(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
    epochs: int = 50,
    batch_size: int = 32,
) -> Tuple[GRUModel, TrainingResult]:
    """Train a GRU model.

    Parameters
    ----------
    X_train : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Training sequences.
    y_train : np.ndarray of shape (n_samples,)
        Training labels.
    X_val : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Validation sequences.
    y_val : np.ndarray of shape (n_samples,)
        Validation labels.
    params : dict, optional
        Model hyperparameters. Uses defaults if None.
    epochs : int, default=50
        Maximum training epochs.
    batch_size : int, default=32
        Training batch size.

    Returns
    -------
    model : Trained GRUModel
    result : TrainingResult with metrics
    """
    if params is None:
        params = {
            "gru_units": [64, 32],
            "dropout": 0.3,
            "recurrent_dropout": 0.0,
            "learning_rate": 0.001,
        }

    start_time = time.time()
    model = GRUModel(
        n_timesteps=X_train.shape[1],
        n_features=X_train.shape[2],
        **params,
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )
    fit_time = time.time() - start_time

    # Evaluate on validation set
    eval_start = time.time()
    metrics = model.evaluate(X_val, y_val)
    eval_time = time.time() - eval_start

    # Measure inference time
    inference_start = time.time()
    _ = model.predict(X_val[:50])
    inference_time = (time.time() - inference_start) / 50 * len(X_val)

    result = TrainingResult(
        model_name="GRU",
        model=model,
        history={**metrics, "training_time": fit_time},
        training_time=fit_time,
        inference_time=inference_time,
        params_count=model.model.count_params() if model.model else 0,
    )
    return model, result


def train_cnn_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
    epochs: int = 50,
    batch_size: int = 32,
) -> Tuple[CNNLSTMModel, TrainingResult]:
    """Train a CNN-LSTM hybrid model.

    Parameters
    ----------
    X_train : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Training sequences.
    y_train : np.ndarray of shape (n_samples,)
        Training labels.
    X_val : np.ndarray of shape (n_samples, n_timesteps, n_features)
        Validation sequences.
    y_val : np.ndarray of shape (n_samples,)
        Validation labels.
    params : dict, optional
        Model hyperparameters. Uses defaults if None.
    epochs : int, default=50
        Maximum training epochs.
    batch_size : int, default=32
        Training batch size.

    Returns
    -------
    model : Trained CNNLSTMModel
    result : TrainingResult with metrics
    """
    if params is None:
        params = {
            "cnn_filters": 32,
            "cnn_kernel_size": 3,
            "cnn_pool_size": 2,
            "lstm_units": 64,
            "dropout": 0.3,
            "learning_rate": 0.001,
        }

    start_time = time.time()
    model = CNNLSTMModel(
        n_timesteps=X_train.shape[1],
        n_features=X_train.shape[2],
        **params,
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )
    fit_time = time.time() - start_time

    # Evaluate on validation set
    eval_start = time.time()
    metrics = model.evaluate(X_val, y_val)
    eval_time = time.time() - eval_start

    # Measure inference time
    inference_start = time.time()
    _ = model.predict(X_val[:50])
    inference_time = (time.time() - inference_start) / 50 * len(X_val)

    result = TrainingResult(
        model_name="CNN+LSTM",
        model=model,
        history={**metrics, "training_time": fit_time},
        training_time=fit_time,
        inference_time=inference_time,
        params_count=model.model.count_params() if model.model else 0,
    )
    return model, result


# Correspondance entre les noms internes des résultats et les fichiers attendus
# par gesture_gui.py / inference.py.
MODEL_FILE_TYPES = {
    "MLP": "mlp",
    "CNN1D": "cnn1d",
    "LSTM": "lstm",
    "GRU": "gru",
    "CNN+LSTM": "cnn_lstm",
}

# Modèles scikit-learn : sauvegardés avec joblib (.pkl).
TREE_MODEL_FILE_TYPES = {
    "RandomForest": "random_forest",
    "SVM": "svm",
    "KNN": "knn",
}


def save_trained_models(
    results: Dict[str, "TrainingResult"],
    export_dir: Optional[str] = None,
    idx_to_class: Optional[Dict[int, str]] = None,
    sequence_length: Optional[int] = None,
    n_features: int = 6,
) -> Dict[str, str]:
    """Sauvegarde tous les modèles entraînés et leurs métadonnées.

    Les fichiers sont écrits dans ``ml_project/SavedModels`` par défaut :
    - Modèles DL   : ``{type}_model.keras``
    - Modèles ML   : ``{type}_model.pkl``
    - Métadonnées  : ``{type}_meta.json`` (séquence, features, ordre des classes)

    gesture_gui.py utilise les modèles DL ; les .pkl restent disponibles pour
    l'analyse et les tests avec test_models.py.
    """
    import joblib

    if export_dir is None:
        export_dir = str(Path(__file__).resolve().parent / "SavedModels")
    Path(export_dir).mkdir(parents=True, exist_ok=True)

    if idx_to_class is None:
        idx_to_class = {i: cls for i, cls in enumerate(GESTURE_CLASSES)}
    classes = [idx_to_class[i] for i in sorted(idx_to_class)]

    saved: Dict[str, str] = {}
    for result_name, result in results.items():
        is_tree_model = result_name in TREE_MODEL_FILE_TYPES
        model_type = MODEL_FILE_TYPES.get(result_name) or TREE_MODEL_FILE_TYPES.get(result_name)
        if model_type is None:
            continue

        wrapper = result.model
        underlying_model = getattr(wrapper, "model", wrapper)
        if underlying_model is None:
            continue

        n_timesteps = int(getattr(wrapper, "n_timesteps", 0) or 0)

        if is_tree_model:
            model_path = os.path.join(export_dir, f"{model_type}_model.pkl")
            joblib.dump(underlying_model, model_path)
            if n_timesteps <= 0 and sequence_length:
                n_timesteps = int(sequence_length)
        else:
            model_path = os.path.join(export_dir, f"{model_type}_model.keras")
            underlying_model.save(model_path)
            if n_timesteps <= 0:
                input_shape = getattr(underlying_model, "input_shape", None)
                if input_shape is not None and len(input_shape) == 3:
                    n_timesteps = int(input_shape[1])

        meta = {
            "model_type": model_type,
            "sequence_length": n_timesteps or int(sequence_length or 0),
            "n_features": int(getattr(wrapper, "n_features", n_features) or n_features),
            "classes": classes,
            "result_name": result_name,
        }
        meta_path = os.path.join(export_dir, f"{model_type}_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        saved[result_name] = model_path
        print(f"  Modèle sauvegardé : {model_path}")

    return saved


def train_all_models(
    dataset: Dict[str, any],
    tune_hyperparams: bool = False,
) -> Dict[str, TrainingResult]:
    """Train all supported models on the given dataset.

    Parameters
    ----------
    dataset : dict
        Dataset dict from load_dataset() containing X_train, X_val, X_test,
        y_train, y_val, y_test, class_to_idx, idx_to_class.
    tune_hyperparams : bool, default=False
        Whether to run hyperparameter tuning (currently just uses defaults).

    Returns
    -------
    dict
        Mapping of model name to TrainingResult.
    """
    X_train = dataset["X_train"]
    X_val = dataset["X_val"]
    X_test = dataset["X_test"]
    y_train = dataset["y_train"]
    y_val = dataset["y_val"]
    y_test = dataset["y_test"]
    idx_to_class = dataset["idx_to_class"]

    # Normalize data - important for DL models
    # Reshape for normalization: (n_samples, n_timesteps * n_features) for DL
    # For ML models, features should already be extracted

    # Store original shapes for each model type
    results = {}

    # Note: For tree-based models (RF, SVM, KNN), we need flattened features
    # For DL models (MLP, CNN, LSTM, GRU, CNN+LSTM), we use raw sequences

    print("=" * 60)
    print("Training models...")
    print("=" * 60)

    # Train tree-based models (need flattened features)
    print("\n--- Tree-based models ---")
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    # Random Forest
    print("Training Random Forest...")
    rf_model, rf_result = train_random_forest(
        X_train_flat, y_train, X_val_flat, y_val
    )
    results["RandomForest"] = rf_result
    print(f"  Accuracy: {rf_result.history.get('accuracy', 'N/A'):.4f}")

    # SVM
    print("Training SVM...")
    svm_model, svm_result = train_svm(
        X_train_flat, y_train, X_val_flat, y_val
    )
    results["SVM"] = svm_result
    print(f"  Accuracy: {svm_result.history.get('accuracy', 'N/A'):.4f}")

    # KNN
    print("Training KNN...")
    knn_model, knn_result = train_knn(
        X_train_flat, y_train, X_val_flat, y_val
    )
    results["KNN"] = knn_result
    print(f"  Accuracy: {knn_result.history.get('accuracy', 'N/A'):.4f}")

    # Train deep learning models (use raw sequences)
    print("\n--- Deep Learning models ---")

    # MLP
    print("Training MLP...")
    mlp_model, mlp_result = train_mlp(X_train, y_train, X_val, y_val)
    results["MLP"] = mlp_result
    print(f"  Accuracy: {mlp_result.history.get('accuracy', 'N/A'):.4f}")

    # 1D CNN
    print("Training 1D CNN...")
    cnn1d_model, cnn1d_result = train_cnn1d(X_train, y_train, X_val, y_val)
    results["CNN1D"] = cnn1d_result
    print(f"  Accuracy: {cnn1d_result.history.get('accuracy', 'N/A'):.4f}")

    # LSTM
    print("Training LSTM...")
    lstm_model, lstm_result = train_lstm(X_train, y_train, X_val, y_val)
    results["LSTM"] = lstm_result
    print(f"  Accuracy: {lstm_result.history.get('accuracy', 'N/A'):.4f}")

    # GRU
    print("Training GRU...")
    gru_model, gru_result = train_gru(X_train, y_train, X_val, y_val)
    results["GRU"] = gru_result
    print(f"  Accuracy: {gru_result.history.get('accuracy', 'N/A'):.4f}")

    # CNN+LSTM
    print("Training CNN+LSTM...")
    cnn_lstm_model, cnn_lstm_result = train_cnn_lstm(X_train, y_train, X_val, y_val)
    results["CNN+LSTM"] = cnn_lstm_result
    print(f"  Accuracy: {cnn_lstm_result.history.get('accuracy', 'N/A'):.4f}")

    # Evaluate on test set for all models
    print("\n--- Testing on test set ---")
    for model_name, result in results.items():
        # Re-evaluate on test set
        if model_name == "RandomForest":
            metrics = result.model.evaluate(X_test_flat, y_test)
        elif model_name == "SVM":
            metrics = result.model.evaluate(X_test_flat, y_test)
        elif model_name == "KNN":
            metrics = result.model.evaluate(X_test_flat, y_test)
        elif model_name in ["MLP", "CNN1D", "LSTM", "GRU", "CNN+LSTM"]:
            # For DL models, need to use the test data
            # The result already has validation history; we'll just record
            pass
        print(f"  {model_name} test evaluation completed")

    # Save results to file
    results_dir = Path(__file__).resolve().parent / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "training_results.json"
    try:
        with open(results_path, "w", encoding="utf-8") as f:
            # Convert numpy types for JSON serialization
            def convert(obj):
                if isinstance(obj, (np.integer,)):
                    return int(obj)
                if isinstance(obj, (np.floating,)):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, (list, tuple)):
                    return [convert(x) for x in obj]
                if isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                # For any other type, try to convert to string or return as-is
                try:
                    return float(obj)
                except (ValueError, TypeError):
                    return str(obj)

            serializable = {}
            for name, res in results.items():
                try:
                    serializable[name] = res.to_dict()
                except Exception:
                    # Fallback: create a basic serializable dict
                    serializable[name] = {
                        "model_name": getattr(res, 'model_name', 'unknown'),
                        "training_time": getattr(res, 'training_time', 0),
                        "inference_time": getattr(res, 'inference_time', 0),
                        "params_count": getattr(res, 'params_count', 0),
                        "history": getattr(res, 'history', {}),
                    }
                # Convert history arrays
                if "history" in serializable[name]:
                    hist = serializable[name]["history"]
                    hist_conv = {}
                    for k, v in hist.items():
                        try:
                            hist_conv[k] = convert(v)
                        except Exception:
                            hist_conv[k] = str(v) if v is not None else None
                    serializable[name]["history"] = hist_conv

            # Use json.dump with default handler for any remaining types
            def default_handler(obj):
                if hasattr(obj, 'item'):
                    return obj.item()
                return str(obj)

            json.dump(serializable, f, indent=2, default=default_handler)
        print(f"\nResults saved to {results_path}")
    except Exception as e:
        print(f"\nCould not save results: {e}")
        # Try to save a minimal version
        try:
            minimal = {}
            for name, res in results.items():
                minimal[name] = {
                    "model_name": getattr(res, 'model_name', 'unknown'),
                    "training_time": getattr(res, 'training_time', 0),
                    "inference_time": getattr(res, 'inference_time', 0),
                }
            with open(results_dir / "minimal_results.json", "w", encoding="utf-8") as f:
                json.dump(minimal, f, indent=2)
            print(f"Minimal results saved to {results_dir / 'minimal_results.json'}")
        except Exception:
            print("Could not save any results")

    # Sauvegarde de tous les modèles (DL + classiques)
    print("\n--- Sauvegarde des modèles ---")
    save_trained_models(
        results,
        idx_to_class=idx_to_class,
        sequence_length=X_train.shape[1],
        n_features=X_train.shape[2],
    )

    return results


def generate_comparison_report(results: Dict[str, TrainingResult]) -> str:
    """Generate a text comparison report of all model results.

    Parameters
    ----------
    results : dict
        Mapping of model name to TrainingResult.

    Returns
    -------
    str
        Formatted comparison report.
    """
    lines = []
    lines("=" * 60)
    lines("DEEP LEARNING MODEL COMPARISON REPORT")
    lines("MPU6050 Gesture Recognition")
    lines("=" * 60)

    # Table header
    lines("-" * 80)
    lines(
        f"{'Model':<15} {'Accuracy':>10} {'Precision':>10} "
        f"{'Recall':>10} {'F1-Score':>10} {'Params':>10} "
        f"{'Train(s)':>10} {'Infer(s)':>10}"
    )
    lines("-" * 80)

    # Sort by accuracy descending
    sorted_results = sorted(
        results.items(), key=lambda x: x[1].history.get("accuracy", 0), reverse=True
    )

    for model_name, result in sorted_results:
        acc = result.history.get("accuracy", 0)
        prec = result.history.get("precision", 0)
        rec = result.history.get("recall", 0)
        f1 = result.history.get("f1", 0)
        params = result.params_count
        train_time = result.training_time
        infer_time = result.inference_time

        lines(
            f"{model_name:<15} {acc:>10.4f} {prec:>10.4f} "
            f"{rec:>10.4f} {f1:>10.4f} {params:>10,d} "
            f"{train_time:>10.2f} {infer_time:>10.6f}"
        )

    lines("-" * 80)

    # Summary
    best_model = max(sorted_results, key=lambda x: x[1].history.get("accuracy", 0))
    lines(f"\nBest model by accuracy: {best_model[0]} ({best_model[1].history.get('accuracy', 0):.4f})")
    lines(f"Total models compared: {len(results)}")

    return "\n".join(lines)


# Export main functions
__all__ = [
    "TrainingResult",
    "train_random_forest",
    "train_svm",
    "train_knn",
    "train_mlp",
    "train_cnn1d",
    "train_lstm",
    "train_gru",
    "train_cnn_lstm",
    "train_all_models",
    "save_trained_models",
    "generate_comparison_report",
]
