"""K-Nearest Neighbors classifier for MPU6050 gesture recognition.

KNN is a simple instance-based learning method. Works well with normalized
feature vectors but requires careful choice of k and distance metric.

Note: KNN prediction can be slow for large datasets since it requires
computing distances to all training samples at inference time.
"""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from ..preprocessing import encode_classes_y, decode_classes_y


class KNNModel:
    """K-Nearest Neighbors classifier for gesture recognition.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of k nearest neighbors to use.
    metric : str, default="minkowski"
        Distance metric function.
    p : int, default=2
        Parameter for the minkowski distance metric (1=manhattan, 2=euclidean).
    weights : str, default="uniform"
        Weight function used in prediction ('uniform' or 'distance').
    algorithm : str, default="auto"
        Algorithm used to compute the nearest neighbors.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: str = "minkowski",
        p: int = 2,
        weights: str = "uniform",
        algorithm: str = "auto",
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.p = p
        self.weights = weights
        self.algorithm = algorithm
        self.model: Optional[KNeighborsClassifier] = None
        self.history: Dict[str, Any] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNModel":
        """Train the KNN model.

        Note: KNN is a lazy learner - training simply stores the data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Feature matrix.
        y : np.ndarray of shape (n_samples,)
            Integer class labels.
        """
        self.model = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            metric=self.metric,
            p=self.p,
            weights=self.weights,
            algorithm=self.algorithm,
        )
        self.model.fit(X, y)
        self.history["training_time"] = None  # Instant training
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
            Predicted class labels.
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet. Call fit() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Predict class probabilities for X."""
        if self.model is None:
            raise RuntimeError("Model not trained yet.")
        return self.model.predict_proba(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Evaluate model performance.

        Returns dict with accuracy, precision, recall, f1-score.
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet.")

        y_pred = self.predict(X)
        accuracy = accuracy_score(y, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, y_pred, average="weighted", zero_division=0
        )
        per_class = precision_recall_fscore_support(
            y, y_pred, average=None, zero_division=0
        )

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
        return {
            "model_type": "KNN",
            "n_neighbors": self.n_neighbors,
            "metric": self.metric,
            "p": self.p,
            "weights": self.weights,
            "algorithm": self.algorithm,
            "n_parameters": self.model.n_neighbors if self.model else 0,
        }


GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
