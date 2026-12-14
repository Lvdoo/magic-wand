"""Support Vector Machine classifier for MPU6050 gesture recognition.

SVM with RBF kernel works well for high-dimensional feature spaces.
Can use different kernels (linear, polynomial, RBF) depending on data.

Note: SVM does not scale well to large datasets (O(n^2) or O(n^3) training).
For our dataset (~600 recordings * 200 timesteps), feature extraction is recommended.
"""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

from ..preprocessing import encode_classes_y, decode_classes_y


class SVMModel:
    """SVM classifier for gesture recognition.

    Parameters
    ----------
    kernel : str, default="rbf"
        Kernel type to be used in the algorithm.
    C : float, default=1.0
        Regularization parameter. Larger values specify stricter criteria.
    gamma : str or float, default="scale"
        Kernel coefficient for 'rbf', 'poly', and 'sigmoid'.
    random_state : int, default=42
        Random seed for reproducibility.
    probability : bool, default=False
        Whether to enable probability estimation (affects predict_proba).
    """

    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 1.0,
        gamma: str = "scale",
        random_state: int = 42,
        probability: bool = False,
    ) -> None:
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.random_state = random_state
        self.probability = probability
        self.model: Optional[SVC] = None
        self.history: Dict[str, Any] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMModel":
        """Train the SVM model.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Feature matrix.
        y : np.ndarray of shape (n_samples,)
            Integer class labels.
        """
        self.model = SVC(
            kernel=self.kernel,
            C=self.C,
            gamma=self.gamma,
            random_state=self.random_state,
            probability=self.probability,
        )
        self.model.fit(X, y)
        self.history["training_time"] = None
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
        """Predict class probabilities for X.

        Only works if probability=True was set in the constructor.
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet.")
        if not self.probability:
            raise RuntimeError(
                "Probability enabled during initialization. "
                "Set probability=True when creating the model."
            )
        return self.model.predict_proba(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Evaluate model performance.

        Returns dict with accuracy, precision, recall, f1-score.
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet.")

        y_pred = self.predict(X)
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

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
            "model_type": "SVM",
            "kernel": self.kernel,
            "C": self.C,
            "gamma": self.gamma,
            "probability": self.probability,
            "n_parameters": self.model.support_vectors_.shape[0] if self.model else 0,
        }


GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
