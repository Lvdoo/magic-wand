"""Evaluation metrics and tools for MPU6050 gesture recognition."""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import json
import os
from datetime import datetime

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)


GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "weighted",
) -> Dict[str, float]:
    """Compute standard classification metrics.

    Parameters
    ----------
    y_true : np.ndarray of shape (n_samples,)
        True class labels (integers).
    y_pred : np.ndarray of shape (n_samples,)
        Predicted class labels (integers).
    average : str, default="weighted"
        averaging strategy for precision/recall/f1.

    Returns
    -------
    metrics : dict
        Dictionary with accuracy, precision, recall, f1-score.
    """
    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )

    per_class = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    per_class_dict = {}
    for i, cls in enumerate(GESTURE_CLASSES):
        if i < len(per_class[0]):
            per_class_dict[cls] = {
                "precision": float(per_class[0][i]),
                "recall": float(per_class[1][i]),
                "f1": float(per_class[2][i]),
                "support": int(per_class[3][i]) if i < len(per_class[3]) else 0,
            }

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "per_class": per_class_dict,
        "support": int(support),
    }

    return metrics


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute per-class metrics (unweighted)."""

    if class_names is None:
        class_names = GESTURE_CLASSES

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    results = {}
    for i, cls in enumerate(class_names):
        if i < len(precision):
            results[cls] = {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]) if i < len(support) else 0,
            }

    return results


def generate_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    normalize: bool = False,
) -> Tuple[np.ndarray, Dict[str, Dict[str, float]]]:
    """Generate confusion matrix.

    Returns the matrix and optionally normalized version.
    """
    if class_names is None:
        class_names = GESTURE_CLASSES

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

    # Also return per-class accuracy (diagonal / row total)
    row_sums = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_accuracies = cm.diagonal() / row_sums * 100
    row_accuracies = np.nan_to_num(row_accuracies)

    return cm, {"normalized": normalize, "per_class_accuracy": dict(zip(class_names, row_accuracies))}


def save_evaluation_results(
    results: Dict[str, Dict[str, float]],
    output_dir: str = "ml_project/Results",
    prefix: str = "evaluation",
) -> str:
    """Save evaluation results to JSON file.

    Parameters
    ----------
    results : dict
        Dictionary mapping model name to metrics dict.
    output_dir : str, default="ml_project/Results"
        Directory to save results.
    prefix : str, default="evaluation"
        Filename prefix.

    Returns
    -------
    str
        Path to saved file.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)

    serializable = {}
    for model_name, metrics in results.items():
        serializable[model_name] = {}
        for key, value in metrics.items():
            if isinstance(value, float):
                serializable[model_name][key] = round(value, 4)
            elif isinstance(value, dict):
                serializable[model_name][key] = {
                    k: round(v, 4) if isinstance(v, float) else v
                    for k, v in value.items()
                }
            else:
                serializable[model_name][key] = value

    with open(filepath, "w") as f:
        json.dump(serializable, f, indent=2)

    return filepath


def load_evaluation_results(
    input_dir: str = "ml_project/Results",
    pattern: str = "evaluation_*.json",
) -> Dict[str, Dict[str, float]]:
    """Load evaluation results from JSON files.

    Parameters
    ----------
    input_dir : str, default="ml_project/Results"
        Directory to read results from.
    pattern : str, default="evaluation_*.json"
        Glob pattern for result files.

    Returns
    -------
    dict
        Dictionary mapping model name to metrics dict.
    """
    import glob

    files = glob.glob(os.path.join(input_dir, pattern))
    results = {}

    for filepath in files:
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            # Extract model name from filename
            basename = os.path.basename(filepath)
            # Remove prefix and timestamp
            model_name = basename.replace("evaluation_", "").replace(".json", "")
            results[model_name] = data
        except Exception as e:
            print(f"Could not load {filepath}: {e}")

    return results


def generate_classification_report_text(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> str:
    """Generate a scikit-learn style classification report text."""
    if class_names is None:
        class_names = GESTURE_CLASSES

    report = classification_report(
        y_true, y_pred, labels=range(len(class_names)), target_names=class_names, zero_division=0
    )
    return report


__all__ = [
    "compute_metrics",
    "compute_per_class_metrics",
    "generate_confusion_matrix",
    "save_evaluation_results",
    "load_evaluation_results",
    "generate_classification_report_text",
]
