"""Comparison tools for MPU6050 gesture recognition models."""

from typing import Dict, Any, Optional
import numpy as np
import json
import os
from datetime import datetime

from .evaluation import (
    compute_metrics,
    save_evaluation_results,
    load_evaluation_results,
    generate_confusion_matrix,
    generate_classification_report_text,
)
from .training import TrainingResult, generate_comparison_report


def compare_models(
    results: Dict[str, TrainingResult],
) -> Dict[str, Dict[str, Any]]:
    """Compare all model results and return a comparison dict.

    Parameters
    ----------
    results : dict
        Mapping of model name to TrainingResult.

    Returns
    -------
    comparison : dict
        Dictionary with comparative metrics for each model.
    """
    comparison = {}

    for model_name, result in results.items():
        metrics = result.history
        comparison[model_name] = {
            "accuracy": metrics.get("accuracy", 0),
            "precision": metrics.get("precision", 0),
            "recall": metrics.get("recall", 0),
            "f1_score": metrics.get("f1", 0),
            "training_time": result.training_time,
            "inference_time": result.inference_time,
            "params_count": result.params_count,
            "model_name": model_name,
        }

    return comparison


def generate_performance_table(
    results: Dict[str, TrainingResult],
) -> str:
    """Generate a formatted performance table string."""
    lines = []
    lines("=" * 80)
    lines("MODEL PERFORMANCE COMPARISON")
    lines("MPU6050 Gesture Recognition")
    lines("=" * 80)

    # Sort by F1-score descending
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].history.get("f1", 0),
        reverse=True,
    )

    lines("-" * 95)
    lines(
        f"{'Rank':>5} {'Model':<15} {'Acc':>8} {'Prec':>8} {'Recall':>8} "
        f"{'F1':>8} {'Params':>10} {'Train(s)':>10} {'Infer(s)':>10}"
    )
    lines("-" * 95)

    for rank, (model_name, result) in enumerate(sorted_results, start=1):
        acc = result.history.get("accuracy", 0)
        prec = result.history.get("precision", 0)
        rec = result.history.get("recall", 0)
        f1 = result.history.get("f1", 0)
        params = result.params_count
        train_time = result.training_time
        infer_time = result.inference_time

        lines(
            f"{rank:>5} {model_name:<15} {acc:>8.4f} {prec:>8.4f} "
            f"{rec:>8.4f} {f1:>8.4f} {params:>10,d} "
            f"{train_time:>10.2f} {infer_time:>10.6f}"
        )

    lines("-" * 95)

    # Best models
    best_acc = max(sorted_results, key=lambda x: x[1].history.get("accuracy", 0))
    best_f1 = max(sorted_results, key=lambda x: x[1].history.get("f1", 0))

    lines(f"\nBest Accuracy: {best_acc[0]} ({best_acc[1].history.get('accuracy', 0):.4f})")
    lines(f"Best F1-Score: {best_f1[0]} ({best_f1[1].history.get('f1', 0):.4f})")
    lines(f"Total models compared: {len(results)}")
    lines("=" * 80)

    return "\n".join(lines)


def plot_comparison_charts(
    results: Dict[str, TrainingResult],
    output_dir: str = "ml_project/Results",
) -> Dict[str, str]:
    """Generate comparison charts and return file paths.

    Creates:
    - accuracy_comparison.png
    - f1_comparison.png
    - training_time_comparison.png

    Parameters
    ----------
    results : dict
        Mapping of model name to TrainingResult.
    output_dir : str, default="ml_project/Results"
        Directory to save charts.

    Returns
    -------
    dict
        Mapping of chart name to file path.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Sort results by model name for consistent ordering
        sorted_models = sorted(results.keys())
        n_models = len(sorted_models)

        # Extract metrics
        accuracies = [results[m].history.get("accuracy", 0) for m in sorted_models]
        f1_scores = [results[m].history.get("f1", 0) for m in sorted_models]
        train_times = [results[m].training_time for m in sorted_models]
        infer_times = [results[m].inference_time for m in sorted_models]

        # 1. Accuracy comparison
        plt.figure(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, n_models))
        bars = plt.bar(sorted_models, accuracies, color=colors, alpha=0.8)
        plt.title("Accuracy Comparison Across Models", fontsize=14, fontweight="bold")
        plt.ylabel("Accuracy", fontsize=12)
        plt.xlabel("Model", fontsize=12)
        plt.ylim(0, 1.0)
        plt.xticks(rotation=45, ha="right")
        # Add value labels on bars
        for bar, val in zip(bars, accuracies):
            plt.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10
            )
        plt.tight_layout()
        accuracy_path = os.path.join(output_dir, "accuracy_comparison.png")
        plt.savefig(accuracy_path, dpi=150, bbox_inches="tight")
        plt.close()

        # 2. F1-score comparison
        plt.figure(figsize=(10, 6))
        bars = plt.bar(sorted_models, f1_scores, color=colors, alpha=0.8)
        plt.title("F1-Score Comparison Across Models", fontsize=14, fontweight="bold")
        plt.ylabel("F1-Score", fontsize=12)
        plt.xlabel("Model", fontsize=12)
        plt.ylim(0, 1.05)
        plt.xticks(rotation=45, ha="right")
        for bar, val in zip(bars, f1_scores):
            plt.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10
            )
        plt.tight_layout()
        f1_path = os.path.join(output_dir, "f1_comparison.png")
        plt.savefig(f1_path, dpi=150, bbox_inches="tight")
        plt.close()

        # 3. Training time comparison
        plt.figure(figsize=(10, 6))
        bars = plt.bar(sorted_models, train_times, color=colors, alpha=0.8)
        plt.title("Training Time Comparison", fontsize=14, fontweight="bold")
        plt.ylabel("Training Time (seconds)", fontsize=12)
        plt.xlabel("Model", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        for bar, val in zip(bars, train_times):
            plt.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + max(train_times) * 0.01,
                f"{val:.1f}s", ha="center", va="bottom", fontsize=10
            )
        plt.tight_layout()
        train_time_path = os.path.join(output_dir, "training_time_comparison.png")
        plt.savefig(train_time_path, dpi=150, bbox_inches="tight")
        plt.close()

        # 4. Inference time comparison
        plt.figure(figsize=(10, 6))
        bars = plt.bar(sorted_models, infer_times, color=colors, alpha=0.8)
        plt.title("Inference Time Comparison", fontsize=14, fontweight="bold")
        plt.ylabel("Inference Time (seconds)", fontsize=12)
        plt.xlabel("Model", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        for bar, val in zip(bars, infer_times):
            plt.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + max(infer_times) * 0.01,
                f"{val:.4f}s", ha="center", va="bottom", fontsize=10
            )
        plt.tight_layout()
        infer_time_path = os.path.join(output_dir, "inference_time_comparison.png")
        plt.savefig(infer_time_path, dpi=150, bbox_inches="tight")
        plt.close()

        chart_paths = {
            "accuracy_comparison": accuracy_path,
            "f1_comparison": f1_path,
            "training_time_comparison": train_time_path,
            "inference_time_comparison": infer_time_path,
        }

        print(f"Charts saved to {output_dir}/")
        return chart_paths

    except ImportError:
        print("Matplotlib not available, skipping chart generation.")
        return {}
    except Exception as e:
        print(f"Error generating charts: {e}")
        return {}


def find_best_model(
    results: Dict[str, TrainingResult],
    criterion: str = "accuracy",
) -> Tuple[str, TrainingResult]:
    """Find the best model based on a criterion.

    Parameters
    ----------
    results : dict
        Mapping of model name to TrainingResult.
    criterion : str, default="accuracy"
        Metric to optimize. One of: "accuracy", "f1_score", "precision", "recall".

    Returns
    -------
    best_name : str
        Name of the best model.
    best_result : TrainingResult
        Result of the best model.
    """
    valid_criteria = {"accuracy", "f1_score", "precision", "recall"}
    if criterion not in valid_criteria:
        raise ValueError(f"Criterion must be one of {valid_criteria}, got {criterion}")

    # Map criterion to history key
    criterion_key = {"accuracy": "accuracy", "f1_score": "f1", "precision": "precision", "recall": "recall"}[criterion]

    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].history.get(criterion_key, 0),
        reverse=True,
    )

    return sorted_results[0][0], sorted_results[0][1]


__all__ = [
    "compare_models",
    "generate_performance_table",
    "plot_comparison_charts",
    "find_best_model",
]
