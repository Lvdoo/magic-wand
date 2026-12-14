"""Machine Learning project for gesture recognition with MPU6050.

Main entry point for the ML pipeline.

Typical usage:
    from ml_project import load_dataset, train_all_models, compare_models
    from ml_project.models import MLPModel, CNN1DModel, LSTMModel
    from ml_project.training import train_mlp, train_all_models
    from ml_project.evaluation import compute_metrics
    from ml_project.comparison import generate_performance_table
    from ml_project.inference import GesturePredictor, load_model_for_inference
    from ml_project.export import export_model_for_esp32
"""

from .data_loading import load_dataset
from .preprocessing import normalize_data, encode_classes_y, decode_classes_y
from .models import (
    RandomForestModel,
    SVMModel,
    KNNModel,
    MLPModel,
    CNN1DModel,
    LSTMModel,
    GRUModel,
    CNNLSTMModel,
)
from .training import (
    train_all_models,
    train_mlp,
    train_cnn1d,
    train_lstm,
    train_gru,
    train_cnn_lstm,
    save_trained_models,
)
from .evaluation import compute_metrics, save_evaluation_results, load_evaluation_results, generate_confusion_matrix
from .comparison import compare_models, generate_performance_table, plot_comparison_charts, find_best_model
from .inference import GesturePredictor, load_model_for_inference, quick_predict
from .export import export_model_for_esp32, ModelExporter, quick_quantize_comparison

__all__ = [
    "load_dataset",
    "normalize_data",
    "encode_classes_y",
    "decode_classes_y",
    "RandomForestModel",
    "SVMModel",
    "KNNModel",
    "MLPModel",
    "CNN1DModel",
    "LSTMModel",
    "GRUModel",
    "CNNLSTMModel",
    "train_all_models",
    "train_mlp",
    "train_cnn1d",
    "train_lstm",
    "train_gru",
    "train_cnn_lstm",
    "save_trained_models",
    "compute_metrics",
    "save_evaluation_results",
    "load_evaluation_results",
    "generate_confusion_matrix",
    "compare_models",
    "generate_performance_table",
    "plot_comparison_charts",
    "find_best_model",
    "GesturePredictor",
    "load_model_for_inference",
    "quick_predict",
    "export_model_for_esp32",
    "ModelExporter",
    "quick_quantize_comparison",
]
