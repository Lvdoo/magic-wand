"""Model export and conversion for ESP32-S3 deployment.

Handles conversion of trained Keras models to formats compatible with
TensorFlow Lite for Microcontrollers, and provides quantization options.
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import os
import json

try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

from ml_project.models import (
    MLPModel,
    CNN1DModel,
    LSTMModel,
    GRUModel,
    CNNLSTMModel,
)


GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
N_CLASSES = 6


class ModelExporter:
    """Export and convert models for ESP32-S3 deployment.

    Supports:
    - TensorFlow Lite (TFLite) conversion
    - INT8 quantization for size reduction
    - Model introspection (parameter count, FLOPs estimation)
    - Calibration data generation for quantization
    """

    def __init__(self, model: any, model_type: str) -> None:
        self.model = model
        self.model_type = model_type.lower()
        self.tflite_model: Optional[bytes] = None
        self.quantized_tflite: Optional[bytes] = None
        self.model_stats: Dict[str, any] = {}

    def analyze_model(self) -> Dict[str, any]:
        """Analyze model architecture and compute statistics.

        Returns
        -------
        stats : dict
            Model analysis including parameter count, FLOPs, input/output shapes.
        """
        # Count total parameters
        total_params = self.model.count_params() if hasattr(self.model, 'count_params') else 0

        # Get input/output shape info
        input_shape = self.model.input_shape if hasattr(self.model, 'input_shape') else None
        output_shape = self.model.output_shape if hasattr(self.model, 'output_shape') else None

        # Estimate FLOPs (simple approximation)
        # For each layer, roughly: FLOPs ≈ 2 * params * activations
        # This is a very rough estimate
        flops_estimate = total_params * 10  # Very rough: assumes ~10 ops per param

        self.model_stats = {
            "model_type": self.model_type,
            "total_parameters": total_params,
            "input_shape": input_shape,
            "output_shape": output_shape,
            "flops_estimate": flops_estimate,
            "model_size_mb": 0,  # Will be set after conversion
        }

        return self.model_stats

    def convert_to_tflite(self) -> bytes:
        """Convert model to TensorFlow Lite format.

        Returns
        -------
        tflite_model : bytes
            Flatbuffer TFLite model.
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for TFLite conversion.")

        if self.model_type == "mlp":
            # MLP: convert by re-building or using functional API
            tflite_model = tf.lite.TFLiteConverter.from_keras_model(self.model).convert()
        elif self.model_type in ["cnn1d", "lstm", "gru", "cnn_lstm"]:
            tflite_model = tf.lite.TFLiteConverter.from_keras_model(self.model).convert()
        else:
            raise ValueError(f"Unsupported model type for TFLite: {self.model_type}")

        self.tflite_model = tflite_model
        # Update model size
        self.model_stats["model_size_mb"] = len(self.tflite_model) / (1024 * 1024)
        return self.tflite_model

    def convert_to_tflite_int8(
        self,
        calibration_data: Optional[np.ndarray] = None,
    ) -> bytes:
        """Convert model to TFLite with INT8 quantization.

        Uses dynamic range quantization or full integer quantization
        depending on available calibration data.

        Parameters
        ----------
        calibration_data : np.ndarray, optional
            Representative data sample for INT8 quantization calibration.
            Shape should be (n_samples, n_timesteps, n_features).
            If None, uses dynamic range quantization on the model.

        Returns
        -------
        quantized_tflite : bytes
            INT8 quantized TFLite model.
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for TFLite conversion.")

        if self.model_type in ["cnn1d", "lstm", "gru", "cnn_lstm"]:
            # For sequence models, we need representative data for quantization
            if calibration_data is not None:
                # Validate calibration data shape
                if calibration_data.ndim == 2:
                    calibration_data = np.expand_dims(calibration_data, axis=0)
                if calibration_data.shape[2] != 6:
                    # Reorder/ensure 6 features
                    pass

                # Create converter with optimization
                converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.representative_dataset = lambda: self._representative_dataset(
                    calibration_data
                )
                # Enable integer programming
                converter.target_spec.supported_ops = [
                    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
                ]
                converter.inference_input_type = tf.uint8  # or tf.int8
                converter.inference_output_type = tf.uint8  # or tf.int8
            else:
                # Dynamic range quantization (only quantize weights, not activations)
                converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                # Do NOT set supported_ops to INT8 - this enables dynamic range
                # quantization which only affects weights

            quantized_tflite = converter.convert()
        elif self.model_type == "mlp":
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            quantized_tflite = converter.convert()
        else:
            raise ValueError(f"Unsupported model type for INT8: {self.model_type}")

        self.quantized_tflite = quantized_tflite
        self.model_stats["model_size_mb"] = len(self.quantized_tflite) / (1024 * 1024)
        return self.quantized_tflite

    def _representative_dataset(
        self,
        data: np.ndarray,
    ) -> any:
        """Create a representative dataset generator for quantization.

        Parameters
        ----------
        data : np.ndarray
            Calibration data of shape (n_samples, n_timesteps, n_features).

        Yields
        ------
        list of np.ndarray
            Normalized data samples for quantization calibration.
        """
        # Use a subset of data for calibration
        n_samples = min(100, data.shape[0])
        data_subset = data[:n_samples]

        for sample in data_subset:
            # TFLite attend un lot de shape (1, n_timesteps, n_features).
            sample = sample.astype(np.float32)
            yield [sample[np.newaxis, ...]]

    def save_tflite(self, tflite_model: bytes, output_path: str) -> str:
        """Save a TFLite model to disk.

        Parameters
        ----------
        tflite_model : bytes
            TFLite model bytes.
        output_path : str
            Path where to save the .tflite file.

        Returns
        -------
        str
            Path where the model was saved.
        """
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(tflite_model)
        return output_path

    def save_quantized_tflite(self, output_path: str) -> str:
        """Save the quantized TFLite model to disk.

        Parameters
        ----------
        output_path : str
            Path where to save the .tflite file.

        Returns
        -------
        str
            Path where the model was saved.
        """
        if self.quantized_tflite is None:
            raise RuntimeError("No quantized model available. Convert first.")
        return self.save_tflite(self.quantized_tflite, output_path)

    @staticmethod
    def compare_model_sizes(
        original_size_mb: float,
        quantized_size_mb: float,
        reduction_pct: float,
    ) -> Dict[str, any]:
        """Compare original and quantized model sizes.

        Parameters
        ----------
        original_size_mb : float
            Size of original model in MB.
        quantized_size_mb : float
            Size of quantized model in MB.
        reduction_pct : float
            Percentage reduction in size.

        Returns
        -------
        comparison : dict
            Summary of size comparison.
        """
        return {
            "original_size_mb": round(original_size_mb, 3),
            "quantized_size_mb": round(quantized_size_mb, 3),
            "size_reduction_mb": round(original_size_mb - quantized_size_mb, 3),
            "reduction_percentage": round(reduction_pct, 1),
            "suitable_for_esp32_s3": quantized_size_mb < 1.0,  # < 1 MB is good for ESP32-S3
        }


def export_model_for_esp32(
    model: any,
    model_type: str,
    export_dir: str = "ml_project/SavedModels",
    do_quantize: bool = True,
    calibration_data: Optional[np.ndarray] = None,
) -> Dict[str, str]:
    """Export a model for ESP32-S3 deployment.

    Creates:
    - Original TensorFlow model (.h5 or .keras)
    - TFLite model (float32)
    - Optionally: INT8 quantized TFLite model

    Parameters
    ----------
    model : tf.keras.Model
        Trained model to export.
    model_type : str
        Type of model: 'mlp', 'cnn1d', 'lstm', 'gru', or 'cnn_lstm'.
    export_dir : str, default="ml_project/SavedModels"
        Directory to export models to.
    do_quantize : bool, default=True
        Whether to generate INT8 quantized version.
    calibration_data : np.ndarray, optional
        Representative data for INT8 quantization calibration.

    Returns
    -------
    export_info : dict
        Paths to all exported files and model statistics.
    """
    import tensorflow as tf
    from pathlib import Path

    Path(export_dir).mkdir(parents=True, exist_ok=True)

    exporter = ModelExporter(model, model_type)

    # Analyze model first
    stats = exporter.analyze_model()

    # Save original model
    original_path = os.path.join(export_dir, f"{model_type}_model.h5")
    model.save(original_path)

    # Convert to TFLite (float32)
    float32_tflite = exporter.convert_to_tflite()
    float32_size_mb = len(float32_tflite) / (1024 * 1024)
    tflite_path = os.path.join(export_dir, f"{model_type}_model.tflite")
    exporter.save_tflite(float32_tflite, tflite_path)

    # Export quantized version if requested
    quantized_path = None
    if do_quantize:
        try:
            quantized_tflite = exporter.convert_to_tflite_int8(calibration_data)
            quantized_path = os.path.join(export_dir, f"{model_type}_model_quantized.tflite")
            exporter.save_tflite(quantized_tflite, quantized_path)
        except Exception as e:
            print(f"Quantization failed: {e}")
            quantized_path = None

    # Build export info
    quantized_size_mb = (
        len(exporter.quantized_tflite) / (1024 * 1024)
        if exporter.quantized_tflite is not None
        else None
    )
    export_info = {
        "original_model": original_path,
        "float32_tflite": tflite_path,
        "quantized_tflite": quantized_path,
        "model_stats": {
            "total_parameters": exporter.model_stats["total_parameters"],
            "float32_size_mb": round(float32_size_mb, 3),
            "quantized_size_mb": (
                round(quantized_size_mb, 3) if quantized_size_mb is not None else None
            ),
        },
        "model_type": model_type,
    }

    # Add quantized stats if available
    if quantized_path is not None and quantized_size_mb is not None:
        export_info["quantized_size_mb"] = quantized_size_mb
        reduction_pct = (
            (float32_size_mb - quantized_size_mb) / float32_size_mb * 100
            if float32_size_mb
            else 0.0
        )
        export_info["model_reduction"] = ModelExporter.compare_model_sizes(
            float32_size_mb, quantized_size_mb, reduction_pct
        )

    print(f"Model exported to {export_dir}/")
    print(f"  Original: {original_path}")
    print(f"  TFLite (float32): {tflite_path}")
    if quantized_path:
        print(f"  TFLite (INT8): {quantized_path}")

    return export_info


def _predict_tflite(interpreter: any, X: np.ndarray) -> np.ndarray:
    """Prédit avec un interpréteur TFLite (lot de 1, entrée float ou int8/uint8)."""
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_dtype = input_detail["dtype"]
    in_scale, in_zero = input_detail["quantization"]
    out_scale, out_zero = output_detail["quantization"]

    preds = []
    for sample in np.asarray(X, dtype=np.float32):
        batch = sample[np.newaxis, ...]
        if input_dtype in (np.int8, np.uint8):
            limits = np.iinfo(input_dtype)
            quantized = np.round(batch / in_scale + in_zero)
            batch = np.clip(quantized, limits.min, limits.max).astype(input_dtype)
        interpreter.set_tensor(input_detail["index"], batch)
        interpreter.invoke()
        out = interpreter.get_tensor(output_detail["index"])[0].astype(np.float32)
        if output_detail["dtype"] in (np.int8, np.uint8):
            out = (out - out_zero) * out_scale
        preds.append(out)
    return np.asarray(preds)


def quick_quantize_comparison(
    model: any,
    model_type: str,
    test_data: np.ndarray,
    export_dir: str = "ml_project/SavedModels",
) -> Dict[str, any]:
    """Compare le modèle Keras, sa version TFLite float32 et sa version INT8.

    Parameters
    ----------
    model : tf.keras.Model
        Modèle Keras entraîné.
    model_type : str
        Type de modèle ('cnn1d', 'gru', ...).
    test_data : np.ndarray
        Données de test de forme (n_samples, n_timesteps, n_features).
    export_dir : str
        Conservé pour compatibilité (non utilisé ici).

    Returns
    -------
    comparison : dict
        Tailles, taux de compression et accords entre les trois versions.
    """
    import tensorflow as tf

    X = np.asarray(test_data, dtype=np.float32)
    if X.ndim != 3 or len(X) == 0:
        return {"error": "test_data doit avoir la forme (n_samples, n_timesteps, n_features)"}

    keras_pred = np.argmax(model.predict(X, verbose=0), axis=1)

    exporter = ModelExporter(model, model_type)
    float32_tflite = exporter.convert_to_tflite()
    int8_tflite = exporter.convert_to_tflite_int8(X)

    float32_interpreter = tf.lite.Interpreter(model_content=float32_tflite)
    float32_interpreter.allocate_tensors()
    int8_interpreter = tf.lite.Interpreter(model_content=int8_tflite)
    int8_interpreter.allocate_tensors()

    float32_pred = np.argmax(_predict_tflite(float32_interpreter, X), axis=1)
    int8_pred = np.argmax(_predict_tflite(int8_interpreter, X), axis=1)

    size_float32 = len(float32_tflite)
    size_int8 = len(int8_tflite)

    return {
        "test_samples": int(len(X)),
        "float32_size_kb": round(size_float32 / 1024, 1),
        "int8_size_kb": round(size_int8 / 1024, 1),
        "size_reduction_pct": round((1 - size_int8 / size_float32) * 100, 1),
        "keras_vs_float32_agreement": round(
            float(np.mean(keras_pred == float32_pred)), 4
        ),
        "float32_vs_int8_agreement": round(float(np.mean(float32_pred == int8_pred)), 4),
        "keras_vs_int8_agreement": round(float(np.mean(keras_pred == int8_pred)), 4),
        "quantization_applicable": size_int8 < size_float32,
    }


__all__ = [
    "ModelExporter",
    "export_model_for_esp32",
    "quick_quantize_comparison",
]
