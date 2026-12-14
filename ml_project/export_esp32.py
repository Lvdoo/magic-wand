#!/usr/bin/env python
"""Exporte le modèle de gestes vers l'ESP32-S3 (TFLite Micro, INT8).

Ce script :
  1. charge un modèle Keras entraîné (par défaut le 1D CNN) ;
  2. calcule les statistiques et convertit en TFLite float32 puis INT8 ;
  3. évalue la précision du modèle quantifié sur le split de test ;
  4. génère les en-têtes C attendus par le sketch Arduino :
        AI/MagicWandAI/model_data.h  (tableau d'octets du .tflite)
        AI/MagicWandAI/model_info.h  (paramètres de quantification, classes...)

Exemples :
    python ml_project/export_esp32.py
    python ml_project/export_esp32.py --model gru --output-dir AI/MagicWandAI
    python ml_project/export_esp32.py --skip-eval     # sans évaluation (calibration conservée)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
SAVED_MODELS_DIR = PROJECT_ROOT / "ml_project" / "SavedModels"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "AI" / "MagicWandAI"


# ---------------------------------------------------------------------------
# Chargement et conversion
# ---------------------------------------------------------------------------
def load_keras_model(model_type: str):
    import tensorflow as tf

    for ext in (".keras", ".h5"):
        path = SAVED_MODELS_DIR / f"{model_type}_model{ext}"
        if path.is_file():
            print(f"[+] Modèle chargé : {path.name}")
            return tf.keras.models.load_model(path, compile=False), path
    raise FileNotFoundError(
        f"Aucun modèle '{model_type}' dans {SAVED_MODELS_DIR}. "
        f"Lance : python train_models.py --models {model_type}"
    )


def convert_float32(model) -> bytes:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    return converter.convert()


def convert_int8(model, calibration: np.ndarray) -> bytes:
    """Conversion full INT8 avec dataset de calibration.

    L'entrée et la sortie du modèle TFLite sont en int8, ce qui est le format
    le plus efficace sur ESP32-S3 (poids + activations quantifiés).
    """
    import tensorflow as tf

    def representative_dataset():
        # TFLite attend des lots de shape (1, 50, 6).
        for sample in calibration:
            yield [sample[np.newaxis, ...].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def build_calibration(dataset, max_samples: int = 300) -> np.ndarray:
    """Fenêtres réelles du split d'entraînement pour calibrer la quantification."""
    X_train = dataset["X_train"]
    if len(X_train) > max_samples:
        # Prélèvement régulier pour couvrir les 6 classes.
        indices = np.linspace(0, len(X_train) - 1, max_samples).astype(int)
        X_train = X_train[indices]
    return np.asarray(X_train, dtype=np.float32)


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def _tflite_predict(interpreter, X: np.ndarray) -> np.ndarray:
    """Prédit avec un interpréteur TFLite, échantillon par échantillon."""
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_dtype = input_detail["dtype"]
    in_scale, in_zero = input_detail["quantization"]
    out_scale, out_zero = output_detail["quantization"]

    preds = np.empty((len(X), output_detail["shape"][-1]), dtype=np.float32)

    for i, sample in enumerate(X):
        batch = sample[np.newaxis, ...].astype(np.float32)
        if input_dtype == np.int8:
            quantized = np.round(batch / in_scale + in_zero)
            batch = np.clip(quantized, -128, 127).astype(np.int8)

        interpreter.set_tensor(input_detail["index"], batch)
        interpreter.invoke()
        out = interpreter.get_tensor(output_detail["index"])[0].astype(np.float32)

        if output_detail["dtype"] == np.int8:
            out = (out - out_zero) * out_scale
        preds[i] = out

    return preds


def evaluate(
    model, dataset, float32_tflite: bytes, int8_tflite: bytes | None
) -> dict:
    import tensorflow as tf
    from sklearn.metrics import accuracy_score

    X_test, y_test = dataset["X_test"], dataset["y_test"]
    if len(X_test) == 0:
        print("[!] Split de test vide, évaluation ignorée.")
        return {}

    keras_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    keras_acc = accuracy_score(y_test, keras_pred)

    float_interp = tf.lite.Interpreter(model_content=float32_tflite)
    float_interp.allocate_tensors()
    float_pred = np.argmax(_tflite_predict(float_interp, X_test), axis=1)
    float_acc = accuracy_score(y_test, float_pred)

    if int8_tflite is not None:
        int8_interp = tf.lite.Interpreter(model_content=int8_tflite)
        int8_interp.allocate_tensors()
        int8_pred = np.argmax(_tflite_predict(int8_interp, X_test), axis=1)
        int8_acc = accuracy_score(y_test, int8_pred)
        agreement = float(np.mean(float_pred == int8_pred))
    else:
        int8_acc = float_acc
        agreement = 1.0

    report = {
        "test_samples": int(len(X_test)),
        "keras_accuracy": round(float(keras_acc), 5),
        "float32_tflite_accuracy": round(float(float_acc), 5),
        "int8_tflite_accuracy": round(float(int8_acc), 5),
        "float32_vs_int8_agreement": round(agreement, 5),
        "int8_accuracy_drop": round(float(keras_acc - int8_acc), 5),
    }

    print("\n--- Évaluation sur le split de test ---")
    print(f"  Keras float      : {keras_acc:.4%}")
    print(f"  TFLite float32   : {float_acc:.4%}")
    print(f"  TFLite INT8      : {int8_acc:.4%}")
    print(f"  Accord float/INT8: {agreement:.2%}")
    print(f"  Perte INT8       : {keras_acc - int8_acc:+.4%}")
    return report


# ---------------------------------------------------------------------------
# Génération des en-têtes C
# ---------------------------------------------------------------------------
def bytes_to_c_array(data: bytes, per_line: int = 12) -> str:
    lines = []
    for i in range(0, len(data), per_line):
        chunk = data[i : i + per_line]
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    return "\n".join(lines)


def write_model_data_header(tflite: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""// Généré automatiquement par ml_project/export_esp32.py
// Ne pas modifier à la main. Modèle TFLite INT8 pour TFLite Micro.
#pragma once

#include <stdint.h>

alignas(16) const unsigned char g_model[] = {{
{bytes_to_c_array(tflite)}
}};

const unsigned int g_model_len = {len(tflite)};  // octets
"""
    path.write_text(text, encoding="utf-8")


def write_model_info_header(
    path: Path, model_type: str, input_detail: dict, output_detail: dict
) -> None:
    in_scale, in_zero = input_detail["quantization"]
    out_scale, out_zero = output_detail["quantization"]
    classes = ", ".join(f'"{cls}"' for cls in GESTURE_CLASSES)

    text = f"""// Généré automatiquement par ml_project/export_esp32.py
// Ne pas modifier à la main. Paramètres lus dans le .tflite.
#pragma once

#define MODEL_NAME "{model_type}"
#define MODEL_SEQ_LEN 50
#define MODEL_N_FEATURES 6
#define MODEL_N_CLASSES 6
// Normalisation z-score calculée sur 2 s (200 échantillons à 100 Hz),
// puis on garde les 50 derniers (comme à l'entraînement).
#define MODEL_NORM_WINDOW 200

// Quantification de l'entrée : q = round(x / scale) + zero_point
#define MODEL_INPUT_SCALE {in_scale:.10e}f
#define MODEL_INPUT_ZERO_POINT {int(in_zero)}
// Quantification de la sortie : x = (q - zero_point) * scale
#define MODEL_OUTPUT_SCALE {out_scale:.10e}f
#define MODEL_OUTPUT_ZERO_POINT {int(out_zero)}

static const char *const MODEL_CLASS_NAMES[MODEL_N_CLASSES] = {{{classes}}};
"""
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Exporte un modèle Keras vers TFLite INT8 + en-têtes Arduino."
    )
    parser.add_argument(
        "--model",
        default="cnn1d",
        help="Type de modèle dans ml_project/SavedModels (défaut : cnn1d).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Dossier de sortie des en-têtes C (défaut : AI/MagicWandAI).",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=300,
        help="Nombre de fenêtres réelles pour calibrer l'INT8 (défaut : 300).",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Ne pas évaluer la précision sur le split de test "
        "(la calibration INT8 reste nécessaire).",
    )
    parser.add_argument(
        "--no-int8",
        action="store_true",
        help="Exporter le modèle float32 au lieu de l'INT8.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    model, model_path = load_keras_model(args.model)
    n_params = model.count_params()
    print(f"[+] Paramètres : {n_params:,}")

    dataset = None
    calibration = None
    if not args.skip_eval or not args.no_int8:
        print("\n[+] Chargement du dataset (calibration / évaluation)...")
        from ml_project.data_loading import load_dataset

        dataset = load_dataset(sequence_length=50, stride=10)
        calibration = build_calibration(dataset, args.calibration_samples)
        print(f"[+] Calibration : {calibration.shape}")

    print("\n[+] Conversion TFLite float32...")
    float32_tflite = convert_float32(model)
    print(f"    {len(float32_tflite) / 1024:.1f} Ko")

    if args.no_int8:
        tflite = float32_tflite
        kind = "float32"
    else:
        print("\n[+] Conversion TFLite INT8...")
        tflite = convert_int8(model, calibration)
        kind = "int8"
        print(f"    {len(tflite) / 1024:.1f} Ko")

    report = {}
    if dataset is not None:
        report = evaluate(
            model, dataset, float32_tflite, None if args.no_int8 else tflite
        )

    # En-têtes Arduino
    data_header = output_dir / "model_data.h"
    info_header = output_dir / "model_info.h"
    write_model_data_header(tflite, data_header)

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_content=tflite)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    write_model_info_header(info_header, args.model, input_detail, output_detail)

    # Copies des .tflite + métadonnées pour référence
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tflite_path = SAVED_MODELS_DIR / f"{args.model}_model_{kind}.tflite"
    tflite_path.write_bytes(tflite)

    metadata = {
        "model_type": args.model,
        "format": kind,
        "source_model": str(model_path.relative_to(PROJECT_ROOT)),
        "tflite": str(tflite_path.relative_to(PROJECT_ROOT)),
        "tflite_bytes": len(tflite),
        "float32_tflite_bytes": len(float32_tflite),
        "parameters": int(n_params),
        "sequence_length": 50,
        "n_features": 6,
        "n_classes": 6,
        "norm_window": 200,
        "classes": GESTURE_CLASSES,
        "input_quantization": {
            "scale": float(input_detail["quantization"][0]),
            "zero_point": int(input_detail["quantization"][1]),
            "dtype": str(input_detail["dtype"].__name__),
        },
        "output_quantization": {
            "scale": float(output_detail["quantization"][0]),
            "zero_point": int(output_detail["quantization"][1]),
            "dtype": str(output_detail["dtype"].__name__),
        },
        "evaluation": report,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path = SAVED_MODELS_DIR / f"{args.model}_esp32_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n--- Fichiers générés ---")
    print(f"  {data_header.relative_to(PROJECT_ROOT)}")
    print(f"  {info_header.relative_to(PROJECT_ROOT)}")
    print(f"  {tflite_path.relative_to(PROJECT_ROOT)}")
    print(f"  {meta_path.relative_to(PROJECT_ROOT)}")
    print("\nOuvre AI/MagicWandAI/MagicWandAI.ino dans Arduino IDE, puis téléverse.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
