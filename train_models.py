#!/usr/bin/env python
"""Entraîne les modèles MPU6050 et les sauvegarde pour gesture_gui.py.

Exemples :
    python train_models.py                     # tous les modèles
    python train_models.py --models cnn1d      # un seul modèle (rapide)
    python train_models.py --models cnn1d gru  # plusieurs modèles
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ml_project.data_loading import load_dataset
from ml_project.training import (
    save_trained_models,
    train_cnn1d,
    train_cnn_lstm,
    train_gru,
    train_knn,
    train_lstm,
    train_mlp,
    train_random_forest,
    train_svm,
)

MODEL_CHOICES = [
    "random_forest",
    "svm",
    "knn",
    "mlp",
    "cnn1d",
    "lstm",
    "gru",
    "cnn_lstm",
]

# Modèles dont les fichiers sont sauvegardés pour la GUI.
DL_MODELS = ["mlp", "cnn1d", "lstm", "gru", "cnn_lstm"]

INTERNAL_NAMES = {
    "random_forest": "RandomForest",
    "svm": "SVM",
    "knn": "KNN",
    "mlp": "MLP",
    "cnn1d": "CNN1D",
    "lstm": "LSTM",
    "gru": "GRU",
    "cnn_lstm": "CNN+LSTM",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Entraîne et sauvegarde les modèles de reconnaissance de gestes."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CHOICES,
        default=None,
        help="Modèles à entraîner (défaut : tous).",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=50,
        help="Longueur de séquence (défaut : 50).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Nombre maximum d'époques pour les modèles DL (défaut : 50).",
    )
    return parser.parse_args(argv)


def train_selected(dataset, model_names, epochs):
    """Entraîne uniquement les modèles demandés et renvoie {nom: TrainingResult}."""
    X_train = dataset["X_train"]
    X_val = dataset["X_val"]
    y_train = dataset["y_train"]
    y_val = dataset["y_val"]

    needs_flat = any(m in ("random_forest", "svm", "knn") for m in model_names)
    if needs_flat:
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_val_flat = X_val.reshape(X_val.shape[0], -1)
    else:
        X_train_flat = X_val_flat = None

    results = {}
    for name in model_names:
        print(f"\n--- Entraînement : {name} ---")
        if name == "random_forest":
            _, result = train_random_forest(X_train_flat, y_train, X_val_flat, y_val)
        elif name == "svm":
            _, result = train_svm(X_train_flat, y_train, X_val_flat, y_val)
        elif name == "knn":
            _, result = train_knn(X_train_flat, y_train, X_val_flat, y_val)
        elif name == "mlp":
            _, result = train_mlp(X_train, y_train, X_val, y_val, epochs=epochs)
        elif name == "cnn1d":
            _, result = train_cnn1d(X_train, y_train, X_val, y_val, epochs=epochs)
        elif name == "lstm":
            _, result = train_lstm(X_train, y_train, X_val, y_val, epochs=epochs)
        elif name == "gru":
            _, result = train_gru(X_train, y_train, X_val, y_val, epochs=epochs)
        elif name == "cnn_lstm":
            _, result = train_cnn_lstm(X_train, y_train, X_val, y_val, epochs=epochs)
        else:
            raise ValueError(f"Modèle inconnu : {name}")

        results[INTERNAL_NAMES[name]] = result
        accuracy = result.history.get("accuracy", float("nan"))
        print(f"  Précision validation : {accuracy:.4f}")

    return results


def save_results_json(results):
    results_dir = PROJECT_ROOT / "ml_project" / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "training_results.json"
    serializable = {}
    for name, result in results.items():
        serializable[name] = result.to_dict()

    def default_handler(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return str(obj)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=default_handler)
    print(f"\nRésultats sauvegardés : {path}")


def main(argv=None):
    args = parse_args(argv)
    model_names = args.models or MODEL_CHOICES

    print("=" * 60)
    print("Chargement du dataset...")
    print("=" * 60)
    dataset = load_dataset(sequence_length=args.sequence_length)

    print("\n" + "=" * 60)
    print(f"Entraînement : {', '.join(model_names)}")
    print("=" * 60)
    results = train_selected(dataset, model_names, args.epochs)

    save_results_json(results)

    print("\n" + "=" * 60)
    print("Sauvegarde des modèles...")
    print("=" * 60)
    saved = save_trained_models(
        results,
        idx_to_class=dataset["idx_to_class"],
        sequence_length=dataset["X_train"].shape[1],
        n_features=dataset["X_train"].shape[2],
    )

    if not saved:
        print("Aucun modèle sauvegardé.")

    print("\n" + "=" * 60)
    print("Terminé ! Lance maintenant : python gesture_gui.py")
    print("=" * 60)

    for name, path in saved.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
